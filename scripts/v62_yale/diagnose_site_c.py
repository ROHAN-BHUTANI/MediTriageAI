"""Site C diagnostic (read-only on frozen results). Separates calibration-pool, test-set and split effects at n=360.
Outputs only to results/yale_diagnostics/ and never overwrites."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "v62_yale"))
from run_yale import ALPHA, DELTA, REPS, SPLITS, features  # noqa: E402
from triagesafe.alc_fs import pac_rank  # noqa: E402

OUT = ROOT / "results" / "yale_diagnostics" / "site_c_diag.json"
EXTRA = list(range(20261101, 20261111))
N, SI = 360, 2
FROZEN = json.load(open(ROOT / "results" / "v62_yale" / "yale_results.json"))["splits"]


def one_split(ss, df, X, crit, site):
    rs = np.random.default_rng(ss)
    part = np.empty(len(df), dtype=object)
    for s in "ABC":
        idx = rs.permutation(np.where(site == s)[0])
        a, b = int(0.4 * len(idx)), int(0.7 * len(idx))
        part[idx[:a]], part[idx[a:b]], part[idx[b:]] = "train", "cal", "test"
    clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, early_stopping=False, random_state=ss)
    clf.fit(X[part == "train"], crit[part == "train"])
    S = clf.predict_proba(X)[:, 1]
    mc, mt = (site == "C") & (part == "cal"), (site == "C") & (part == "test")
    pool, tc = S[mc & crit], np.sort(S[mt & crit])
    r = pac_rank(N, ALPHA, DELTA)
    m, P = len(tc), len(pool)
    spool = np.sort(pool)
    se = float(np.sqrt(ALPHA * (1 - ALPHA) / m))

    def run(replace, seedtag):
        rng = np.random.default_rng(np.random.SeedSequence([20261002, ss, SI, N]) if seedtag == 0
                                    else np.random.SeedSequence([20261004, ss, SI, N]))
        thr = np.array([np.sort(rng.choice(pool, size=N, replace=replace))[r - 1] for _ in range(REPS)])
        return thr

    thr = run(False, 0)
    R_test = np.searchsorted(tc, thr, side="left") / m
    R_pool = np.searchsorted(spool, thr, side="left") / P
    att_obs = float(np.mean(R_test <= ALPHA))
    att_pool = float(np.mean(R_pool <= ALPHA))
    # test-set bootstrap: resampling the m test critical visits gives misses ~ Bin(m, R_test)
    cut = int(np.floor(ALPHA * m + 1e-12))
    att_boot = float(np.mean(stats.binom.cdf(cut, m, R_test)))
    thr_w = run(True, 1)
    att_with = float(np.mean(np.searchsorted(tc, thr_w, side="left") / m <= ALPHA))
    return {
        "split": ss, "n_pool": P, "n_test_crit": m, "rank": r,
        "attain_test": att_obs, "attain_vs_pool": att_pool, "attain_test_bootstrap": att_boot,
        "attain_with_replacement": att_with,
        "mean_R_test": float(R_test.mean()), "sd_R_test": float(R_test.std()),
        "mean_R_pool": float(R_pool.mean()), "sd_R_pool": float(R_pool.std()),
        "share_reps_within_1se": float(np.mean(np.abs(R_test - ALPHA) < se)), "se_test": se,
        "thr_median": float(np.median(thr)), "thr_sd": float(thr.std()),
        "q05_pool": float(np.quantile(pool, 0.05)), "q05_test": float(np.quantile(tc, 0.05)),
        "q036_pool": float(np.quantile(pool, 0.036)), "q036_test": float(np.quantile(tc, 0.036)),
        "frozen_attain": FROZEN[str(ss)]["test1"]["C"][str(N)]["v61"]["attain"] if str(ss) in FROZEN else None,
        "expected_overlap_two_draws": N * N / P,
    }


def main():
    if OUT.exists():
        sys.exit(f"refusing to overwrite {OUT}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df = pd.read_pickle(ROOT / "data" / "external_yale" / "slim" / "yale_slim.pkl")
    df = df[df.esi.notna()].reset_index(drop=True)
    crit, site, X = df.esi.isin([1, 2]).to_numpy(), df.dep_name.to_numpy(), features(df)
    rows = []
    for ss in SPLITS + EXTRA:
        rows.append(one_split(ss, df, X, crit, site))
        print(rows[-1]["split"], round(rows[-1]["attain_test"], 3), rows[-1]["frozen_attain"], flush=True)
    OUT.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
