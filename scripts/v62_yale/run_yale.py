"""Frozen Yale replication runner (protocol: reports/v62_yale/YALE_PROTOCOL_FROZEN.md). Refuses to overwrite."""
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
from triagesafe.alc_fs import marginal_threshold, naive_threshold, pac_threshold  # noqa: E402

ALPHA, DELTA, REPS = 0.05, 0.10, 2000
NS = [45, 90, 180, 360]
SPLITS = [20261001, 20261002, 20261003, 20261004, 20261005]
SITES = ["A", "B", "C"]
OUT = ROOT / "results" / "v62_yale" / "yale_results.json"
VITALS = ["triage_vital_hr", "triage_vital_sbp", "triage_vital_dbp", "triage_vital_rr", "triage_vital_o2",
          "triage_vital_o2_device", "triage_vital_temp"]
CATS = ["gender", "arrivalmode", "arrivalhour_bin", "arrivalday", "arrivalmonth"]


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(c - h), float(c + h)]


def features(df):
    X = df[["age"] + VITALS + [c for c in df.columns if c.startswith("cc_")]].apply(pd.to_numeric, errors="coerce")
    for c in CATS:
        X[c] = df[c].astype("category").cat.codes
    return X


def miss_rate(t, test_crit_scores):
    return float(np.mean(test_crit_scores < t))


def flag_rate(t, all_scores):
    return float(np.mean(all_scores >= t))


def summarize(Rs, Fs):
    Rs = np.asarray(Rs)
    k = int((Rs <= ALPHA).sum())
    return {"attain": k / len(Rs), "attain_ci": wilson(k, len(Rs)), "mean_R": float(Rs.mean()),
            "p95_R": float(np.quantile(Rs, 0.95)), "flag": float(np.mean(Fs))}


def replicate(pool, rule_fns, test_crit, test_all, rng, n):
    res = {name: ([], []) for name in rule_fns}
    for _ in range(REPS):
        cal = rng.choice(pool, size=n, replace=False)
        for name, fn in rule_fns.items():
            t = fn(cal)
            res[name][0].append(miss_rate(t, test_crit))
            res[name][1].append(flag_rate(t, test_all))
    return {name: summarize(*v) for name, v in res.items()}


RULES = {"v61": lambda s: pac_threshold(s, ALPHA, DELTA),
         "marginal": lambda s: marginal_threshold(s, ALPHA),
         "naive": lambda s: naive_threshold(s, ALPHA)}


def main():
    if OUT.exists():
        sys.exit(f"refusing to overwrite {OUT}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df = pd.read_pickle(ROOT / "data" / "external_yale" / "slim" / "yale_slim.pkl")
    df = df[df.esi.notna()].reset_index(drop=True)
    crit = df.esi.isin([1, 2]).to_numpy()
    X = features(df)
    site = df.dep_name.to_numpy()
    results = {"protocol": "YALE_PROTOCOL_FROZEN.md", "n_visits": int(len(df)), "splits": {}}
    for ss in SPLITS:
        rs = np.random.default_rng(ss)
        part = np.empty(len(df), dtype=object)
        for s in SITES:
            idx = np.where(site == s)[0]
            idx = rs.permutation(idx)
            a, b = int(0.4 * len(idx)), int(0.7 * len(idx))
            part[idx[:a]], part[idx[a:b]], part[idx[b:]] = "train", "cal", "test"
        tr = part == "train"
        clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, early_stopping=False, random_state=ss)
        clf.fit(X[tr], crit[tr])
        S = clf.predict_proba(X)[:, 1]
        out = {"auroc": {}, "n_cal_crit": {}, "n_test_crit": {}, "test1": {}, "test2": {}}
        pools, tcrit, tall = {}, {}, {}
        for s in SITES:
            m_cal, m_te = (site == s) & (part == "cal"), (site == s) & (part == "test")
            pools[s] = S[m_cal & crit]
            tcrit[s] = S[m_te & crit]
            tall[s] = S[m_te]
            out["auroc"][s] = float(roc_auc_score(crit[m_te], S[m_te]))
            out["n_cal_crit"][s], out["n_test_crit"][s] = int(len(pools[s])), int(len(tcrit[s]))
        for si, s in enumerate(SITES):
            out["test1"][s] = {}
            for n in NS:
                rng = np.random.default_rng(np.random.SeedSequence([20261002, ss, si, n]))
                out["test1"][s][str(n)] = replicate(pools[s], RULES, tcrit[s], tall[s], rng, n)
        for ti, tgt in enumerate(SITES):
            srcs = {src: pools[src] for src in SITES if src != tgt}
            srcs["pooled_others"] = np.concatenate([pools[x] for x in SITES if x != tgt])
            for src, pool in srcs.items():
                rng = np.random.default_rng(np.random.SeedSequence([20261003, ss, ti, sum(map(ord, src)), 360]))
                r = replicate(pool, {"v61": RULES["v61"]}, tcrit[tgt], tall[tgt], rng, 360)["v61"]
                t_full = pac_threshold(pool, ALPHA, DELTA)
                r["full_pool_R"] = miss_rate(t_full, tcrit[tgt])
                r["full_pool_flag"] = flag_rate(t_full, tall[tgt])
                out["test2"][f"{src}->{tgt}"] = r
        results["splits"][str(ss)] = out
        print("split", ss, "done; AUROC", out["auroc"], flush=True)
    OUT.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
