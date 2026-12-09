"""Independent re-check of the site C diagnostic: fresh fits for 2 splits, own rank/R code, empirical test bootstrap,
and recomputation of the summary statistics quoted in the reports from the JSON."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path(__file__).resolve().parents[2]
D = {x["split"]: x for x in json.load(open(ROOT / "results/yale_diagnostics/site_c_diag.json"))}
df = pd.read_pickle(ROOT / "data/external_yale/slim/yale_slim.pkl")
df = df[df.esi.notna()].reset_index(drop=True)
crit, site = df.esi.isin([1, 2]).to_numpy(), df.dep_name.to_numpy()
feat = ["age", "triage_vital_hr", "triage_vital_sbp", "triage_vital_dbp", "triage_vital_rr", "triage_vital_o2",
        "triage_vital_o2_device", "triage_vital_temp"] + [c for c in df.columns if c.startswith("cc_")]
X = df[feat].apply(pd.to_numeric, errors="coerce")
for c in ["gender", "arrivalmode", "arrivalhour_bin", "arrivalday", "arrivalmonth"]:
    X[c] = df[c].astype("category").cat.codes

bad = []
r = int(stats.binom.ppf(0.10, 360, 0.05))
while stats.binom.sf(r - 1, 360, 0.05) < 0.9:
    r -= 1
while stats.binom.sf(r, 360, 0.05) >= 0.9:
    r += 1
print("independent rank for n=360:", r, "(diag used", D[20261001]["rank"], ")")
if r != D[20261001]["rank"]:
    bad.append("rank")

for ss in (20261001, 20261110):
    rs = np.random.default_rng(ss)
    part = np.empty(len(df), dtype=object)
    for s in "ABC":
        idx = rs.permutation(np.where(site == s)[0])
        a, b = int(0.4 * len(idx)), int(0.7 * len(idx))
        part[idx[:a]], part[idx[a:b]], part[idx[b:]] = "train", "cal", "test"
    clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, early_stopping=False, random_state=ss)
    clf.fit(X[part == "train"], crit[part == "train"])
    S = clf.predict_proba(X)[:, 1]
    pool = S[(site == "C") & (part == "cal") & crit]
    test = S[(site == "C") & (part == "test") & crit]
    rng = np.random.default_rng(np.random.SeedSequence([20261002, ss, 2, 360]))
    Rt, Rp = [], []
    for _ in range(2000):
        cal = np.sort(rng.choice(pool, 360, replace=False))
        t = cal[r - 1]
        Rt.append(np.mean(test < t))
        Rp.append(np.mean(pool < t))
    Rt, Rp = np.array(Rt), np.array(Rp)
    brng = np.random.default_rng(123)
    # empirical test bootstrap on a thinned set of 200 replicates (real resampling, not the binomial shortcut)
    sel = np.arange(0, 2000, 10)
    thr_sample = []
    rng2 = np.random.default_rng(np.random.SeedSequence([20261002, ss, 2, 360]))
    allthr = np.array([np.sort(rng2.choice(pool, 360, replace=False))[r - 1] for _ in range(2000)])
    boot = []
    for t in allthr[sel]:
        b = np.mean([np.mean(brng.choice(test, len(test)) < t) <= 0.05 for _ in range(100)])
        boot.append(b)
    mine = dict(attain_test=float(np.mean(Rt <= .05)), attain_vs_pool=float(np.mean(Rp <= .05)),
                boot=float(np.mean(boot)))
    j = D[ss]
    print(ss, "attain_test mine/json %.4f %.4f | vs_pool %.4f %.4f | boot(empirical, 200 reps) %.3f json(binomial) %.3f"
          % (mine["attain_test"], j["attain_test"], mine["attain_vs_pool"], j["attain_vs_pool"], mine["boot"],
             j["attain_test_bootstrap"]))
    if abs(mine["attain_test"] - j["attain_test"]) > 1e-9 or abs(mine["attain_vs_pool"] - j["attain_vs_pool"]) > 1e-9:
        bad.append(f"{ss} exact")
    if abs(mine["boot"] - j["attain_test_bootstrap"]) > 0.06:
        bad.append(f"{ss} boot")
    q = lambda a: float(np.quantile(a, 0.05))  # noqa: E731
    if abs(q(pool) - j["q05_pool"]) > 1e-9 or abs(q(test) - j["q05_test"]) > 1e-9:
        bad.append(f"{ss} quantiles")

rows = list(D.values())
att = np.array([x["attain_test"] for x in rows])
gap = np.array([x["q05_test"] - x["q05_pool"] for x in rows])
print("15-split mean %.3f sd %.3f se %.3f; frozen5 mean %.3f; extra10 mean %.3f" % (
    att.mean(), att.std(ddof=1), att.std(ddof=1) / np.sqrt(15), att[:5].mean(), att[5:].mean()))
print("pool-relative mean %.3f sd %.4f" % (np.mean([x["attain_vs_pool"] for x in rows]),
                                          np.std([x["attain_vs_pool"] for x in rows], ddof=1)))
print("corr(gap, attain) = %.3f ; Spearman = %.3f" % (np.corrcoef(gap, att)[0, 1], stats.spearmanr(gap, att)[0]))
print("splits < 0.8: %d, < 0.5: %d" % ((att < .8).sum(), (att < .5).sum()))
print("max within-1se share:", max(x["share_reps_within_1se"] for x in rows))
fr = json.load(open(ROOT / "results/v62_yale/yale_results.json"))["splits"]
d = max(abs(D[s]["attain_test"] - fr[str(s)]["test1"]["C"]["360"]["v61"]["attain"]) for s in (20261001, 20261002, 20261003, 20261004, 20261005))
print("max |diag - frozen| attainment over 5 frozen splits: %.2e" % d)
if d > 1e-9:
    bad.append("frozen reproduction")
print("PROBLEMS:", bad)
sys.exit(1 if bad else 0)
