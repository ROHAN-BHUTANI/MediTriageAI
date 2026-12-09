"""Independent re-check of Yale results for split 20261001 (own rank/R code, fresh model fit, JSON comparison)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path(__file__).resolve().parents[2]
SS = 20261001
res = json.load(open(ROOT / "results/v62_yale/yale_results.json"))["splits"][str(SS)]
df = pd.read_pickle(ROOT / "data/external_yale/slim/yale_slim.pkl")
df = df[df.esi.notna()].reset_index(drop=True)
crit = df.esi.isin([1, 2]).to_numpy()
site = df.dep_name.to_numpy()
feat = ["age", "triage_vital_hr", "triage_vital_sbp", "triage_vital_dbp", "triage_vital_rr", "triage_vital_o2",
        "triage_vital_o2_device", "triage_vital_temp"] + [c for c in df.columns if c.startswith("cc_")]
X = df[feat].apply(pd.to_numeric, errors="coerce")
for c in ["gender", "arrivalmode", "arrivalhour_bin", "arrivalday", "arrivalmonth"]:
    X[c] = df[c].astype("category").cat.codes
leak = [c for c in X.columns if c in ("esi", "disposition", "dep_name") or "dispo" in c or c.startswith("esi")]
print("leaky feature names:", leak)

rs = np.random.default_rng(SS)
part = np.empty(len(df), dtype=object)
for s in "ABC":
    idx = rs.permutation(np.where(site == s)[0])
    a, b = int(0.4 * len(idx)), int(0.7 * len(idx))
    part[idx[:a]], part[idx[a:b]], part[idx[b:]] = "train", "cal", "test"
print("partition counts:", pd.Series(part).value_counts().to_dict())
clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, early_stopping=False, random_state=SS)
clf.fit(X[part == "train"], crit[part == "train"])
S = clf.predict_proba(X)[:, 1]


def rank_independent(n, a=0.05, d=0.10):
    # largest r with P(Bin(n,a) >= r) >= 1-d  <=> r <= binom.ppf(d, n, a)  (ppf = smallest k with cdf>=d)
    k = int(stats.binom.ppf(d, n, a))
    while stats.binom.sf(k - 1, n, a) < 1 - d:
        k -= 1
    while stats.binom.sf(k, n, a) >= 1 - d:
        k += 1
    return k


mismatch = {}
for si, s in enumerate("ABC"):
    pool = S[(site == s) & (part == "cal") & crit]
    tc = S[(site == s) & (part == "test") & crit]
    ta = S[(site == s) & (part == "test")]
    print(s, "AUROC-free check: cal/test critical", len(pool), len(tc))
    for n in [45, 360]:
        rng = np.random.default_rng(np.random.SeedSequence([20261002, SS, si, n]))
        R, F = [], []
        r = rank_independent(n)
        for _ in range(2000):
            cal = np.sort(rng.choice(pool, size=n, replace=False))
            t = -np.inf if r == 0 else cal[r - 1]
            R.append((tc < t).sum() / len(tc))
            F.append((ta >= t).mean())
        att = float(np.mean(np.array(R) <= 0.05))
        j = res["test1"][s][str(n)]["v61"]
        mismatch[f"{s}{n}"] = (att, j["attain"], float(np.mean(F)), j["flag"], r)
        print(s, n, "rank", r, "attain mine/json %.4f %.4f  flag %.4f %.4f" % mismatch[f"{s}{n}"][:4])
# rank table vs known n_min values
print("n_min check: rank(44)=%d rank(45)=%d rank(22,a=.1)=%d" % (rank_independent(44), rank_independent(45), rank_independent(22, .1)))
bad = [k for k, v in mismatch.items() if abs(v[0] - v[1]) > 1e-9 or abs(v[2] - v[3]) > 1e-9]
print("MISMATCHES:", bad)
sys.exit(1 if bad else 0)
