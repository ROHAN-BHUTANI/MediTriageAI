"""Independent re-implementation audit for v6.2 (shares only the seeding scheme and the data file with run_v62.py).
Re-derives M0 and M1 thresholds with pure-Python exact binomial arithmetic and a manual ANOVA ICC, replays the
test-partition draws for a subset of replicates, and compares per-replicate risk R with the raw arrays.
Also checks split disjointness, recomputes attainment and Wilson CIs from raw arrays, and compares with the JSON.
Output: results/v62/audit_v62.json (refuses to overwrite).
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "v62"
ALPHA, DELTA = 0.05, 0.10


def cdf(n, k, p):
    if k < 0:
        return 0.0
    return sum(math.comb(n, j) * p ** j * (1 - p) ** (n - j) for j in range(0, min(k, n) + 1))


def rank_exact(n):
    r = 0
    while r + 1 <= n and cdf(n, r, ALPHA) <= DELTA:  # P(Bin >= r+1) = 1 - cdf(r) >= 1 - delta
        r += 1
    return r


def probit_ranks(x):
    n = len(x)
    order = sorted(range(n), key=lambda i: x[i])
    rk = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and x[order[j + 1]] == x[order[i]]:
            j += 1
        for t in range(i, j + 1):
            rk[order[t]] = (i + j) / 2 + 1
        i = j + 1
    from statistics import NormalDist
    nd = NormalDist()
    return [nd.inv_cdf(r / (n + 1)) for r in rk]


def icc_manual(x, g):
    n = len(x)
    if n < 3:
        return 0.0
    z = probit_ranks(list(x))
    groups = {}
    for zi, gi in zip(z, g):
        groups.setdefault(gi, []).append(zi)
    k = len(groups)
    if k < 2 or n - k < 1:
        return 0.0
    gm = sum(z) / n
    ssb = ssw = 0.0
    sq = 0.0
    for v in groups.values():
        m = sum(v) / len(v)
        ssb += len(v) * (m - gm) ** 2
        ssw += sum((a - m) ** 2 for a in v)
        sq += len(v) ** 2
    msb, msw = ssb / (k - 1), ssw / (n - k)
    n0 = (n - sq / n) / (k - 1)
    den = msb + (n0 - 1) * msw
    return 0.0 if den <= 0 else min(1.0, max(0.0, (msb - msw) / den))


def m0(x):
    s = sorted(x)
    r = rank_exact(len(s))
    return -math.inf if r == 0 else s[r - 1]


def m1(x, g, K):
    n = len(x)
    if n < 2 or K < 2:
        return -math.inf
    rho = icc_manual(x, g)
    deff = max(1.0, 1.0 + (n / K - 1.0) * rho)
    ne = int(math.floor(n / deff + 1e-12))
    re = rank_exact(ne) if ne >= 1 else 0
    if re == 0:
        return -math.inf
    r = max(1, int(math.floor(re * (n + 1) / (ne + 1))))
    return sorted(x)[r - 1]


def main(part="test", model="C", mid=0, Ks=(8, 32), nrep=150):
    out = OUT / "audit_v62.json"
    if out.exists():
        sys.exit("refusing to overwrite " + str(out))
    d = np.load(ROOT / "results" / "triagesafe" / "nhamcs_scores.npz")
    cl, y_all = d["cluster"], d["crit_n"]
    uc = np.unique(cl)
    perm = np.random.default_rng(20260901).permutation(len(uc))
    half = len(uc) // 2
    dev, test = set(uc[perm[:half]]), set(uc[perm[half:]])
    report = {"split_disjoint": not (dev & test), "split_sizes": [len(dev), len(test)], "replay": {}}
    sel = np.array(sorted(test if part == "test" else dev))
    mask = np.isin(cl, sel)
    _, cidx = np.unique(cl[mask], return_inverse=True)
    ncl = cidx.max() + 1
    s = d[model + "_n"][mask]
    y = y_all[mask]
    raw = np.load(OUT / f"raw_real_{part}.npz")
    maxdiff = {"M0_v61": 0.0, "M1_deff": 0.0}
    leak = 0
    for K in Ks:
        for i in range(nrep):
            rng = np.random.default_rng(np.random.SeedSequence([20260902, mid, K, i]))
            inc = np.zeros(ncl, bool)
            inc[rng.choice(ncl, K, replace=False)] = True
            cal = inc[cidx]
            leak += int((cal & ~inc[cidx]).sum()) + int(((~cal) & inc[cidx]).sum())
            cs = [float(v) for v in s[cal & y]]
            cg = [int(v) for v in cidx[cal & y]]
            ev = ~cal
            for name, t in (("M0_v61", m0(cs)), ("M1_deff", m1(cs, cg, K))):
                crit = ev & y
                R = float((s[crit] < t).sum() / crit.sum()) if np.isfinite(t) else 0.0
                maxdiff[name] = max(maxdiff[name], abs(R - float(raw[f"{model}_K{K}_{name}_R"][i])))
    report["replay"] = {"partition": part, "model": model, "Ks": list(Ks), "replicates_per_K": nrep,
                        "max_abs_diff_R_vs_runner": maxdiff, "calibration_eval_overlap_rows": leak}
    js = json.load(open(OUT / f"real_{part}.json"))["results"]
    chk = {}
    worst = 0.0
    for mname in ("C", "A"):
        for K, blk in js[mname].items():
            for m, v in blk.items():
                if m == "score_quality":
                    continue
                r = raw[f"{mname}_K{K}_{m}_R"]
                k = int((r <= ALPHA).sum())
                ci = binomtest(k, len(r)).proportion_ci(confidence_level=0.95, method="wilson")
                worst = max(worst, abs(k / len(r) - v["attain"]), abs(ci.low - v["attain_lo"]), abs(ci.high - v["attain_hi"]))
    chk["max_abs_diff_attain_and_wilson_vs_json"] = worst
    report["aggregate_recheck"] = chk
    report["n_min_checks"] = {"alpha.05_delta.10": rank_exact(45) >= 1 and rank_exact(44) == 0,
                              "first_feasible_n": next(n for n in range(1, 100) if rank_exact(n) >= 1)}
    out.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
