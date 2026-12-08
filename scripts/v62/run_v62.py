"""v6.2 experiment runner. Usage: python scripts/v62/run_v62.py {real|synthetic} [dev|test] [reps]
Writes results/v62/<mode>_<part>.json and raw_<mode>_<part>.npz (never overwrites; aborts if output exists).
Real data: results/triagesafe/nhamcs_scores.npz (de-identified model scores, public NHAMCS).
Protocol: reports/v62/V62_EXPERIMENTAL_PROTOCOL.md
"""
import json
import platform
import sys
from pathlib import Path

import numpy as np
import scipy
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from triagesafe.alc_fs_v61 import marginal_threshold, naive_threshold  # noqa: E402
from triagesafe.v62.alc_fs_c import m0_threshold, m1_threshold, m2_threshold, platt_fit  # noqa: E402

ALPHA, DELTA = 0.05, 0.10
SPLIT_SEED = 20260901
KS_REAL = [4, 8, 16, 32, 64]
KS_SYN = [4, 8, 16, 32, 64]
METHODS_REAL = ["M0_v61", "M1_deff", "M2_subsample", "MARG", "NAIVE", "CAL05", "COST19"]
OUT = ROOT / "results" / "v62"


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return float(c - h), float(c + h)


def ece(p, y, bins=10):
    idx = np.minimum((p * bins).astype(int), bins - 1)
    tot = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            tot += m.mean() * abs(p[m].mean() - y[m].mean())
    return tot


def logit(s):
    s = np.clip(s, 1e-9, 1 - 1e-9)
    return np.log(s / (1 - s))


def rep_seed(model_id, K, i):
    return np.random.default_rng(np.random.SeedSequence([20260902, model_id, K, i]))


def counts(flag, y):
    return (int((flag & y).sum()), int((~flag & y).sum()), int((flag & ~y).sum()), int((~flag & ~y).sum()))


def summarize(R, F, DEF, C, brier, eceb, methods):
    out = {}
    for m in methods:
        r = R[m]
        reps = len(r)
        k = int((r <= ALPHA).sum())
        lo, hi = wilson(k, reps)
        tp, fn, fp, tn = C[m][:, 0], C[m][:, 1], C[m][:, 2], C[m][:, 3]
        sens = tp / np.maximum(tp + fn, 1)
        spec = tn / np.maximum(tn + fp, 1)
        prec = tp / np.maximum(tp + fp, 1)
        f1c = 2 * prec * sens / np.maximum(prec + sens, 1e-12)
        npv = tn / np.maximum(tn + fn, 1)
        f1n = 2 * npv * spec / np.maximum(npv + spec, 1e-12)
        out[m] = {"attain": k / reps, "attain_lo": lo, "attain_hi": hi, "R_mean": float(r.mean()),
                  "R_p95": float(np.percentile(r, 95)), "sens_mean": float(sens.mean()),
                  "flag_mean": float(F[m].mean()), "flag_median": float(np.median(F[m])),
                  "defer": float(DEF[m].mean()), "false_escalation": float((1 - spec).mean()),
                  "balanced_acc": float(((sens + spec) / 2).mean()), "macro_f1": float(((f1c + f1n) / 2).mean())}
    out["score_quality"] = {"brier_raw": float(brier[:, 0].mean()), "brier_platt": float(brier[:, 1].mean()),
                            "ece_raw": float(eceb[:, 0].mean()), "ece_platt": float(eceb[:, 1].mean())}
    return out


def run_real(part, reps, shift=0.0):
    d = np.load(ROOT / "results" / "triagesafe" / "nhamcs_scores.npz")
    cl = d["cluster"]
    y_all = d["crit_n"]
    uc = np.unique(cl)
    perm = np.random.default_rng(SPLIT_SEED).permutation(len(uc))
    half = len(uc) // 2
    sel = uc[perm[:half]] if part == "dev" else uc[perm[half:]]
    other = uc[perm[half:]] if part == "dev" else uc[perm[:half]]
    assert not set(sel) & set(other)
    mask = np.isin(cl, sel)
    _, cidx = np.unique(cl[mask], return_inverse=True)
    ncl = cidx.max() + 1
    y = y_all[mask]
    res, raw = {}, {}
    for mid, mname in enumerate(["C", "A"]):
        s = d[mname + "_n"][mask]
        ls = logit(s)
        res[mname] = {}
        for K in KS_REAL:
            R = {m: np.zeros(reps) for m in METHODS_REAL}
            F = {m: np.zeros(reps) for m in METHODS_REAL}
            DEF = {m: np.zeros(reps) for m in METHODS_REAL}
            C = {m: np.zeros((reps, 4), int) for m in METHODS_REAL}
            brier = np.zeros((reps, 2))
            eceb = np.zeros((reps, 2))
            for i in range(reps):
                rng = rep_seed(mid, K, i)
                inc = np.zeros(ncl, bool)
                inc[rng.choice(ncl, K, replace=False)] = True
                cal = inc[cidx]
                ev = ~cal
                cs = s[cal & y]
                cg = cidx[cal & y]
                ye = y[ev]
                lse = ls[ev] + (shift * ye)  # shift (SYNTHETIC perturbation) applies to critical evaluation visits only
                se = 1 / (1 + np.exp(-lse))
                T = {
                    "M0_v61": m0_threshold(cs, ALPHA, DELTA),
                    "M1_deff": m1_threshold(cs, cg, K, ALPHA, DELTA),
                    "M2_subsample": m2_threshold(cs, cg, ALPHA, DELTA, rng),
                    "MARG": marginal_threshold(cs, ALPHA) if len(cs) else -np.inf,
                    "NAIVE": naive_threshold(cs, ALPHA) if len(cs) else -np.inf,
                }
                a, b = platt_fit(ls[cal], y[cal])
                pe = 1 / (1 + np.exp(-(a + b * lse)))
                flags = {m: se >= t for m, t in T.items()}
                flags["CAL05"] = pe >= 0.5
                flags["COST19"] = pe >= 1 / 20
                for m in METHODS_REAL:
                    f = flags[m]
                    tp, fn, fp, tn = counts(f, ye)
                    C[m][i] = (tp, fn, fp, tn)
                    R[m][i] = fn / max(tp + fn, 1)
                    F[m][i] = f.mean()
                    DEF[m][i] = float(m in T and not np.isfinite(T[m]))
                brier[i] = (np.mean((se - ye) ** 2), np.mean((pe - ye) ** 2))
                eceb[i] = (ece(se, ye), ece(pe, ye))
            res[mname][K] = summarize(R, F, DEF, C, brier, eceb, METHODS_REAL)
            for m in METHODS_REAL:
                raw[f"{mname}_K{K}_{m}_R"] = R[m]
                raw[f"{mname}_K{K}_{m}_flag"] = F[m]
    meta = {"partition": part, "n_clusters": int(ncl), "n_visits": int(mask.sum()), "crit_share": float(y.mean()),
            "shift_logit_critical_eval": shift}
    return res, raw, meta


def run_synth(reps):
    res, raw = {}, {}
    methods = ["M0_v61", "M1_deff", "M1_oracle", "M2_subsample", "MARG", "NAIVE"]
    for tid, tau2 in enumerate([0.0, 0.1, 0.3]):
        rho = tau2 / (tau2 + 1)
        prng = np.random.default_rng(np.random.SeedSequence([20260903, tid]))
        P = 2000
        mu = prng.normal(0, np.sqrt(tau2), P)
        nc = 1 + prng.negative_binomial(1, 1 / 11, P)
        w = nc / nc.sum()
        res[f"tau2={tau2}"] = {"icc_true": rho}
        for K in KS_SYN:
            R = {m: np.zeros(reps) for m in methods}
            DEF = {m: np.zeros(reps) for m in methods}
            for i in range(reps):
                rng = rep_seed(100 + tid, K, i)
                ids = rng.choice(P, K, replace=False)
                sc = np.concatenate([rng.normal(mu[c], 1, nc[c]) for c in ids])
                gr = np.repeat(np.arange(K), nc[ids])
                T = {"M0_v61": m0_threshold(sc, ALPHA, DELTA), "M1_deff": m1_threshold(sc, gr, K, ALPHA, DELTA),
                     "M1_oracle": m1_threshold(sc, gr, K, ALPHA, DELTA, rho=rho),
                     "M2_subsample": m2_threshold(sc, gr, ALPHA, DELTA, rng),
                     "MARG": marginal_threshold(sc, ALPHA), "NAIVE": naive_threshold(sc, ALPHA)}
                rest = np.ones(P, bool)
                rest[ids] = False
                ww = w[rest] / w[rest].sum()
                for m, t in T.items():
                    R[m][i] = 0.0 if not np.isfinite(t) else float((ww * stats.norm.cdf(t - mu[rest])).sum())
                    DEF[m][i] = float(not np.isfinite(t))
            res[f"tau2={tau2}"][K] = {
                m: {"attain": float((R[m] <= ALPHA).mean()), "wilson": wilson(int((R[m] <= ALPHA).sum()), reps),
                    "R_mean": float(R[m].mean()), "defer": float(DEF[m].mean())} for m in methods}
            for m in methods:
                raw[f"t{tau2}_K{K}_{m}_R"] = R[m]
    return res, raw, {"SYNTHETIC": True, "note": "Gaussian clustered critical scores; population of 2000 clusters, NB cluster sizes mean 11"}


if __name__ == "__main__":
    mode = sys.argv[1]
    part = sys.argv[2] if mode == "real" else "synthetic"
    reps = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
    shift = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
    OUT.mkdir(parents=True, exist_ok=True)
    tag = f"{mode}_{part}" + (f"_shift{shift}" if shift else "")
    jf, nf = OUT / f"{tag}.json", OUT / f"raw_{tag}.npz"
    if jf.exists() or nf.exists():
        sys.exit(f"refusing to overwrite {jf}")
    res, raw, meta = run_real(part, reps, shift) if mode == "real" else run_synth(reps)
    manifest = {"alpha": ALPHA, "delta": DELTA, "reps": reps, "split_seed": SPLIT_SEED, "python": platform.python_version(),
                "numpy": np.__version__, "scipy": scipy.__version__,
                "protocol": "reports/v62/V62_EXPERIMENTAL_PROTOCOL.md", **meta}
    jf.write_text(json.dumps({"manifest": manifest, "results": res}, indent=1))
    np.savez_compressed(nf, **raw)
    print("wrote", jf)
