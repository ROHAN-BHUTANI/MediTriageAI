"""Corrected Platt-baseline re-analysis for v6.2 (versioned; frozen scripts/results are not modified).
Usage: python scripts/v62_corrected/run_platt_corrected.py {test|dev} [reps] [shift]
Same partition, seeds, replicate draws, evaluation sets and metric definitions as scripts/v62/run_v62.py (imported read-only).
Only the Platt-based baselines (CAL05: flag if p >= 0.5; COST19: flag if p >= 1/20) and Platt Brier/ECE are recomputed, with
triagesafe.v62.platt_v621.fit_platt. A failed fit is recorded as a failure (never replaced by another rule).
Outputs (never overwritten): results/v62_corrected/platt_<part>[_shift<s>].json and raw_platt_<part>[_shift<s>].npz
No tuning is performed on evaluation results.
"""
import json
import platform
import sys
import warnings
from pathlib import Path

import numpy as np
import scipy
from scipy.stats import binomtest

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "v62"))
import run_v62 as F0  # noqa: E402  (frozen runner, read-only import)
from triagesafe.v62.alc_fs_c import platt_fit as frozen_platt_fit  # noqa: E402
from triagesafe.v62.platt_v621 import PlattFitError, fit_platt, predict_proba  # noqa: E402

OUT = ROOT / "results" / "v62_corrected"
METHODS = ["CAL05", "COST19"]
CUTS = {"CAL05": 0.5, "COST19": 1 / 20}


def run(part, reps, shift):
    d = np.load(ROOT / "results" / "triagesafe" / "nhamcs_scores.npz")
    cl, y_all = d["cluster"], d["crit_n"]
    uc = np.unique(cl)
    perm = np.random.default_rng(F0.SPLIT_SEED).permutation(len(uc))
    half = len(uc) // 2
    sel = uc[perm[:half]] if part == "dev" else uc[perm[half:]]
    mask = np.isin(cl, sel)
    _, cidx = np.unique(cl[mask], return_inverse=True)
    ncl = cidx.max() + 1
    y = y_all[mask]
    res, raw = {}, {}
    for mid, mname in enumerate(["C", "A"]):
        s = d[mname + "_n"][mask]
        ls = F0.logit(s)
        res[mname] = {}
        for K in F0.KS_REAL:
            ok = np.zeros(reps, bool)
            frozen_div = np.zeros(reps, bool)
            nit = np.zeros(reps)
            gnorm = np.zeros(reps)
            R = {m: np.full(reps, np.nan) for m in METHODS}
            Fl = {m: np.full(reps, np.nan) for m in METHODS}
            C = {m: np.zeros((reps, 4), int) for m in METHODS}
            brier = np.full((reps, 2), np.nan)
            eceb = np.full((reps, 2), np.nan)
            errs = {}
            for i in range(reps):
                rng = F0.rep_seed(mid, K, i)
                inc = np.zeros(ncl, bool)
                inc[rng.choice(ncl, K, replace=False)] = True
                cal = inc[cidx]
                ev = ~cal
                ye = y[ev]
                lse = ls[ev] + shift * ye
                se = 1 / (1 + np.exp(-lse))
                fa, fb = frozen_platt_fit(ls[cal], y[cal])
                frozen_div[i] = not (abs(fa) < 20 and abs(fb) < 20)
                try:
                    fit = fit_platt(ls[cal], y[cal])
                    pe = predict_proba(fit, lse)
                except PlattFitError as e:
                    errs[str(e)] = errs.get(str(e), 0) + 1
                    continue
                ok[i] = True
                nit[i], gnorm[i] = fit.n_iter, fit.grad_norm
                for m in METHODS:
                    f = pe >= CUTS[m]
                    tp, fn, fp, tn = F0.counts(f, ye)
                    C[m][i] = (tp, fn, fp, tn)
                    R[m][i] = fn / max(tp + fn, 1)
                    Fl[m][i] = f.mean()
                brier[i] = (np.mean((se - ye) ** 2), np.mean((pe - ye) ** 2))
                eceb[i] = (F0.ece(se, ye), F0.ece(pe, ye))
            g = ok
            sub = lambda dct: {m: v[g] for m, v in dct.items()}  # noqa: E731
            summ = F0.summarize(sub(R), sub(Fl), {m: np.zeros(g.sum()) for m in METHODS}, sub(C), brier[g], eceb[g], METHODS)
            summ["fit"] = {"reps": reps, "failures": int((~g).sum()), "failure_reasons": errs,
                           "frozen_fit_diverged_share": float(frozen_div.mean()), "mean_iter": float(nit[g].mean()),
                           "max_iter": int(nit[g].max()), "max_grad_norm": float(gnorm[g].max())}
            for m in METHODS:
                summ[m]["attain_failures_as_miss"] = float(((R[m][g] <= F0.ALPHA).sum()) / reps)
            res[mname][K] = summ
            for m in METHODS:
                raw[f"{mname}_K{K}_{m}_R"] = R[m]
                raw[f"{mname}_K{K}_{m}_flag"] = Fl[m]
            raw[f"{mname}_K{K}_fit_ok"] = ok
    meta = {"partition": part, "n_clusters": int(ncl), "shift_logit_critical_eval": shift}
    return res, raw, meta


def compare(part, shift, res, raw):
    """Corrected vs frozen values, and paired comparisons against frozen M0/M1 on identical replicates."""
    tag = f"real_{part}" + (f"_shift{shift}" if shift else "")
    frozen = json.load(open(ROOT / "results" / "v62" / f"{tag}.json"))["results"]
    frozen_raw = np.load(ROOT / "results" / "v62" / f"raw_{tag}.npz")
    out = {"vs_frozen": {}, "paired": {}}
    for mname in ("C", "A"):
        for K in F0.KS_REAL:
            fz, nw = frozen[mname][str(K)], res[mname][K]
            out["vs_frozen"][f"{mname}_K{K}"] = {
                m: {"attain_frozen": fz[m]["attain"], "attain_corrected": nw[m]["attain"],
                    "flag_frozen": fz[m]["flag_mean"], "flag_corrected": nw[m]["flag_mean"],
                    "sens_frozen": fz[m]["sens_mean"], "sens_corrected": nw[m]["sens_mean"]} for m in METHODS}
            out["vs_frozen"][f"{mname}_K{K}"]["platt_brier_ece_frozen"] = [fz["score_quality"]["brier_platt"], fz["score_quality"]["ece_platt"]]
            out["vs_frozen"][f"{mname}_K{K}"]["platt_brier_ece_corrected"] = [nw["score_quality"]["brier_platt"], nw["score_quality"]["ece_platt"]]
            if K in (16, 32) and part == "test":
                ok = raw[f"{mname}_K{K}_fit_ok"]
                for other in ("M0_v61", "M1_deff"):
                    r_o = frozen_raw[f"{mname}_K{K}_{other}_R"][ok] <= F0.ALPHA
                    f_o = frozen_raw[f"{mname}_K{K}_{other}_flag"][ok]
                    r_c = raw[f"{mname}_K{K}_COST19_R"][ok] <= F0.ALPHA
                    f_c = raw[f"{mname}_K{K}_COST19_flag"][ok]
                    n01, n10 = int((~r_o & r_c).sum()), int((r_o & ~r_c).sum())
                    p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
                    fd = f_c - f_o  # positive = cost-sensitive flags more
                    bs = np.random.default_rng(3).choice(fd, (2000, len(fd))).mean(1)
                    out["paired"][f"{mname}_K{K}_COST19_vs_{other}"] = {
                        "attain_only_COST19": n01, "attain_only_other": n10, "mcnemar_p": float(p),
                        "flag_diff_COST19_minus_other": float(fd.mean()),
                        "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
    return out


if __name__ == "__main__":
    part = sys.argv[1]
    reps = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
    shift = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
    OUT.mkdir(parents=True, exist_ok=True)
    tag = f"platt_{part}" + (f"_shift{shift}" if shift else "")
    jf, nf = OUT / f"{tag}.json", OUT / f"raw_{tag}.npz"
    if jf.exists() or nf.exists():
        sys.exit(f"refusing to overwrite {jf}")
    res, raw, meta = run(part, reps, shift)
    comp = compare(part, shift, res, raw)
    manifest = {"alpha": F0.ALPHA, "delta": F0.DELTA, "reps": reps, "split_seed": F0.SPLIT_SEED, "python": platform.python_version(),
                "numpy": np.__version__, "scipy": scipy.__version__, "corrected_fit": "triagesafe/v62/platt_v621.py",
                "note": "CORRECTED values; frozen originals remain in results/v62/", **meta}
    jf.write_text(json.dumps({"manifest": manifest, "results": res, "comparison": comp}, indent=1))
    np.savez_compressed(nf, **raw)
    print("wrote", jf)
