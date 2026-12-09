"""Independent verification of the corrected Platt re-analysis (separate from the implementation's unit tests).
Re-derives, with different code (scipy.optimize BFGS with analytic gradient, own sigmoid/ECE/Brier, own paired statistics):
  * coefficient agreement and first-order optimality for the corrected fit on a sample of replicates;
  * probability validity and decision (flag) agreement with the corrected stored flag rates;
  * recomputed attainment, flag rate, Brier, ECE from the replicate arrays for a sample of replicates;
  * consistency of the stored JSON with the raw arrays (attainment, Wilson CI) and with the frozen record (frozen values untouched: hashes);
  * paired statistics (manual exact McNemar, t-interval) against the stored paired table;
  * determinism: identical refit.
Writes results/v62_corrected/verification_corrected.json (refuses to overwrite).
"""
import hashlib
import json
import math
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy import optimize
from scipy.stats import binomtest

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "reports" / "v62_independent_review"))
sys.path.insert(0, str(ROOT / "scripts" / "v62"))
import verify_v62_independent as V  # noqa: E402
from triagesafe.v62.platt_v621 import fit_platt  # noqa: E402

OUTD = ROOT / "results" / "v62_corrected"
ALPHA = 0.05


def sig(z):
    return np.where(z >= 0, 1 / (1 + np.exp(-np.abs(z))), np.exp(-np.abs(z)) / (1 + np.exp(-np.abs(z))))


def bfgs(x, y, ridge=1e-6):
    def f(w):
        z = w[0] + w[1] * x
        return np.sum(np.logaddexp(0, z) - y * z) + 0.5 * ridge * (w @ w)

    def g(w):
        p = sig(w[0] + w[1] * x)
        return np.array([np.sum(p - y), np.sum((p - y) * x)]) + ridge * w

    w = optimize.minimize(f, [0.0, 0.5], jac=g, method="BFGS", options={"gtol": 1e-9}).x
    return w, float(np.abs(g(w)).max())


def ece10(p, y):
    t = 0.0
    for b in range(10):
        lo, hi = b / 10, (b + 1) / 10
        m = (p >= lo) & ((p < hi) if b < 9 else (p <= hi))
        if m.any():
            t += m.mean() * abs(p[m].mean() - y[m].mean())
    return t


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main(shift_tag=""):
    out_path = OUTD / "verification_corrected.json"
    if out_path.exists():
        sys.exit("refusing to overwrite " + str(out_path))
    rep = {}
    # --- A. replicate-level recomputation (TEST, no shift), sample of replicates
    stored = json.load(open(OUTD / "platt_test.json"))
    raw = np.load(OUTD / "raw_platt_test.npz")
    chk = {"max_coef_diff": 0.0, "max_grad_at_corrected": 0.0, "prob_invalid": 0, "max_flag_diff": 0.0, "max_R_diff": 0.0,
           "determinism_ok": True, "fits_checked": 0, "fit_failures_in_sample": 0}
    for mid, model in enumerate("CA"):
        s, y, cidx, ncl = V.pool(model)
        ls = V.logit(s)
        for K in (4, 16, 32, 64):
            for i in range(0, 2000, 40):
                rng, inc = V.draw(mid, K, i, ncl)
                cal = inc[cidx]
                ev = ~cal
                x, yy = ls[cal], y[cal].astype(float)
                if not raw[f"{model}_K{K}_fit_ok"][i]:
                    chk["fit_failures_in_sample"] += 1
                    continue
                f1 = fit_platt(x, yy)
                f2 = fit_platt(x, yy)
                chk["determinism_ok"] &= (f1 == f2)
                w, gnorm = bfgs(x, yy)
                chk["max_coef_diff"] = max(chk["max_coef_diff"], float(np.abs(w - [f1.a, f1.b]).max()))
                chk["max_grad_at_corrected"] = max(chk["max_grad_at_corrected"], float(np.abs(np.array([
                    np.sum(sig(f1.a + f1.b * x) - yy) + 1e-6 * f1.a, np.sum((sig(f1.a + f1.b * x) - yy) * x) + 1e-6 * f1.b])).max()))
                p = sig(w[0] + w[1] * ls[ev])
                chk["prob_invalid"] += int((~np.isfinite(p)).sum() + (p < 0).sum() + (p > 1).sum())
                ye = y[ev]
                for m, cut in (("CAL05", 0.5), ("COST19", 0.05)):
                    fl = p >= cut
                    chk["max_flag_diff"] = max(chk["max_flag_diff"], abs(float(fl.mean()) - float(raw[f"{model}_K{K}_{m}_flag"][i])))
                    chk["max_R_diff"] = max(chk["max_R_diff"], abs(float((~fl & ye).sum() / ye.sum()) - float(raw[f"{model}_K{K}_{m}_R"][i])))
                    chk["fits_checked"] += 1
    rep["A_replicate_recomputation"] = chk
    # --- B. JSON vs raw arrays (attainment, Wilson CI, failures)
    worst = 0.0
    for model in "CA":
        for K, blk in stored["results"][model].items():
            ok = raw[f"{model}_K{K}_fit_ok"]
            for m in ("CAL05", "COST19"):
                r = raw[f"{model}_K{K}_{m}_R"][ok]
                k = int((r <= ALPHA).sum())
                ci = binomtest(k, len(r)).proportion_ci(confidence_level=0.95, method="wilson")
                v = blk[m]
                worst = max(worst, abs(k / len(r) - v["attain"]), abs(ci.low - v["attain_lo"]), abs(ci.high - v["attain_hi"]),
                            abs(float(np.mean(raw[f"{model}_K{K}_{m}_flag"][ok])) - v["flag_mean"]))
            assert blk["fit"]["failures"] == int((~ok).sum())
    rep["B_json_vs_raw_max_abs_diff"] = worst
    # --- C. paired statistics, independent
    frozen_raw = np.load(ROOT / "results" / "v62" / "raw_real_test.npz")
    pc = {}
    for key, v in stored["comparison"]["paired"].items():
        model, K, _, _, other = key.split("_")[0], key.split("_")[1], None, None, key.split("_vs_")[1]
        ok = raw[f"{model}_{K}_fit_ok"]
        a = frozen_raw[f"{model}_{K}_{other}_R"][ok] <= ALPHA
        b = raw[f"{model}_{K}_COST19_R"][ok] <= ALPHA
        n01, n10 = int((~a & b).sum()), int((a & ~b).sum())
        nd = n01 + n10
        p = min(1.0, 2 * sum(math.comb(nd, j) for j in range(0, min(n01, n10) + 1)) / 2 ** nd) if nd else 1.0
        fd = raw[f"{model}_{K}_COST19_flag"][ok] - frozen_raw[f"{model}_{K}_{other}_flag"][ok]
        se = fd.std(ddof=1) / math.sqrt(len(fd))
        pc[key] = {"discordant_match": [n01, n10] == [v["attain_only_COST19"], v["attain_only_other"]],
                   "p_manual": p, "p_stored": v["mcnemar_p"], "mean_diff_match": abs(fd.mean() - v["flag_diff_COST19_minus_other"]) < 1e-12,
                   "t_ci": [float(fd.mean() - 1.96 * se), float(fd.mean() + 1.96 * se)], "stored_ci": v["ci95"]}
    rep["C_paired"] = pc
    # --- D. Brier / ECE recomputation for one cell, with own formulas
    s, y, cidx, ncl = V.pool("C")
    ls = V.logit(s)
    br, ec = [], []
    for i in range(0, 2000, 10):
        rng, inc = V.draw(0, 32, i, ncl)
        cal = inc[cidx]
        if not raw["C_K32_fit_ok"][i]:
            continue
        w, _ = bfgs(ls[cal], y[cal].astype(float))
        p = sig(w[0] + w[1] * ls[~cal])
        br.append(np.mean((p - y[~cal]) ** 2))
        ec.append(ece10(p, y[~cal]))
    q = stored["results"]["C"]["32"]["score_quality"]
    rep["D_C_K32_brier_ece_sampled"] = {"brier_recomputed": float(np.mean(br)), "ece_recomputed": float(np.mean(ec)),
                                        "brier_stored": q["brier_platt"], "ece_stored": q["ece_platt"]}
    # --- E. frozen record untouched
    rep["E_frozen_hashes"] = {p: sha(ROOT / p) for p in ("results/v62/real_test.json", "results/v62/raw_real_test.npz",
                                                          "triagesafe/v62/alc_fs_c.py", "scripts/v62/run_v62.py")}
    enc = lambda o: o.item() if hasattr(o, "item") else str(o)  # noqa: E731  (numpy scalars)
    out_path.write_text(json.dumps(rep, indent=1, default=enc))
    print(json.dumps(rep, indent=1, default=enc))


if __name__ == "__main__":
    main()
