"""Quantifies the Newton-divergence defect in the frozen Platt fit (triagesafe/v62/alc_fs_c.py::platt_fit) and recomputes the
Platt-based baselines (CAL05, COST19) and Platt Brier/ECE with an independent optimiser (scipy BFGS, convergence checked).
Read-only with respect to the frozen record: writes only reports/v62_independent_review/platt_defect_results.json (refuses to overwrite).
Replicate draws are identical to run_v62.py (same SeedSequence scheme), TEST partition, 2000 replicates.
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy import optimize

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "scripts" / "v62"))
import verify_v62_independent as V  # noqa: E402
from triagesafe.v62.alc_fs_c import platt_fit  # noqa: E402

ALPHA = 0.05


def ece(p, y, bins=10):
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return sum((idx == b).mean() * abs(p[idx == b].mean() - y[idx == b].mean()) for b in range(bins) if (idx == b).any())


def fit_bfgs(x, y):
    def f(w):
        z = w[0] + w[1] * x
        return np.sum(np.logaddexp(0, z) - y * z)

    def g(w):
        z = w[0] + w[1] * x
        p = 1 / (1 + np.exp(-z))
        return np.array([np.sum(p - y), np.sum((p - y) * x)])

    r = optimize.minimize(f, [0.0, 1.0], jac=g, method="BFGS", options={"gtol": 1e-8, "maxiter": 200})
    return r.x, bool(r.success)


def main(reps=2000):
    out_path = HERE / "platt_defect_results.json"
    if out_path.exists():
        sys.exit("refusing to overwrite " + str(out_path))
    stored = json.load(open(ROOT / "results" / "v62" / "real_test.json"))["results"]
    res = {}
    for mid, model in enumerate("CA"):
        s, y, cidx, ncl = V.pool(model)
        ls = V.logit(s)
        for K in (4, 8, 16, 32, 64):
            div = 0
            nonconv = 0
            R = {"CAL05": [], "COST19": []}
            F = {"CAL05": [], "COST19": []}
            Rr = {"CAL05": [], "COST19": []}
            br, ec = [], []
            for i in range(reps):
                rng, inc = V.draw(mid, K, i, ncl)
                cal = inc[cidx]
                ev = ~cal
                a, b = platt_fit(ls[cal], y[cal])
                if not (abs(a) < 20 and abs(b) < 20):
                    div += 1
                w, ok = fit_bfgs(ls[cal], y[cal].astype(float))
                nonconv += (not ok)
                p = 1 / (1 + np.exp(-(w[0] + w[1] * ls[ev])))
                ye = y[ev]
                for m, cut in (("CAL05", 0.5), ("COST19", 0.05)):
                    f = p >= cut
                    R[m].append(float((~f & ye).sum() / ye.sum()) <= ALPHA)
                    F[m].append(float(f.mean()))
                br.append(np.mean((p - ye) ** 2))
                ec.append(ece(p, ye))
            st = stored[model][str(K)]
            res[f"{model}_K{K}"] = {
                "frozen_fit_diverged_share": div / reps, "bfgs_nonconverged_share": nonconv / reps,
                "stored": {m: {"attain": st[m]["attain"], "flag": st[m]["flag_mean"]} for m in ("CAL05", "COST19")},
                "corrected": {m: {"attain": float(np.mean(R[m])), "flag": float(np.mean(F[m]))} for m in ("CAL05", "COST19")},
                "stored_platt_brier_ece": [st["score_quality"]["brier_platt"], st["score_quality"]["ece_platt"]],
                "corrected_platt_brier_ece": [float(np.mean(br)), float(np.mean(ec))],
            }
    out_path.write_text(json.dumps(res, indent=1))
    for k, v in res.items():
        print(k, round(v["frozen_fit_diverged_share"], 3), v["bfgs_nonconverged_share"],
              {m: (round(v["stored"][m]["attain"], 2), round(v["corrected"][m]["attain"], 2), round(v["stored"][m]["flag"], 2),
                   round(v["corrected"][m]["flag"], 2)) for m in ("CAL05", "COST19")},
              [round(t, 3) for t in v["stored_platt_brier_ece"]], [round(t, 3) for t in v["corrected_platt_brier_ece"]])


if __name__ == "__main__":
    main()
