"""Apply Conformal Risk Control to saved class probabilities and produce paper tables/figures.

Works on ANY model's probabilities (LightGBM now, XLM-R fusion from the pod later):
    python scripts/ts_conformal.py --probs fusion_lgbm_sqrtw
    python scripts/ts_conformal.py --probs fusion_la/probs_english --final

Dev mode : calibrate on VAL-B (patient-grouped), verify guarantee by repeated splits inside VAL-B.
Final    : calibrate lam on all of VAL-B, report on the sealed TEST set once.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from triagesafe import crc  # noqa: E402
from triagesafe import data as D  # noqa: E402
from triagesafe.metrics import logit_adjust, triage_metrics  # noqa: E402

OUT = D.ROOT / "results" / "triagesafe"
ALPHAS = [0.01, 0.02, 0.05, 0.10]


def load_probs(spec: str, split: str):
    p = Path(spec)
    f = OUT / (f"{spec}_{split}.npy" if "/" in spec else f"probs_{spec}_{split}.npy")
    return np.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", default="fusion_lgbm_sqrtw")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--reps", type=int, default=200)
    a = ap.parse_args()

    va, te = D.load_split("val"), D.load_split("test")
    yva, yte = D.labels(va), D.labels(te)
    _, ib = D.grouped_halves(va, seed=0)  # deterministic; identical to the baselines run
    Pva, Pte = load_probs(a.probs, "val"), load_probs(a.probs, "test")
    Pc, yc, gc = Pva[ib], yva[ib], va.subject_id.to_numpy()[ib]

    res = {"model": a.probs, "n_calibration": int(len(ib)), "mode": "final" if a.final else "dev",
           "operating_points": [], "coverage_check": []}

    # reference rows: plain argmax
    ev_P, ev_y, ev_df = (Pte, yte, te) if a.final else (Pc, yc, va.iloc[ib])
    res["argmax"] = triage_metrics(ev_y, ev_P.argmax(1), ev_P)

    for alpha in ALPHAS:
        lam_c, lam_each = crc.crc_critical(Pc, yc, alpha, alpha)
        lam_m = crc.crc_marginal(Pc, yc, alpha / 4)  # alpha/4 on the 0-1 scaled loss ~ expected levels of under-triage
        row = {"alpha": alpha, "lam_critical": lam_c, "lam_per_class": lam_each, "lam_marginal": lam_m}
        for tag, lam in (("critical", lam_c), ("marginal", lam_m)):
            pred = crc.ordinal_quantile(ev_P, lam)
            m = triage_metrics(ev_y, pred, None)
            crit = ev_y <= 1
            flagged = pred <= 1
            row[tag] = {
                "s1_recall_as_critical": float((pred[ev_y == 0] <= 1).mean()),
                "s2_recall_as_critical": float((pred[ev_y == 1] <= 1).mean()),
                "critical_miss": float((pred[crit] > 1).mean()),
                "flag_rate": float(flagged.mean()),
                "flag_ppv": float(crit[flagged].mean()) if flagged.any() else float("nan"),
                "expected_under_levels": float(np.clip(pred - ev_y, 0, None).mean()),
                "accuracy": m["accuracy"], "macro_f1": m["macro_f1"], "balanced_accuracy": m["balanced_accuracy"],
                "over_triage_rate": m["over_triage_rate"], "qwk": m["qwk"],
            }
        # group-conditional (Mondrian) CRC by arrival mode - fixes the walk-in vs ambulance gap
        g_cal = va.iloc[ib]["arrival_transport"].fillna("UNKNOWN").to_numpy()
        g_ev = ev_df["arrival_transport"].fillna("UNKNOWN").to_numpy()
        lams_g, _ = crc.crc_critical_grouped(Pc, yc, g_cal, alpha, alpha)
        pg = crc.predict_grouped(ev_P, g_ev, lams_g)
        crit = ev_y <= 1
        row["mondrian_transport"] = {
            "lams": lams_g, "critical_miss": float((pg[crit] > 1).mean()), "flag_rate": float((pg <= 1).mean()),
            "flag_ppv": float(crit[pg <= 1].mean()), "accuracy": float((pg == ev_y).mean()),
            "critical_miss_by_group": {gv: float((pg[(g_ev == gv) & crit] > 1).mean()) for gv in lams_g if ((g_ev == gv) & crit).sum() >= 100},
        }
        # subgroup audit at the critical-guarantee operating point (race used for AUDIT ONLY)
        pred = crc.ordinal_quantile(ev_P, lam_c)
        aud = {}
        for col in ("race", "gender", "arrival_transport"):
            vals = ev_df[col].fillna("UNKNOWN").to_numpy()
            top = [v for v, c in zip(*np.unique(vals, return_counts=True)) if (vals[ev_y <= 1] == v).sum() >= 200]
            aud[col] = {str(v): {"n_critical": int(((vals == v) & (ev_y <= 1)).sum()),
                                 "critical_miss": float((pred[(vals == v) & (ev_y <= 1)] > 1).mean())} for v in top}
        row["subgroup_audit_critical_miss"] = aud
        res["operating_points"].append(row)
        print(f"alpha={alpha:.2f}  lam_crit={lam_c:.3f} -> critical_miss={row['critical']['critical_miss']:.4f} "
              f"flag_rate={row['critical']['flag_rate']:.3f} ppv={row['critical']['flag_ppv']:.3f} "
              f"acc={row['critical']['accuracy']:.3f} | marginal: under_levels={row['marginal']['expected_under_levels']:.4f} "
              f"acc={row['marginal']['accuracy']:.3f}")
        mg = row["mondrian_transport"]
        print(f"      mondrian(transport): miss_by_group={ {k: round(v,4) for k,v in mg['critical_miss_by_group'].items()} } flag_rate={mg['flag_rate']:.3f}")

    # empirical validity of the guarantee (repeated grouped splits inside VAL-B)
    for alpha in ALPHAS:
        risks, flags, over = crc.coverage_experiment(Pc, yc, gc, alpha, n_rep=a.reps, mode="critical")
        res["coverage_check"].append({
            "alpha": alpha, "mean_critical_miss": float(risks.mean()), "p95_critical_miss": float(np.percentile(risks, 95)),
            "max_critical_miss": float(risks.max()), "frac_reps_above_alpha": float((risks > alpha).mean()),
            "mean_flag_rate": float(flags.mean()),
        })
        print(f"[coverage alpha={alpha:.2f}] mean miss={risks.mean():.4f} max={risks.max():.4f} reps>alpha={(risks>alpha).mean():.3f}")

    res["tradeoff_curve"] = crc.tradeoff_curve(ev_P, ev_y)
    tag = a.probs.replace("/", "_")
    out = OUT / f"conformal_{tag}_{'final' if a.final else 'dev'}.json"
    out.write_text(json.dumps(res, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
