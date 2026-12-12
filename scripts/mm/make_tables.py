"""Build manuscript tables (markdown) from results/mm/{summary.json,runs,ext}. Aggregates only."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results" / "mm"
S = json.load(open(R / "summary.json"))
M = S["models"]
SPEC = ["CARDIO_PULM", "ED", "ENT_OPHTHALMO", "GEN_MED", "GI", "NEURO", "OBGYN", "ONCOLOGY_HEME", "ORTHO", "PEDS", "PSYCH",
        "RENAL_URO", "SURGERY"]
URG = ["Low", "Medium", "High", "Critical"]
LAB = {"text_mt": "Text only (MLP)", "struct_mt": "Vitals/structured only (MLP)", "concat_mt": "Concatenation fusion",
       "concat_st_urg": "Concat, urgency-only (single-task)", "concat_st_spec": "Concat, specialist-only (single-task)",
       "gated_plain_mt": "Gated fusion (no mask, no aug.)", "gated_ind_mt": "Gated + missing indicators",
       "gated_aug_noind_mt": "Gated + mask augmentation only", "concat_ind_aug_mt": "Concat + indicators + augmentation",
       "proposed_mt": "Gated + indicators + augmentation (candidate)", "proposed_st_urg": "Candidate, urgency-only",
       "proposed_st_spec": "Candidate, specialist-only", "lgbm_concat": "LightGBM text-emb + structured",
       "lgbm_struct": "LightGBM structured only"}


def pm(v, d=3):
    return f"{v[0]:.{d}f} ± {v[1]:.{d}f}"


def ci(b, d=3):
    return f"{b[0]:.{d}f} [{b[1]:.{d}f}, {b[2]:.{d}f}]"


def runs(name):
    return [json.load(open(f)) for f in sorted((R / "runs").glob(f"{name}_s[0-9].json"))]


def main():
    L = []
    L.append("## Table 1. Main results (test set; mean ± sd over seeds; bootstrap = patient-grouped, 1000 resamples, seed-averaged)\n")
    L.append("| Model | Seeds | Urgency macro-F1 [95% CI] | Urgency weighted-F1 | Critical (ESI1) recall [95% CI] | Under-triage (High/Crit -> Low/Med) | Specialist macro-F1 [95% CI] | Specialist weighted-F1 | Urg ECE raw/temp-scaled | ms/1000 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for n, r in M.items():
        L.append(f"| {LAB[n]} | {r['n_seeds']} | {pm(r['urg_macro_f1'])} {ci(r['boot_urg_macro_f1'])[5:]} | {pm(r['urg_weighted_f1'])} | {pm(r['critical_recall'])} {ci(r['boot_critical_recall'])[5:]} | {pm(r['under_triage'])} | {pm(r['spec_macro_f1'])} {ci(r['boot_spec_macro_f1'])[5:]} | {pm(r['spec_weighted_f1'])} | {r['urg_ece'][0]:.3f}/{r['urg_ece_ts'][0]:.3f} | {r['ms_per_1000'][0]:.0f} |")
    L.append("\n## Table 2. Paired differences on identical test cases (patient-grouped bootstrap, seed-averaged metrics; positive = first model better; not a significance test)\n")
    L.append("| Comparison | Urgency macro-F1 | Critical recall | Under-triage (neg = better) | Specialist macro-F1 |")
    L.append("|---|---|---|---|---|")
    for k, d in S["paired_differences"].items():
        L.append(f"| {k} | {ci(d['urg_macro_f1'])} | {ci(d['critical_recall'])} | {ci(d['under_triage'])} | {ci(d['spec_macro_f1'])} |")
    L.append("\n## Table 3. Urgency per-class precision / recall / F1 (mean over seeds), test support in brackets\n")
    L.append("| Model | " + " | ".join(f"{u}" for u in URG) + " |")
    L.append("|---|---|---|---|---|")
    for n in ["text_mt", "struct_mt", "concat_mt", "proposed_mt", "lgbm_concat"]:
        rs = runs(n)
        if not rs:
            continue
        cells = []
        for u in URG:
            pc = [r["urgency"]["per_class"][u] for r in rs]
            cells.append("{:.2f} / {:.2f} / {:.2f} ({})".format(*(np.mean([p[k] for p in pc]) for k in ("precision", "recall", "f1")), pc[0]["support"]))
        L.append(f"| {LAB[n]} | " + " | ".join(cells) + " |")
    L.append("\n## Table 4. Urgency confusion matrices (rows = true, columns = predicted; mean counts over seeds)\n")
    for n in ["concat_mt", "proposed_mt", "lgbm_concat"]:
        rs = runs(n)
        if not rs:
            continue
        cm = np.mean([np.array(r["urgency"]["confusion"]) for r in rs], 0)
        L.append(f"**{LAB[n]}**\n\n| true \\ pred | " + " | ".join(URG) + " |\n|---|---|---|---|---|")
        for i, u in enumerate(URG):
            L.append(f"| {u} | " + " | ".join(f"{x:.0f}" for x in cm[i]) + " |")
        L.append("")
    L.append("## Table 5. Specialist (admitted patients only) per-class metrics, mean over seeds\n")
    for n in ["concat_mt", "proposed_mt"]:
        rs = runs(n)
        if not rs:
            continue
        L.append(f"**{LAB[n]}**\n\n| Class | Test support | Precision | Recall | F1 | Included in macro-F1 (support>0) | Included in macro-F1 (support>=50) |\n|---|---|---|---|---|---|---|")
        f_all, f_50 = [], []
        for i, c in enumerate(SPEC):
            pc = [r["specialist"]["per_class"][str(i)] for r in rs]
            sup = pc[0]["support"]
            p, rc, f = (np.mean([x[k] for x in pc]) for k in ("precision", "recall", "f1"))
            if sup > 0:
                f_all.append(f)
            if sup >= 50:
                f_50.append(f)
            L.append(f"| {c} | {sup} | {p:.2f} | {rc:.2f} | {f:.2f} | {'yes' if sup > 0 else 'no (unsupported)'} | {'yes' if sup >= 50 else 'no (support < 50)'} |")
        L.append(f"\nMacro-F1 over supported classes (support>0, {len(f_all)} classes) = {np.mean(f_all):.3f}; over classes with support>=50 ({len(f_50)} classes) = {np.mean(f_50):.3f}.\n")
    L.append("## Table 6. Missing-modality robustness (mean over seeds): urgency macro-F1 / critical recall / specialist macro-F1\n")
    conds = ["complete", "vit10", "vit30", "vit50", "vit100", "txt30", "txt50", "both", "text_drop"]
    L.append("| Model | " + " | ".join(conds) + " |")
    L.append("|---|" + "---|" * len(conds))
    ext = {}
    for f in sorted((R / "ext").glob("*_s[0-9].json")):
        j = json.load(open(f))
        ext.setdefault(j["name"], []).append(j)
    for n, r in M.items():
        cells = []
        for c in conds:
            if c == "complete":
                cells.append(f"{r['urg_macro_f1'][0]:.3f} / {r['critical_recall'][0]:.2f} / {r['spec_macro_f1'][0]:.3f}")
            elif c in ("txt30", "txt50", "both") and n in ext:
                v = [e["conditions"][c] for e in ext[n]]
                cells.append("{:.3f} / {:.2f} / {:.3f}*".format(*(np.mean([x[k] for x in v]) for k in ("urg_macro_f1", "critical_recall", "spec_macro_f1"))))
            else:
                k = f"{c}."
                if f"{k}urg_macro_f1" in r["robustness"]:
                    cells.append("{:.3f} / {:.2f} / {:.3f}".format(r["robustness"][k + "urg_macro_f1"], r["robustness"][k + "critical_recall"], r["robustness"][k + "spec_macro_f1"]))
                else:
                    cells.append("n/a")
        L.append(f"| {LAB[n]} | " + " | ".join(cells) + " |")
    L.append("\n*Neural txt30/txt50/both come from the retrained checkpoint-enabled runs (see Table 7); all other cells come from the original runs. LightGBM cells are from one run family.\n")
    L.append("## Table 7. Checkpoint reproducibility (retrained vs original, same seed and code)\n")
    L.append("| Model | Seed | Urgency macro-F1 diff | Specialist macro-F1 diff | Epochs (orig / retrained) |\n|---|---|---|---|---|")
    for n, es in ext.items():
        for e in es:
            o = json.load(open(R / "runs" / f"{n}_s{e['seed']}.json"))
            L.append(f"| {LAB[n]} | {e['seed']} | {e['repro_urg_macro_f1_diff_vs_original']:+.5f} | {e['repro_spec_macro_f1_diff_vs_original']:+.5f} | {o['epochs_run']} / {e['epochs_run']} |")
    L.append("\n## Table 8. Human-escalation (low urgency-confidence cases sent to a clinician; threshold from validation, 80% coverage)\n")
    L.append("| Model | Accuracy on kept | Under-triage (High/Crit predicted Low/Med, not escalated) | Under-triage without escalation |\n|---|---|---|---|")
    for n, r in M.items():
        L.append(f"| {LAB[n]} | {pm(r['esc80_acc_kept'])} | {pm(r['esc80_under_triage'])} | {pm(r['under_triage'])} |")
    (R / "TABLES.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L)[:300])


if __name__ == "__main__":
    main()
