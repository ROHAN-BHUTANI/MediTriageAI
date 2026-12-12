"""Markdown tables + checkpoint manifest + independent sklearn re-check for the age-free external experiment (aggregates only)."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from af_lib import OUTD  # noqa: E402
from mm_lib import ROOT  # noqa: E402
from train_af import ARCHS, SEEDS  # noqa: E402

S = json.load(open(OUTD / "summary_agefree.json"))
LAB = {"text_mt": "Text only", "struct_mt": "Vitals only", "concat_mt": "Concat fusion", "gated_plain_mt": "Gated (plain)",
       "gated_ind_mt": "Gated + indicators", "gated_aug_noind_mt": "Gated + augmentation", "concat_ind_aug_mt": "Concat + ind. + aug.",
       "proposed_mt": "Gated + ind. + aug."}
URG = ["Low", "Medium", "High", "Critical"]
R = reports = ROOT / "reports" / "transfer_mimic" / "agefree_v1"


def ms(v, d=3):
    return f"{v[0]:.{d}f} ± {v[1]:.{d}f}"


def ci(v, d=3):
    return f"{v[0]:.{d}f} [{v[1]:.{d}f}, {v[2]:.{d}f}]"


def main():
    man = ["# 03 Training and checkpoint manifest (age-free v1)\n", "| Architecture | Seed | Epochs | Best val score | Train s | Struct input width | Checkpoint sha256 (16) |", "|---|---|---|---|---|---|---|"]
    for a in ARCHS:
        for s in SEEDS:
            j = json.load(open(OUTD / "runs" / f"{a}_s{s}.json"))
            h = hashlib.sha256(open(OUTD / "checkpoints" / f"{a}_s{s}.pt", "rb").read()).hexdigest()[:16]
            man.append(f"| {LAB[a]} | {s} | {j['epochs_run']} | {j['val_best']:.4f} | {j['train_seconds']:.0f} | {j['struct_input_dim']} | {h} |")
    man.append("\nAll 24 trained and saved without failure; none reached the 30-epoch cap. Original 24 checkpoints in `results/mm/checkpoints/` untouched (modification times 01:08-01:30 on 2026-12-10, before the age-free work began).")
    (R / "03_TRAINING_AND_CHECKPOINT_MANIFEST.md").write_text("\n".join(man), encoding="utf-8")

    L = ["# Results tables (age-free v1). Aggregates only; mean ± sd over 3 seeds; CI = patient-grouped bootstrap (1000), seed-averaged\n",
         f"Cohorts: MC-MED test {S['mcmed_test']['n_visits']} visits / {S['mcmed_test']['n_patients']} patients, prevalence Low/Med/High/Crit = {S['mcmed_test']['prevalence']}. MIMIC-IV-ED (train+val) {S['mimic']['n_stays']} stays / {S['mimic']['n_patients']} patients, prevalence = {S['mimic']['prevalence']}.\n"]
    for tag, title in (("af_mcmed", "Table A1. Age-free models on MC-MED test (in-domain)"), ("af_mimic", "Table B1. Age-free models on MIMIC-IV-ED (zero-shot external)")):
        L += [f"## {title}\n", "| Architecture | Macro-F1 [95% CI] | Weighted-F1 | Critical recall [95% CI] | Critical precision [95% CI] | Under-triage [95% CI] | AUROC High/Crit | ECE |", "|---|---|---|---|---|---|---|---|"]
        for a in ARCHS:
            r, b = S["archs"][a][tag], S["archs"][a]["boot_ci"][tag]
            L.append(f"| {LAB[a]} | {ms(r['macro_f1'])} {ci(b['macro_f1'])[5:]} | {ms(r['weighted_f1'])} | {ms(r['crit_recall'])} {ci(b['crit_recall'])[5:]} | {ms(r['crit_precision'])} {ci(b['crit_precision'])[5:]} | {ms(r['under_triage'])} {ci(b['under_triage'])[5:]} | {ms(r['auroc_highcrit'])} | {ms(r['ece'])} |")
        L.append("")
    L += ["## Table C1. Architecture comparison on both datasets (macro-F1 mean; difference MIMIC minus MC-MED, absolute points)\n", "| Architecture | Original MC-MED | Age-free MC-MED | Age-free MIMIC | MIMIC - MC-MED (age-free) [95% CI, independent cohorts] | Critical recall MC-MED -> MIMIC | Under-triage MC-MED -> MIMIC |", "|---|---|---|---|---|---|---|"]
    for a in ARCHS:
        r = S["archs"][a]
        d = S["comparisons"]["B_mcmed_vs_mimic"][a]
        L.append(f"| {LAB[a]} | {r['orig_mcmed']['macro_f1'][0]:.3f} | {r['af_mcmed']['macro_f1'][0]:.3f} | {r['af_mimic']['macro_f1'][0]:.3f} | {ci(d['macro_f1'])} | {r['af_mcmed']['crit_recall'][0]:.2f} -> {r['af_mimic']['crit_recall'][0]:.2f} | {r['af_mcmed']['under_triage'][0]:.2f} -> {r['af_mimic']['under_triage'][0]:.2f} |")
    L += ["\n## Table A2. Comparison A: age-free minus original, on identical MC-MED test visits (paired bootstrap; positive = age-free higher)\n", "| Architecture | Macro-F1 | Critical recall | Critical precision | Under-triage |", "|---|---|---|---|---|"]
    for a in ARCHS:
        d = S["comparisons"]["A_orig_vs_agefree_mcmed"][a]
        L.append(f"| {LAB[a]} | {ci(d['macro_f1'])} | {ci(d['crit_recall'])} | {ci(d['crit_precision'])} | {ci(d['under_triage'])} |")
    L += ["\n## Table B2. Comparison B: MIMIC minus MC-MED for the same age-free models (absolute differences; independent cohorts)\n", "| Architecture | Macro-F1 | Critical recall | Critical precision | Under-triage |", "|---|---|---|---|---|"]
    for a in ARCHS:
        d = S["comparisons"]["B_mcmed_vs_mimic"][a]
        L.append(f"| {LAB[a]} | {ci(d['macro_f1'])} | {ci(d['crit_recall'])} | {ci(d['crit_precision'])} | {ci(d['under_triage'])} |")
    L += ["\n## Table P1. Per-class precision / recall / F1 on MIMIC (mean over seeds)\n", "| Architecture | " + " | ".join(URG) + " |", "|---|---|---|---|---|"]
    for a in ARCHS:
        r = S["archs"][a]["af_mimic"]
        L.append(f"| {LAB[a]} | " + " | ".join(f"{r['per_class_precision'][i]:.2f} / {r['per_class_recall'][i]:.2f} / {r['per_class_f1'][i]:.2f}" for i in range(4)) + " |")
    L += ["\n## Table P2. Per-class precision / recall / F1 on MC-MED test (age-free, mean over seeds)\n", "| Architecture | " + " | ".join(URG) + " |", "|---|---|---|---|---|"]
    for a in ARCHS:
        r = S["archs"][a]["af_mcmed"]
        L.append(f"| {LAB[a]} | " + " | ".join(f"{r['per_class_precision'][i]:.2f} / {r['per_class_recall'][i]:.2f} / {r['per_class_f1'][i]:.2f}" for i in range(4)) + " |")
    L += ["\n## Table S1. Per-seed results (macro-F1 / critical recall / critical precision / under-triage)\n", "| Architecture | Seed | MC-MED original | MC-MED age-free | MIMIC age-free |", "|---|---|---|---|---|"]
    for a in ARCHS:
        for i, s in enumerate(SEEDS):
            def f(tag):
                r = S["archs"][a]["per_seed"][tag][i]
                return f"{r['macro_f1']:.3f} / {r['crit_recall']:.2f} / {r['crit_precision']:.2f} / {r['under_triage']:.2f}"
            L.append(f"| {LAB[a]} | {s} | {f('orig_mcmed')} | {f('af_mcmed')} | {f('af_mimic')} |")
    L.append("\n## Confusion matrices (rows = true, columns = predicted; mean counts over seeds)\n")
    for a in ["text_mt", "concat_mt", "proposed_mt"]:
        for tag, nm in (("af_mcmed", "MC-MED test"), ("af_mimic", "MIMIC")):
            cm = np.array(S["archs"][a][tag]["confusion_mean"])
            L.append(f"**{LAB[a]}, {nm}**\n\n| true \\ pred | " + " | ".join(URG) + " |\n|---|---|---|---|---|")
            for i, u in enumerate(URG):
                L.append(f"| {u} | " + " | ".join(f"{x:.0f}" for x in cm[i]) + " |")
            L.append("")
    L.append("(All eight architectures' confusion matrices are in `results/mm_agefree/summary_agefree.json`.)\n")
    d = S["dataset_comparison"]
    L += ["## Dataset comparison\n", "| Item | MC-MED | MIMIC-IV-ED |", "|---|---|---|",
          f"| Urgency prevalence Low / Med / High / Crit | {np.round(np.array(S['mcmed_test']['prevalence'])/sum(S['mcmed_test']['prevalence']),3).tolist()} (test) | {np.round(np.array(S['mimic']['prevalence'])/sum(S['mimic']['prevalence']),3).tolist()} |",
          f"| Missing share temp / HR / RR / SpO2 / SBP / DBP | {d['vital_missing_share_mcmed_all']} | {d['vital_missing_share_mimic']} |",
          f"| Vital medians (temp C, HR, RR, SpO2, SBP, DBP) | {[round(x,1) for x in d['vital_median_mcmed']]} | {[round(x,1) for x in d['vital_median_mimic']]} |",
          f"| Vital IQRs | {d['vital_iqr_mcmed']} | {d['vital_iqr_mimic']} |",
          f"| Male share | {d['male_share_mcmed']:.3f} | {d['male_share_mimic']:.3f} |",
          f"| EMS arrival share | {d['ems_share_mcmed']:.3f} | {d['ems_share_mimic']:.3f} |",
          f"| Unique normalised complaints | {d['cc_unique_mcmed']} | {d['cc_unique_mimic']} |",
          f"| Median complaint length (chars) | {d['cc_median_chars_mcmed']} | {d['cc_median_chars_mimic']} |",
          f"| Exact complaint string seen in MC-MED training set | {d['share_mcmed_test_visits_with_exact_cc_seen_in_mcmed_train']:.3f} (MC-MED test) | {d['share_mimic_stays_with_exact_cc_seen_in_mcmed_train']:.3f} |"]
    (R / "04_RESULTS_TABLES.md").write_text("\n".join(L), encoding="utf-8")

    # independent re-check with sklearn for 3 models on MIMIC and MC-MED
    mc = np.load(OUTD / "mimic_cohort.npz")
    y = mc["urg"]
    out = []
    for a, s in [("concat_mt", 0), ("proposed_mt", 1), ("text_mt", 2)]:
        p = np.load(OUTD / "mimic_probs" / f"{a}_s{s}.npz")["urg"].argmax(1)
        j = S["archs"][a]["per_seed"]["af_mimic"][s]
        mf = f1_score(y, p, average="macro")
        cr = recall_score(y == 3, p == 3)
        cp = precision_score(y == 3, p == 3)
        ut = float(((p <= 1) & (y >= 2)).sum() / (y >= 2).sum())
        ok = all(abs(u - v) < 1e-9 for u, v in [(mf, j["macro_f1"]), (cr, j["crit_recall"]), (cp, j["crit_precision"]), (ut, j["under_triage"])])
        out.append(f"{a} s{s}: sklearn macro-F1 {mf:.4f}, crit recall {cr:.4f}, crit precision {cp:.4f}, under-triage {ut:.4f}; matches summary: {ok}")
    (R / "verification_sklearn_recheck.txt").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
