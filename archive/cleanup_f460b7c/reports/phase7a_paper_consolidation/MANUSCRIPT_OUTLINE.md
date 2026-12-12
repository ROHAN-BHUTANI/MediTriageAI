# Phase 7A: Manuscript outline (planning only; no manuscript text drafted)

Framing (from `SCIENTIFIC_CONTRIBUTION_ASSESSMENT.md`): an exploratory two-site empirical and diagnostic study. Not a new-algorithm paper. All paths are relative to the repo root. Number references point to `reports/phase7a_paper_consolidation/MASTER_EVIDENCE_TABLE.md` (MET).

## Titles, ranked by scientific defensibility (most defensible first)
1. **Cross-Hospital Transfer of Text-and-Vitals Emergency Triage Models: An Exploratory Two-Site Study of Fusion, Threshold Recalibration and High-Acuity Safety Trade-offs** (states the scope, says exploratory, claims no method)
2. **What Recalibration Does and Does Not Repair: Cross-Hospital Emergency Triage with MC-MED and MIMIC-IV-ED** (names the two datasets; the question form avoids a success claim)
3. **Macro-F1 Recovers, Sensitivity Does Not: Threshold Shift in Cross-Hospital Emergency Triage Models** (punchy but a stronger claim; only usable if the author accepts that "does not" refers to High+Critical recall in the reverse direction only, MET C2)
Avoid: any title with "novel", "safe", "robust", "generalisable", "multilingual", "clinically", or "ordinal adaptation" as a contribution. Avoid naming "OALD" in the title (a provisional name, not a validated method).

## 1. Title
- **Purpose:** state scope and status. **Evidence:** none. **Avoid:** novelty, safety, validation words.

## 2. Abstract (structured, about 250 words)
- **Purpose:** state four facts: (i) two exposed US hospital cohorts, age-free text+vitals models; (ii) zero-shot loss 0.09-0.19 macro-F1 and Critical recall 0.05-0.09 (forward, argmax); (iii) prevalence-matched cutpoints from about 100 labelled stays recover macro-F1 in both directions (0.34 to 0.48 forward; 0.413 to 0.484 reverse) and beat likelihood-fit and ordinal-threshold alternatives, but High+Critical recall falls in the reverse direction (0.611 to 0.539); (iv) the outcome-supervised ordinal variant does not beat the simple rule.
- **Evidence/paths:** `reports/transfer_mimic/agefree_v1/04_RESULTS_TABLES.md`; `reports/oald_48h/POST_AUDIT_AND_CONCLUSION.md`; `reports/oald_48h/phase5c_reverse_transfer/PHASE5C_REPORT.md`.
- **Figures/tables:** none. **Avoid:** "state-of-the-art", "generalises", "safe", "validated", any unqualified "p/CI" language for exposed cohorts; do not say "external validation" without "exploratory, previously exposed cohorts".

## 3. Introduction
- **Purpose:** problem (triage models are trained at one hospital, deployed at another; macro-F1 reported, safety under-reported); gap (what transfers, what recalibration fixes, what it costs in high-acuity sensitivity); contributions list restricted to the six rated items.
- **Evidence:** `reports/final_research_audit/07_RESEARCH_POSITIONING_AND_NEXT_STEPS.md` sections 1, 8; MET A5, C3.
- **Figures/tables:** none (optionally one schematic of the study design, Figure 1).
- **Avoid:** "first", "novel", clinical impact claims, any suggestion the system supports India/Hindi triage (original brief; unsupported), claims of deployment readiness.

## 4. Related Work
- **Purpose:** position against ED triage ML, MC-MED/MIMIC-IV-ED studies (CRS-Triage, FairED, adjacent transfer work), outcome-supervised triage, ordinal/recalibration methods, conformal/risk-control.
- **Evidence:** `reports/phase7a_paper_consolidation/PRIOR_ART_VERIFICATION_REGISTER.md`; `docs/GAP_ANALYSIS.md`.
- **Figures/tables:** Table: closest works vs this study (only verified entries; UNVERIFIED items stay out).
- **Avoid:** "no prior work", "systematic review", citations marked UNVERIFIED (TIER-MoE, the Scite lead, withdrawn medRxiv), attributing modality-dropout content to the wrong paper (`07` s7 error), novelty of recalibration/CRC.
- **Gate:** CRS-Triage full text must be read first.

## 5. Datasets and Cohort Construction
- **Purpose:** exact cohort construction, label map, inputs, missingness, splits, exposure.
- **Evidence:** MET A1-A6; `data/mm_mcmed/meta.json`; `results/mm_agefree/mimic_exclusion_report.json`; `reports/final_research_audit/03_FEATURE_LEAKAGE_AND_DATA_VALIDITY.md`; `reports/oald_48h/OUTCOME_HARMONIZATION_REPORT.md`.
- **Figures/tables:** Table 1 (cohort characteristics, two sites); Table 2 (partition roles and exposure history, MET A6 form); supplementary preprocessing-parity table.
- **Avoid:** "pristine", "held-out external test", "sealed" for any partition; resolve the 118,385 vs 106,293 MC-MED count before publishing (MET G8); do not state cohort-construction reasons that are not in the evidence.

## 6. Methods
- **Purpose:** the models and the recalibration rules, with every decision rule defined unambiguously.
- **Content:** frozen MiniLM embedding; MLP encoders (text, vitals, concat, gated, gated+indicators+augmentation; `ce_uw`, `ce_w`, `ord`, `ord_out` for the transfer study); decision rules (fixed source, temperature+bias, prevalence-matched cutpoints with +1 smoothing, macro-F1 cutpoints, OALD as an evaluated comparator, BBSE); metric definitions (macro-F1, severe under-triage = 1 - High+Critical recall, false escalation, escalation PPV, Critical recall, c-index, QWK, ECE).
- **Evidence/paths:** `reports/oald_48h/RESEARCH_PROTOCOL_OALD.md`; `reports/transfer_mimic/agefree_v1/01_FROZEN_PROTOCOL.md`, `02_AGE_FEATURE_SPEC`; `reports/phase6a_safety_calibration/SAFETY_METRIC_AUDIT.md`; code `experiments/oald_v1/`, `experiments/oald_v1_reverse/`, `scripts/mm_agefree/` (git-ignored or untracked; see Limitations).
- **Figures/tables:** Figure 2 (pipeline diagram); Table 3 (decision-rule glossary).
- **Avoid:** presenting OALD as the proposed method; "age-free" models described as the original checkpoints; undisclosed use of target class counts (state that prevalence matching uses the calibration sample's labels).

## 7. Experimental Protocol
- **Purpose:** show what was frozen when, which analyses were preregistered, and every deviation.
- **Content:** patient-grouped splits; dev/confirm halves with seeds; one stay per patient per calibration draw; n = 0/100/300/1000/3000/10000; 10 draws; 3 seeds (age-free fusion) / 10 seeds (forward OALD) / 6 seeds (reverse); patient-level bootstrap; paired differences; preregistered primary hypothesis (reverse); original-run deviations (unlabeled-pool asymmetry, comparator chosen on confirm; fixed in Phase 3); seed reduction 10 to 6 via a pre-declared fallback; access ledgers.
- **Evidence/paths:** `reports/oald_48h/phase5c_reverse_transfer/PROTOCOL_FROZEN.md` (addenda A, B); `reports/oald_48h/POST_AUDIT_AND_CONCLUSION.md` (Phase 2 audit); `reports/final_research_audit/01,02`.
- **Figures/tables:** Table 4 (protocol timeline and freeze hashes); supplementary seed/draw design.
- **Avoid:** "preregistered" for anything except the reverse primary hypothesis; "10 seeds" for reverse (MET G10); omitting the original-run flaws.

## 8. Results
- **Purpose:** report in-domain and external results, then adaptation, with CIs and seed spread.
- **Subsections:** 8.1 in-domain fusion comparison (MET B1, B2); 8.2 zero-shot external (MET B2, B3); 8.3 missing-modality robustness (supplement; MET B4); 8.4 ablations (gate vs concat, augmentation, LightGBM, multi-task).
- **Evidence/paths:** `results/mm/TABLES.md`; `reports/transfer_mimic/agefree_v1/04_RESULTS_TABLES.md`; `reports/recovery/04_FINAL_RESULTS_AND_ASSESSMENT.md`.
- **Figures/tables:** Table 5 (in-domain and external macro-F1, Critical recall, severe under-triage, 3 seeds, with CIs and seed sd); Figure 3 (in-domain vs external per model, paired points per seed).
- **Avoid:** "the gate improves"; treating narrow MIMIC CIs (about ±0.002) as the uncertainty (seed sd 0.004-0.015 is); mixing with-age and age-free numbers in one row without labels; reporting derived High/false-escalation values without the DERIVED-7A flag.

## 9. Cross-Hospital Generalization
- **Purpose:** the core of the paper: decomposition, recalibration in both directions, negative OALD result.
- **Subsections:** 9.1 ranking vs threshold decomposition (forward Stage 1); 9.2 recalibration vs sample size, both directions (MET C1, C2); 9.3 OALD and outcome supervision as a negative result (MET D); 9.4 replication in the reverse direction.
- **Evidence/paths:** `reports/oald_48h/RANKING_THRESHOLD_DIAGNOSTICS.md`, `EXPERIMENT_RESULTS.md`, `POST_AUDIT_AND_CONCLUSION.md`; `reports/oald_48h/phase5c_reverse_transfer/RESULTS_TABLES.md`, `PHASE5C_REPORT.md`.
- **Figures/tables:** Figure 4 (macro-F1 vs n, both directions, methods overlaid); Figure 5 (gap decomposition bar); Table 6 (n=1000 full method comparison with macro-F1, High+Critical recall, severe under-triage, false escalation, both directions); Table 7 (paired differences with CIs).
- **Avoid:** calling the reverse direction "confirmatory" or "external validation"; "OALD improves/adapts"; presenting the -0.110 forward gap (use -0.083, MET G11); claiming the decomposition numbers are exact (they are label-using upper bounds on one model family); claiming the mechanism "decision-rule effect" as proven.

## 10. Safety and Error Analysis
- **Purpose:** show that macro-F1 gain is not safety gain, and what safety constraints cost.
- **Content:** per-class precision/recall; confusion matrices; Critical recall by site; High+Critical recall vs macro-F1 vs false escalation Pareto (Phase 6A); Critical-case scarcity by calibration size; patient-vs-visit sampling mismatch; label-noise caveat; what the definition of severe under-triage does and does not mean.
- **Evidence/paths:** `reports/phase6a_safety_calibration/CALIBRATION_FEASIBILITY.md`, `SAFETY_METRIC_AUDIT.md`, `PHASE6A_FINAL_DECISION.md`; `reports/transfer_mimic/agefree_v1/04_RESULTS_TABLES.md` (confusion matrices).
- **Figures/tables:** Figure 6 (Pareto, both directions, with bootstrap bands); Figure 7 (Critical cases per sample and draw-to-draw SD of recall vs n); Table 8 (per-class P/R at n=1000 for the preferred rule).
- **Avoid:** proposing a "safe" threshold or recall floor (no justified R_min); implying the Pareto curve is a calibrated procedure; claiming a guarantee; "under-triage" without the definition; presenting safety-constrained calibration as a contribution; making Critical-specific claims at n<=300.
- **Prerequisite:** Phase 6A script must be saved into `experiments/` before any figure is generated from it.

## 11. Discussion
- **Purpose:** interpret cautiously: threshold shift dominates, ranking loss remains, simple rules are hard to beat, negative results are informative, implications for reporting (always pair macro-F1 with High+Critical recall and false escalation).
- **Evidence:** MET C, D, E. **Figures/tables:** none new.
- **Avoid:** mechanism claims for the external drop (cause unidentified; prevalence explains about 0.02); policy or deployment recommendations; generalising from two hospitals.

## 12. Limitations (mandatory statements, see `CLAIMS_AND_LIMITATIONS_REGISTER.md` section 3 for exact wording)
Two-site evidence; population/workflow/data differences; target datasets influenced research decisions; no pristine confirmation; calibration results exploratory; scarce Critical cases; imperfect ESI labels; admission shaped by capacity and policy; no prospective validation; not approved or ready for clinical deployment. Also: frozen embeddings, English only, age-free, 3/6/10 seeds, CIs conditional on trained encoders, class-count dependence of the winning rule, project-specific under-triage definition, untracked/ignored artifacts.

## 13. Conclusion
- **Purpose:** two to four sentences restating the supported findings and the open question (what a clinically justified operating point and a truly independent cohort would show).
- **Avoid:** recommendations to deploy, "robust", "state of the art", claims about Hindi/Hinglish.

## Appendix and supplement plan
S1 full architecture comparison (8 models, original and age-free); S2 missing-modality robustness; S3 specialist (admitted-only) results with selection-bias caveat; S4 preprocessing parity; S5 MIMIC test exposure audit summary; S6 protocol deviations and corrections log; S7 seed/draw tables.

## Relationship to the existing `paper/triagesafe.tex`
That tracked manuscript (ALC-FS under-triage control; ESI 1-2 critical definition; 5-class ESI; exposed MIMIC test numbers) is a different paper. Keep the evidence separate, cite it as the authors' related work where relevant, and avoid reusing exposed-test numbers here.
