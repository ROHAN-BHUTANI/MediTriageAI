# 05 Final interpretation and limitations: age-free MC-MED -> MIMIC-IV-ED

**Final status: COMPLETED, VALID WITH LIMITATIONS.** Executed exactly as frozen in `01_FROZEN_PROTOCOL.md` (no protocol change after seeing results). Nothing committed or pushed. The original 24 checkpoints, results, reports, API and app were not touched.

## What was executed
1. Froze protocol and code hashes, then trained 24 age-free checkpoints (8 architectures x seeds 0-2) on MC-MED only with the original training loop; all trained, none failed, none hit the epoch cap (manifest in `03_...`).
2. Evaluated them on the MC-MED test split (in-domain) and, unchanged, on 355,363 MIMIC-IV-ED stays from the train and validation partitions (171,084 patients; 58,662 patients with more than one stay). The sealed MIMIC test partition was never opened. No stay was excluded (0 invalid ESI, 0 empty complaints, 0 duplicate stay ids); note that the project's own earlier dataset builder had already removed stays without ESI or complaint before these splits existed. No recalibration, thresholds or tuning used MIMIC labels; decisions are the argmax of the models' softmax.
3. Patient-grouped bootstrap (1000 resamples, by MRN for MC-MED and subject_id for MIMIC), 3-seed means and sd, paired and independent-cohort comparisons, dataset comparison, and an sklearn re-computation of 3 checkpoints' MIMIC metrics (exact match, `verification_sklearn_recheck.txt`).

## Main results (mean over 3 seeds)
| Architecture | MC-MED original | MC-MED age-free | MIMIC age-free | MIMIC minus MC-MED (age-free) |
|---|---|---|---|---|
| Text only | 0.485 | 0.485 | 0.348 | -0.138 [-0.159, -0.115] |
| Vitals only | 0.433 | 0.387 | 0.294 | -0.093 [-0.111, -0.076] |
| Concat fusion | 0.559 | 0.559 | 0.370 | -0.188 [-0.207, -0.169] |
| Gated + ind. + aug. | 0.562 | 0.563 | 0.400 | -0.163 [-0.181, -0.144] |
(Urgency macro-F1; all eight architectures in `04_RESULTS_TABLES.md`.) Critical (ESI-1) recall falls from 0.31-0.44 in-domain (text only 0.14) to 0.05-0.09 on MIMIC; critical precision stays 0.43-0.66 on MIMIC. Under-triage (true High/Critical predicted Low/Medium) rises from 0.43-0.59 to 0.65-0.77. AUROC for High-or-Critical vs rest changes much less (0.73-0.82 to 0.67-0.77).

## Comparison A: does removing age matter in-domain?
Text only, concatenation and the gated models change by at most about 0.01 macro-F1 (intervals include zero for most). The vitals-only model loses 0.045 [-0.055, -0.036]: age carries information when it is the only demographic signal beside vitals. Critical-recall changes (concat -0.042 [-0.073, -0.011], candidate +0.037 [0.013, 0.063]) are small and mixed in sign, consistent with seed noise at 136 critical cases. Conclusion: removing age costs little for text-containing models, so the age-free models are a fair in-domain stand-in for the originals; they are not the original checkpoints.

## Comparison B: in-domain vs external
Every architecture loses 0.09 to 0.19 macro-F1 points on MIMIC, with intervals far from zero (test-sample uncertainty only). The loss is concentrated in the Critical and High classes: the model predicts Critical for only 5-9% of the MIMIC ESI-1 stays (concat: 1,283 of about 20,410). Because MIMIC has 7 times more ESI-1 stays than MC-MED (5.7% vs 0.8%) and a larger High share (33.3% vs 23.2%), macro-F1, recall and under-triage are not comparable across the two cohorts without adjusting for prevalence; accuracy was not used. The partial stability of AUROC suggests the models still rank sicker patients higher, while the argmax decision rule learned at MC-MED's prior does not transfer; this is consistent with, but does not prove, a prior/label-distribution shift, since the protocol forbids recalibration and it was not tested.

## Comparison C: architectures
- Fusion still beats single modalities externally (0.370 vs text 0.348 vs vitals 0.294), but the margin over text shrinks from +0.074 in-domain to about +0.02.
- Models trained with mask augmentation rank higher on MIMIC (gated + augmentation 0.400, gated + indicators + augmentation 0.400, concat + indicators + augmentation 0.388) than non-augmented fusion (0.370-0.381), although they are indistinguishable from the others in-domain (0.55-0.56). The across-seed sd is 0.004 to 0.015, so these 0.02-0.03 gaps exceed seed noise, but this is one external dataset and three seeds: exploratory, not a confirmed advantage of the gate or of augmentation.
- Calibration worsens externally (fusion ECE 0.085-0.098 vs 0.03-0.04 in-domain), uncorrected by design.

## Plausible explanations (none tested here)
Different hospital populations and workflows; different critical prevalence (5.7% vs 0.8%) and High share; labelling practice (MIMIC assigns ESI 1-2 to 39% of stays vs 24% at MC-MED); chief-complaint wording (only 20.5% of MIMIC stays have an exact complaint string seen in the MC-MED training set, versus 92.5% for MC-MED test; 50,772 vs 10,077 unique strings); more ambulance arrivals (36% vs 20%); MIMIC vitals pre-cleaned to plausible ranges and different missingness (HR/RR/SpO2 2.5-3.3% missing vs under 0.2%; temperature 4.1% vs 8.1%). Vital-sign distributions themselves are almost identical (medians and IQRs). The frozen text encoder is the same for both.

## Limitations
- Age-free retrained models, not the original checkpoints. MIMIC provides no age, so nothing here says how age would transfer.
- Arrival-mode feature carries only EMS vs not-EMS (the MC-MED training data never used the Walk-in/Private Car columns); the mapping of MIMIC categories is a judgement, documented.
- Different vital cleaning between datasets is documented, not corrected.
- ESI is an operational label assigned by nurses at two hospitals; the "Critical" grouping is not a validated outcome.
- One external dataset, two US academic centres, English only; 3 seeds; confidence intervals cover test-sample uncertainty, not training variability (seed sd shown separately). MIMIC repeated stays handled by patient-grouped resampling.
- MIMIC's train and validation partitions were used as one evaluation cohort; the sealed MIMIC test partition remains untouched for other work.
- No claim of universal generalization, clinical safety or deployment readiness. With critical recall under 0.10 and under-triage near 0.7 on an external hospital, these models must not be used to rule out critical patients.

## Reproducibility
Order: `python -I scripts/mm_agefree/train_af.py` ; `python -I scripts/mm_agefree/prep_mimic.py` ; `python -I scripts/mm_agefree/eval_mimic.py` ; `python -I scripts/mm_agefree/aggregate_af.py` ; `python -I scripts/mm_agefree/make_tables_af.py` (USE_TF=0 set inside prep). Seeds: training 0-2; bootstrap 20261211 (MC-MED) and 20261212 (MIMIC); MC-MED split seed 20261201. Environment: Python 3.12.10, torch 2.4.1 CPU, transformers 4.44.2, numpy 2.4.4. Local-only artifacts: `results/mm_agefree/` (checkpoints, per-visit probabilities, cohort arrays; derived from credentialed data, git-ignored).
