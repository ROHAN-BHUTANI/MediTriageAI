# Age-free MC-MED -> MIMIC-IV-ED external transfer: FROZEN PROTOCOL (v1)
Frozen 2026-12-10, before any age-free model was trained and before any MIMIC embedding or inference was run. Follows the audit in `reports/transfer_mimic/00_PROTOCOL_AND_FEASIBILITY_AUDIT.md`. Nothing is committed.

## Scope and safeguards
- The original 24 MC-MED checkpoints (`results/mm/checkpoints/`), results (`results/mm/`), reports, API and app are untouched. New artifacts: `results/mm_agefree/` (checkpoints, per-seed JSON, probabilities; local, git-ignored) and `reports/transfer_mimic/agefree_v1/`.
- MIMIC data never enter training, validation, model selection, calibration, thresholds or preprocessing statistics. Training code reads only `data/mm_mcmed/`. The sealed MIMIC test partition is never opened (`prep_mimic.py` loads only `train.parquet` and `val.parquet`; the `age`, `pain`, `race`, `intime` columns are not loaded).

## Models (frozen)
Eight configurations (same names and settings as `scripts/mm/run_mm.py::CONFIGS`): text_mt, struct_mt, concat_mt, gated_plain_mt, gated_ind_mt, gated_aug_noind_mt, concat_ind_aug_mt, proposed_mt. Seeds 0, 1, 2. 24 checkpoints. Training loop, loss (sqrt-inverse-frequency class weights; specialist loss masked to admitted patients), AdamW lr 2e-3, weight decay 1e-4, batch 512, up to 30 epochs, patience 5, dropout 0.2, hidden 256, validation selection by mean macro-F1 of the active heads, mask augmentation settings: all unchanged, executed by the original `mm_lib.train_net`. Only change: age removed.

## Age-free feature specification
Structured vector (11 values; plus 6 missing indicators for indicator models, giving 17), in this order: [temperature_z, HR_z, RR_z, SpO2_z, SBP_z, DBP_z, male, arrival_EMS, arrival_Walk-in, arrival_PrivateCar, arrival_Other]. Previously 12 values with age_z at position 7. Age is removed entirely, with no constant, mean or estimate substituted. Text input: 384-d frozen embedding (+1 text-missing flag for indicator models). Mask vector 7 = 6 vital flags + text flag. Every architecture gets this same configuration. Vitals median/sd come from the MC-MED training rows only (unchanged).

## Text encoder
`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, HF snapshot e8f8c211226b894fcb81acc59f3b34ba3efd5f42, mean pooling over the last hidden state with attention mask, L2 normalisation, tokenizer truncation 32 tokens, via `scripts/mm/build_mcmed.py::embed` (transformers 4.44.2, torch 2.4.1+cpu, numpy 2.4.4). Complaints normalised as lowercase and stripped, for both datasets.

## MC-MED data and splits (unchanged)
`data/mm_mcmed/data.npz` (sha256 begins 554d7449f04f1f80), patient-grouped split seed 20261201: train 73,965, validation 15,902, test 15,967 visits. Urgency: ESI 1 Critical, 2 High, 3 Medium, 4-5 Low.

## MIMIC-IV-ED cohort and mapping
- Cohort: train + val partitions of `data/mimic_iv_ed/splits` (these were never used to train or tune any MC-MED model; MC-MED code does not read them). Test partition untouched.
- Eligibility: valid `mimic_esi` in 1-5. Empty complaints are kept (embedded as empty text) and counted. All exclusions and counts are written to `results/mm_agefree/mimic_exclusion_report.json`.
- Urgency mapping: 1 Critical, 2 High, 3 Medium, 4-5 Low (same as MC-MED).
- Temperature: Celsius = (F - 32) x 5/9, no fitting. Other vitals unchanged. Missing = NaN, handled exactly as in MC-MED (training median in z-space = 0, plus indicator where the model uses one). MIMIC pre-marks implausible vitals as NaN using the project's cleaning bounds; MC-MED values are uncleaned; this difference is documented, not corrected.
- Sex: male = (gender == 'M'). Arrival: AMBULANCE and HELICOPTER -> EMS; WALK IN, UNKNOWN, OTHER -> Other; Walk-in and Private Car columns = 0 (as in MC-MED training, where only EMS and Other occurred).
- Repeated stays per patient are kept and documented; resampling for confidence intervals is by `subject_id`.

## Evaluation (no recalibration, no threshold change: argmax of the softmax)
Primary: urgency macro-F1, critical (ESI 1) recall and precision, under-triage rate (true High/Critical predicted Low/Medium), per architecture as mean ± sd over 3 seeds. Secondary: weighted-F1, per-class precision/recall/F1, confusion matrices, AUROC and AUPRC for High-or-Critical vs rest, expected calibration error (reported, not corrected), class prevalence, missing-feature statistics. Confidence intervals: 1000 patient-grouped bootstrap resamples (MC-MED test by MRN, MIMIC by subject_id), seed-averaged per architecture, seed 20261211; these quantify test-sample uncertainty only; across-seed sd is reported separately.
Comparisons: (A) original vs age-free models on the MC-MED test set (paired on identical visits); (B) age-free models on MC-MED test vs on MIMIC (different cohorts: absolute differences, with independent-sample bootstrap difference intervals); (C) the eight architectures on both datasets. Prevalence differences are reported next to every comparison; accuracy is never used alone.

## Pre-declared interpretation rules
No threshold of "successful transfer" is set; results are reported as absolute differences. A drop is not attributed to a single cause. No claim of universal generalization, clinical safety or deployment readiness. Failures are reported, not dropped.

## Status options
COMPLETED, VALID EXTERNAL EVALUATION / COMPLETED, VALID WITH LIMITATIONS / STOPPED, DATA OR IMPLEMENTATION INCOMPATIBILITY / INCOMPLETE, EXECUTION FAILURE.

## Code hashes at freeze (first 16 hex of sha256)
mm_lib.py 33f013abd129d319; run_mm.py 5651469add934f88; build_mcmed.py 83de95c50e4d1e27; af_lib.py 8332e7cdabc5bb84; train_af.py c6afacaa890503fc; prep_mimic.py 8658b49b49dbf5e9; eval_mimic.py 5b93babe1dadcde9.
