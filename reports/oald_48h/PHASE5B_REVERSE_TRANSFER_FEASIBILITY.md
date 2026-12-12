# Phase 5B — Reverse-Direction Transfer Feasibility (MIMIC-IV-ED -> MC-MED). Read-only audit.
Nothing trained, downloaded, deleted, overwritten, committed or pushed. Aggregates only. Yale and NHAMCS are not used.

## PASS / FAIL checklist
| # | Item | Result | Evidence |
|---|---|---|---|
| 1 | MIMIC source train/val partitions with patient IDs | **PASS (with exposure caveat)** | train 292,652 stays / 140,908 patients; val 62,711 / 30,176; test 62,721 / 30,161; pairwise patient overlap 0 (verified this phase). `subject_id` retained. The **test partition is exposed** (>=14 models scored it, see `MIMIC_TEST_EXPOSURE_AUDIT.md`) and would stay unused. Train/val labels were used by earlier MIMIC-trained models (TriageSafe A/C; early stopping on val) — fine for a source role. |
| 2 | MC-MED patient-level train/val/test | **PASS** | 73,965 / 15,902 / 15,967 visits; 42,585 / 9,126 / 9,126 patients; overlap 0 (verified); `MRN` retained; split seed 20261201. |
| 3 | Calibration and evaluation patients fully disjoint | **PASS (feasible)** | Fresh seeded patient-level split of MC-MED into target-dev / target-confirm (as done for MIMIC); one stay per patient per calibration draw; disjointness assertable by code. |
| 4 | No prior influence of MC-MED patients/labels on model/threshold selection | **FAIL (unavoidable)** | See exposure list below. All 60,837 MC-MED patients have been scored or used. This is disclosed exposure, not a clean external cohort. |
| 5 | Input compatibility | **PASS with adaptations** | Same frozen MiniLM text encoder (already used for both cohorts); same 6 vitals; same ESI->urgency map; missing indicators exist in both. Adaptations: vitals z-scored with **MIMIC-train** stats; temperature unit (MIMIC is deg F in parquet, converted to C in cohort prep — must be explicit); drop MIMIC-only **pain** and **age** (MC-MED target is age-free by design); arrival-mode map to the shared 5 columns. MC-MED has little natural missingness (few vitals missing) vs more in MIMIC, so missing-indicator behaviour is trained on MIMIC patterns. |
| 6 | MIMIC data availability and permissions | **PASS** | Splits and `edstays` (admission outcome) are local; credentialed data stays local; training would be CPU-only, local, no Kaggle/upload. No new download needed. Compute ~3-4x the previous run (292k vs 74k rows): rough estimate several hours CPU for 4 variants x 10 seeds (unverified estimate). |
| 7 | Same frozen protocol and calibration sizes reproducible | **PASS with a caveat** | Same variants (`ce_w`, `ce_uw`, `ord`, `ord_out`), methods and n = 100/300/1000/3000/10000 are implementable. **Caveat:** Critical (ESI-1) is 868 of 105,834 MC-MED visits (0.82%); a confirm half has ~430 Critical stays and n=100/300 calibration samples contain ~1-3 Critical, so Critical-class cutpoints/recall are poorly estimable at small n. |
| 8 | Zero-shot vs few-shot separable | **PASS** | n=0 (source rule, unlabeled-only methods) reported separately from n>0 draws, as in the MIMIC direction. |

## Unavoidable historical exposure of MC-MED
1. MC-MED train/val used to train and select the 48 MC-MED->MIMIC source models; **MC-MED test labels were scored and reported** (3-seed results, bootstraps, Stage-1 diagnostics as in-domain reference).
2. **The reverse direction has already been run**: `scripts/ts_mcmed_shift.py` -> `results/triagesafe/shift_final.json` scored MIMIC-trained TriageSafe models on **all 105,834 MC-MED visits (60,837 patients)**: zero-shot, naive vs conformal threshold recalibration with n_cal from ~50 (patient-grouped, 200 repeats), matched baselines, reweighting, fine-tuning (n=1000/5000).
3. ALC-FS threshold-rule development (v6.x) used MC-MED visit pools.
4. The MLP recipe (augmentation, epochs, hidden size) was developed on MC-MED validation; reusing it for MIMIC-source training carries mild recipe-to-target optimism (not label leakage).
5. OALD hypotheses and the "prevalence cutpoints win" finding were formed from the MC-MED->MIMIC direction; reverse results are therefore a **replication test with a preregistered comparator**, not a discovery.
Not found: any use of MC-MED labels to pick the OALD method, thresholds, or hyperparameters. The OALD/MIMIC work used MC-MED only as source.

## Proposed split protocol (for Phase 5C if approved)
- **Source:** MIMIC train (train) and val (early stopping/selection) only. MIMIC test never loaded. Encoder/optimizer settings = the frozen OALD recipe (no tuning). Normalisation, text embedding and class weights from MIMIC train only.
- **Target:** all MC-MED patients (60,837) split by patient with a new seed (hash of MRN) into **target-dev 50%** (few-shot calibration draws; unlabeled pool not used by any method, to keep equal information) and **target-confirm 50%** (evaluation only, patient-disjoint). Calibration draws: one stay per patient, n in {100, 300, 1000, 3000, 10000}, 10 draws per n, 10 seeds. Ledger of every read of confirm labels.
- **Methods, fixed before any MC-MED evaluation:** source fixed thresholds; temperature+bias; sample-only prevalence-matched cutpoints (primary comparator, `ce_uw` scores); macro-F1-optimised cutpoints; OALD O1 (`ord_out`). All receive only the n calibration stays. No selection on MC-MED confirm.
- **Metrics:** macro-F1 (primary), Critical recall, severe under-triage, false escalation, QWK; add High+Critical recall as the safety endpoint because Critical counts are small. Uncertainty: bootstrap over confirm **patients** (not blocks) plus seed spread.
- **Primary hypothesis (preregistered):** prevalence-matched cutpoints beat OALD O1 at n=1000 (paired diff CI excludes 0). Secondary: direction/size of gains vs fixed thresholds; zero-shot degradation.

## Risks
- Prior MC-MED exposure (item 4): results cannot be called pristine external confirmation.
- Prevalence asymmetry: MIMIC Critical 5.7% -> MC-MED 0.82%; small-n Critical estimation noise; Critical recall CIs wide.
- Era/system differences and label-practice drift in both directions (ESI-2 share differs).
- Frozen embeddings and age-free inputs limit absolute accuracy; admission definitions differ (Observation counts as admit in MC-MED) — only relevant if the outcome head is retrained.
- Compute/time: several CPU hours; must not tune on MC-MED if a first run underperforms (no iteration on the confirm set).
- Risk of over-claiming: two exposed cohorts, two directions, still two systems, development-stage evidence.

## Recommendation
Reverse-direction training is **technically feasible and moderately scientifically justified, as a preregistered replication of the recalibration finding**, not as confirmatory external validation. It tests whether "prevalence-matched cutpoints beat likelihood-fitted site thresholds" is direction-specific, at no new data cost. Proceed only if you accept: (a) the exposure caveat above in every table, (b) small-n Critical limits, (c) no method changes after seeing MC-MED results. If you want a clean confirmatory claim, this experiment cannot give it; that needs a new credentialed ED dataset with patient IDs. **Awaiting your explicit approval before Phase 5C.**
