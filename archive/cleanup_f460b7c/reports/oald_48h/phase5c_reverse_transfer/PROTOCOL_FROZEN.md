# Phase 5C — Reverse-direction replication (MIMIC-IV-ED -> MC-MED): FROZEN PROTOCOL
Frozen at: **2026-12-10T14:38:33+05:30** (local time), before any model is trained and before any MC-MED prediction or label is inspected for this phase.
Status: **protocol-frozen EXPLORATORY replication. NOT pristine confirmatory external validation.** Code hashes: `code_frozen/SHA256SUMS.txt` (copies of the exact scripts; `oald_train.py` is imported unmodified for the encoder, augmentation and loss).

## Safeguards (user conditions)
1. **MIMIC test never loaded.** `rev_train.py` reads only `results/mm_agefree/mimic_cohort.npz` (built from the train+val parquets; see `scripts/mm_agefree/prep_mimic.py`), `results/oald_v1/outcomes.npz` (train+val-aligned) and MC-MED `data.npz`. No code path references `test.parquet`.
2. **Patient-disjoint MC-MED partitions:** all 60,837 MC-MED patients are split by MRN with a seeded RNG (20261211) into target-dev 50% (calibration draws only) and target-confirm 50% (evaluation only). `rev_eval.py` asserts zero MRN overlap and, per draw, one stay per patient and zero overlap with confirm.
3. **Previous MC-MED exposure (explicit):** every MC-MED patient/label has been used before: (a) MC-MED train/val trained and selected the 48 MC-MED->MIMIC source models, MC-MED test labels were scored and reported; (b) `scripts/ts_mcmed_shift.py` already ran MIMIC-trained models on all 105,834 MC-MED visits (zero-shot, conformal recalibration with n_cal from ~50 patient-grouped, matched baselines, reweighting, fine-tuning; `results/triagesafe/shift_final.json`); (c) ALC-FS rule development used MC-MED pools; (d) the MLP recipe was developed on MC-MED validation. No MC-MED label was used to choose any method, threshold or hyperparameter of THIS protocol.
4. **Preprocessing changes vs the forward (MC-MED -> MIMIC) direction:** roles swapped; vitals z-scored with **MIMIC-train** median/SD (MC-MED stats are not used); MIMIC temperature already converted F->C in the cohort file ((F-32)*5/9; MC-MED is in C); inputs removed: **age** (age-free), **pain**, race, time; arrival mode reduced to the shared EMS/non-EMS encoding already used in both cohorts (Walk-in and Private-car columns are constant zero in both); gender as male flag; text = same frozen multilingual MiniLM embedding of the chief complaint (+ text-missing flag); missing-vital indicators and mask augmentation (vitals 0.15, text 0.10) as in the forward recipe. Class map ESI 1->Critical, 2->High, 3->Medium, 4-5->Low (unchanged). Class weights/early stopping use MIMIC only.

## Source training (frozen, no tuning)
Encoders: `ce_uw` (four-class CE, unweighted) and `ord_out` (ordinal latent s with ordered thresholds + admission head, lambda_out=0.5, MIMIC ED disposition ADMITTED vs HOME as outcome). Same two-tower concat MLP (hidden 256, dropout 0.2), Adam lr 2e-3, wd 1e-5, batch 1024, <=15 epochs, patience 3 on **MIMIC-val** loss of the model's own objective. Seeds 0-9 (10). Fallback if compute-limited: stop after the same number of complete seeds for both encoders, minimum 5, and state the number. MC-MED receives forward passes only.

## Methods compared (all receive ONLY the n labeled calibration stays; no unlabeled target pool)
- Source fixed thresholds / argmax (n=0, zero-shot) for both encoders.
- Temperature + 3 class biases (ce_uw), N(0,4) prior (as forward protocol).
- Target-prevalence-matched cutpoints on the score s: prevalence = class counts of calibration stays + 1 smoothing; cutpoints = quantiles of the **calibration sample's own scores** (ce_uw: s = P@[0,1,2,3]; ord_out: latent s).
- Macro-F1-optimised cutpoints fitted on the calibration sample only (20 quantile bins of the sample scores, exhaustive over triples).
- OALD full model: ord_out + target ordinal channel (3 thresholds + scale), as in the forward protocol, decision = argmax.
- Calibration sizes n = 100, 300, 1000, 3000, 10000 stays; 10 draws per n (seeds 1000*draw+n); 10 encoder seeds. Zero-shot (n=0) reported separately.

## Metrics and uncertainty
Macro-F1 (primary), balanced accuracy, Critical recall, High+Critical recall (= 1 - severe under-triage; both reported), severe under-triage (true High/Critical -> Low/Medium), false escalation (true Low/Medium -> High/Critical), QWK, Brier and ECE for probability-producing methods (cutpoint methods give hard labels: not applicable). Uncertainty: **patient-level bootstrap** (resample confirm patients, 200 replicates) applied to the run-averaged metric; paired differences use the same replicates; run (seed x draw) SDs also reported. CIs are conditional on the trained encoders (seed spread is shown separately). Actual Critical counts in each calibration sample are reported per n (mean/min/max, share of draws with zero Critical).

## Preregistered hypothesis and decision rule
H_primary: at n=1000, `ce_uw` prevalence-matched cutpoints achieve higher macro-F1 than OALD (ord_out + target channel). "Supported" if the paired patient-bootstrap CI excludes 0 at n=1000 and the sign agrees at >=4 of 5 sizes; "reversed" if CI excludes 0 in the other direction; otherwise "inconclusive". Secondary: macro-F1-optimised cutpoints vs prevalence cutpoints; temperature+bias vs cutpoints; safety metrics. No method added, dropped or tuned after seeing MC-MED results; any deviation is logged in the results report.

## Known limits
One source/target pair reversed; exposed cohorts; MC-MED Critical prevalence 0.82% (confirm half ~430 Critical stays; small-n samples hold 0-3 Critical cases); frozen embeddings; admission definitions differ (outcome used only for source supervision); not clinical evidence.

## Addendum A (logged 2026-12-10T16:09:50+05:30, BEFORE any MC-MED prediction or label was inspected)
Observed compute: each source-training run takes ~85 min (all runs hit the 15-epoch cap), so 10 seeds would need ~7 h. Applying the pre-declared fallback ("stop after the same number of complete seeds for both encoders, minimum 5"): the processes run seeds in pairs (0&5, 1&6, 2&7, ...); training will be stopped after the third round, giving **6 complete seeds (0,1,2,5,6,7) for both encoders**. `rev_eval.py` will be run with SEEDS=[0,1,2,5,6,7] (a one-line change of the SEEDS list only; no other edit). Seeds 3,4,8,9 are not used even if partially finished.

---
## Addendum B (logged 2026-12-10 ~17:45, before any MC-MED result inspected)
- Six seeds (0,1,2,5,6,7) completed for both encoders; training processes stopped. A partial `ce_uw_s8.npz` exists and is NOT used.
- `rev_eval.py` line 13 changed to `SEEDS = [0, 1, 2, 5, 6, 7]` (only edit, as pre-declared in Addendum A). Copy in `code_frozen/` updated.
- New SHA256 of `code_frozen/rev_eval.py`: see command output recorded in `code_frozen/SHA256SUMS_after_seed_edit.txt`.
