# Ranking vs Threshold Diagnostics (Stage 1, saved predictions only, no retraining)

Script: `experiments/oald_v1/diag_ranking_threshold.py` (+ `diag_em_fix.py`). Raw output: `experiments/oald_v1/diag_ranking_threshold_output.json`.
Inputs: age-free MC-MED test predictions (source, 15,967 visits) and MIMIC-IV-ED **train+val** predictions (target, 355,363 stays). The MIMIC test partition was NOT touched. Numbers are 3-seed means.

## Method
- Scalar acuity score s = P(class) @ [0,1,2,3] (expected acuity from the four-class softmax).
- Ranking: c-index (mean pairwise class AUROC), QWK, ordinal MAE, Spearman.
- Threshold: replace argmax with 3 cutpoints on s. Two comparators:
  - prevalence-quantile cutpoints (matches target class marginals; uses target label marginals, NOT label-free)
  - cross-fit "oracle" cutpoints (2-fold patient-grouped, fit on target labels; an **upper bound, not a method**)
- Decomposition of the external macro-F1 gap = threshold-recoverable + ranking residual + cut-family mismatch.

## Results (external = MIMIC train+val)
| Model | MC-MED mF1 | MIMIC mF1 | MIMIC c-index | MIMIC QWK | oracle-cut mF1 | prevalence-quantile mF1 |
|---|---|---|---|---|---|---|
| text | 0.485 | 0.348 | 0.692 | 0.266 | 0.428 | 0.419 |
| struct | 0.387 | 0.294 | 0.664 | 0.228 | 0.387 | 0.383 |
| concat | 0.559 | 0.370 | 0.739 | 0.332 | 0.479 | 0.477 |
| proposed | 0.563 | 0.400 | 0.763 | 0.380 | 0.494 | 0.492 |

- Concat: MC-MED c-index 0.814, QWK 0.519, ordinal MAE 0.304; MIMIC c-index 0.739, QWK 0.332, MAE 0.503.
- Concat gap decomposition (macro-F1 0.559 -> 0.370 = 0.189): **threshold-recoverable 0.109 (~58%)**, **ranking residual 0.063 (~33%)**, cut-family mismatch 0.017 (~9%).
- Safety: MIMIC argmax Critical recall 0.063, under-triage 0.747. With oracle cutpoints: Critical recall 0.326, under-triage 0.414.

## Conclusions (H1)
- **Both** degrade: ranking loses ~0.075 c-index (0.814 -> 0.739) and thresholds lose most of the macro-F1. H1 (decomposition) is supported descriptively: a majority of the external F1 loss is a threshold/prior problem, a substantial minority is genuine ranking loss that no recalibration can fix.
- Matching only the target prevalence in score space recovers almost all of the oracle gain (0.477 vs 0.479). This is much larger than the ~0.02 from earlier label-shift evaluation reweighting, because the cutpoints move, not the evaluation weights.
- Ranking transfers (c-index 0.74-0.76 vs 0.5 chance): the stop condition "ranking does not transfer" is **not** triggered.

## Caveats
- Cutpoint comparators use target labels (aggregate marginals or a ~50% cohort fold); a few-shot, patient-separated calibration sample is tested in Stage 3, not here.
- MIMIC train+val is already exposed to earlier work (see `MIMIC_TEST_EXPOSURE_AUDIT.md`); no sealed-test claims.
- **Label-free EM prior-shift is invalid** for these models: it collapsed (macro-F1 0.14-0.29 in-domain vs argmax 0.485-0.559) because the classifiers use class-weighted loss and are uncalibrated posteriors. A sqrt-prior correction (`diag_em_fix.py`) did not repair it. EM is dropped as a comparator unless posteriors are calibrated first; BBSE-style or calibrated prior adjustment is used instead.
- The expected-acuity score under class-weighted training is a heuristic ordinal readout, not a calibrated latent; this is what the OALD latent score replaces.
- Class-wise error and label-vs-outcome relationship: see `OUTCOME_HARMONIZATION_REPORT.md` (admission rate by class is monotone in both sites but differs in level).
