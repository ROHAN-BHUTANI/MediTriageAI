# 02 Metric and bootstrap verification

Audit 2026-12-10. Code: `audit_verify_metrics.py` (sklearn recomputation + own bootstrap), `audit_verify_checkpoints.py` (re-inference). Outputs: `audit_verify_metrics_output.json`, `audit_verify_checkpoints_output.json`. Aggregates only.

## 1. Metric definitions and denominators (read from `aggregate_af.py`, VERIFIED)
| Metric | Formula in code | Denominator / note |
|---|---|---|
| Per-class F1 | 2TP/(2TP+FP+FN) from the 4x4 confusion matrix; classes with zero support excluded from the macro mean | all four classes present in both test sets |
| Macro-F1 | unweighted mean of the four class F1 | |
| Weighted-F1 | support-weighted mean | |
| Critical recall | TP_crit / true Critical | 136 (MC-MED test), 20,410 (MIMIC) |
| Critical precision | TP_crit / predicted Critical; 0 if none predicted (silent 0, not NaN) | never triggered: every checkpoint predicts Critical at least once; 0 NaN bootstrap draws |
| Under-triage | (true High or Critical predicted Low or Medium) / all true High or Critical | argmax decision; gameable alone (all-High gives 0) |
| AUROC | roc_auc_score of (High or Critical) vs rest, score = P(High)+P(Critical) | binary |
| Seed sd | sample sd, ddof=1, 3 seeds | |

## 2. Independent recomputation
- Method: sklearn `confusion_matrix`, `precision_recall_fscore_support`, `f1_score`, `roc_auc_score` from the saved `*_probs.npz` and labels, for all 24 checkpoints on the original MC-MED test, age-free MC-MED test and MIMIC cohort = **72 evaluations** (the earlier check covered 3).
- Result: max absolute difference vs the reported values is **0.0** for macro-F1, critical recall/precision, under-triage, AUROC, confusion matrices, per-class P/R/F1, and for the seed means and sds. Exact equality is expected because the formulas are algebraically identical and use float64; it also confirms that the report table was generated from these files.
- Regeneration from weights: all 24 age-free checkpoints re-run on MC-MED test and MIMIC (48 evaluations) and all 24 original checkpoints on MC-MED test (24): max abs probability difference 1.8e-7, 0 argmax disagreements. 24/24 age-free checkpoint hashes match the manifest.
- Not independently recomputed: ECE and AUPRC (not used in any conclusion).

## 3. Bootstrap implementation (VERIFIED by reading and re-implementing)
- Resampling unit: patient. `boot_metrics` maps encounters to patient ids (`np.unique(cluster, return_inverse)`), draws patient counts with `rng.multinomial(n, 1/n)` (equivalent to drawing n patients with replacement), and weights each encounter by its patient's count. All encounters of a resampled patient stay together, repeated draws replicate all of them. I checked equivalence against literal row duplication (`np.repeat`) on one MIMIC resample: max abs metric difference 0.0.
- Clusters: MRN for MC-MED (9,126 test patients, 15,967 visits), `subject_id` for MIMIC (171,084 patients, 355,363 stays; 58,662 patients with several stays).
- Pairing: within one `boot_metrics` call every model uses the same weights per resample, so the original-vs-age-free comparison A is genuinely paired. Comparison B (MIMIC minus MC-MED) subtracts draws from two independently resampled cohorts, which is the correct independent-samples treatment. The experiment did **not** compute architecture-vs-architecture CIs (the gate/augmentation claims in `05` rest on point means and seed sd); I computed them (section 5).
- CI: 2.5/97.5 percentiles of the seed-averaged statistic over 1000 draws (percentile bootstrap). Correct for these metrics; no bias correction.
- Seed variation: not included in the CIs by construction (models are fixed); reported separately as sd. The report says so, and this is consistent.
- My own bootstrap (different seeds 424242/424243, 1000 draws): CIs differ from the reported ones by at most 0.002 (MIMIC) and 0.009 (MC-MED, critical-precision tails, n=136 critical cases). No statistical error found.
- Encounter-level vs patient-level (MIMIC macro-F1, 200 draws, 3-seed mean): half-width 0.0017 vs 0.0022 (concat) and 0.0022 vs 0.0024 (proposed): clustering inflates the width by only ~10-25%, so repeated stays have a minor effect on uncertainty. Patient-level was nonetheless the correct choice.
- Unstable/missing classes: none occurred (no empty class in any resample, no NaN precision). The code would silently report 0.0 critical precision for a resample with no predicted Critical; it did not happen.
- Limitation: the MC-MED Critical class has 136 test cases, so critical precision/recall CIs are wide (e.g. recall half-width ~0.08) and in-domain Critical-class differences between architectures are mostly within noise.

## 4. Baselines added for context
| | MC-MED test | MIMIC |
|---|---|---|
| Prevalence Low/Med/High/Crit | 0.100/0.655/0.236/0.0085 | 0.071/0.538/0.333/0.057 |
| Macro-F1, predict all Medium | 0.198 | 0.175 |
| Macro-F1, predict all High | 0.096 | 0.125 |
| Under-triage, all Medium / all High | 1.0 / 0.0 | 1.0 / 0.0 |

## 5. Paired architecture comparisons (own bootstrap, same resampled patients; seed-averaged macro-F1 difference [95% CI, test-sample only]) and seed-level checks
| Comparison (A minus B) | MC-MED | MIMIC | Seed-level on MIMIC (A / B) |
|---|---|---|---|
| fusion (concat) vs text | +0.073 [0.054, 0.092] | +0.022 [0.021, 0.024] | .365 .363 .383 / .342 .351 .350 |
| fusion vs vitals | +0.171 [0.156, 0.187] | +0.077 [0.074, 0.079] | .365 .363 .383 / .288 .287 .306 |
| gated plain vs concat | -0.002 [-0.010, 0.006] | +0.011 [0.010, 0.012] | .372 .387 .383 / .365 .363 .383 |
| gated+ind+aug vs concat+ind+aug | +0.013 [0.005, 0.021] | +0.012 [0.011, 0.013] | .407 .398 .393 / .378 .394 .392 |
| augmentation, gated | -0.002 [-0.010, 0.005] | +0.019 [0.018, 0.020] | .404 .400 .396 / .372 .387 .383 |
| augmentation, gated+ind | +0.013 [0.006, 0.020] | +0.021 [0.020, 0.022] | .407 .398 .393 / .373 .367 .396 |
| ind+aug, concat | -0.008 [-0.017, 0.001] | +0.018 [0.017, 0.019] | .378 .394 .392 / .365 .363 .383 |
| indicators, gated | -0.007 [-0.014, 0.000] | -0.002 [-0.003, -0.001] | .373 .367 .396 / .372 .387 .383 |
Reading: MIMIC intervals are ~0.001-0.002 wide because n is very large; with 3 seeds the seed-to-seed spread (0.01-0.02) is the more honest uncertainty, and several MIMIC gaps (gate vs concat, indicators) are of the same size as seed spread. Augmentation and fusion-vs-single-modality are the only effects where every seed agrees.

## 6. Additional checks
- AUROC CI (patient bootstrap, 200 draws, seed 0): MIMIC text 0.701 [0.699, 0.703], concat 0.735 [0.733, 0.737], proposed 0.772 [0.770, 0.773]; MC-MED 0.755/0.815/0.815 (half-width ~0.01).
- Prevalence reweighting of MIMIC to MC-MED class priors (diagnostic, not a correction; assumes class-conditional behaviour unchanged): macro-F1 text 0.348->0.369, struct 0.294->0.301, concat 0.370->0.393, gated plain 0.381->0.401, gated+aug 0.400->0.413, concat+ind+aug 0.388->0.407, proposed 0.400->0.415. Critical precision falls (0.17-0.26) as expected.
- MIMIC strata by whether the exact complaint string occurs in MC-MED training (20.5% seen): macro-F1 seen vs unseen = text 0.412 vs 0.329, concat 0.420 vs 0.355, proposed 0.443 vs 0.385, vitals-only 0.289 vs 0.295. Text models do worse on unseen strings, and even seen strings score below in-domain (0.42 vs 0.56), so vocabulary novelty is not the whole story. Class prevalence is similar in the two strata (Critical 6.1% vs 5.7%), so the gap is not a prevalence artefact. Exploratory.
