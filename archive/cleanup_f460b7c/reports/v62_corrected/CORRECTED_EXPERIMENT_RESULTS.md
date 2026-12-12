# Corrected experiment results (TEST partition, 2000 replicates; CORRECTED values vs FROZEN values)

Source: `results/v62_corrected/platt_test.json`, `platt_test_shift-0.5.json`, `platt_dev.json` (100 replicates, smoke), with raw arrays. Frozen originals remain in `results/v62/` unchanged. Failures: 1 of 2000 replicates at K = 4 for each model (model C: perfectly separable sample; model A: single-class sample), explicit, excluded and counted; zero failures at K >= 8. Mean 4.0-4.2 Newton iterations, maximum 7, final gradient norm <= 2.7e-5.

## Cost-sensitive rule COST19 (flag if calibrated p >= 0.05), attainment of R <= 0.05 and flag rate
| Model, K | Frozen attain / flag | **Corrected** attain / flag | Corrected sensitivity |
|---|---|---|---|
| C, 4 | 0.57 / 0.77 | **0.79 / 0.89** | 0.959 |
| C, 8 | 0.67 / 0.80 | **0.90 / 0.93** | 0.981 |
| C, 16 | 0.75 / 0.84 | **0.98 / 0.95** | 0.989 |
| C, 32 | 0.84 / 0.88 | **1.00 (0.998) / 0.96** | 0.992 |
| C, 64 | 0.93 / 0.93 | **1.00 / 0.97** | 0.993 |
| A, 4 | 0.60 / 0.81 | **0.74 / 0.88** | 0.952 |
| A, 8 | 0.73 / 0.86 | **0.87 / 0.92** | 0.977 |
| A, 16 | 0.84 / 0.90 | **0.96 / 0.95** | 0.988 |
| A, 32 | 0.93 / 0.94 | **0.99 / 0.96** | 0.992 |
| A, 64 | 0.99 / 0.97 | **1.00 / 0.97** | 0.995 |
False escalation at C, K = 32 is 0.953; balanced accuracy 0.519; macro F1 0.208. The rule meets the target mainly by flagging 95-97% of visits (mean miss rate 0.008 at C, K = 32, far below 0.05); it has no finite-sample statement.

## Simple calibrated classifier CAL05 (flag if p >= 0.5)
Attainment 0.00 (upper Wilson bound 0.002) in every cell, before and after. Corrected flag rate 4-6% (frozen 5-18%), sensitivity 0.12-0.15 (about 0.13 at C, K = 32): it is not a safety rule.

## Platt Brier and ECE on held-out clusters (TEST)
| Cell | Frozen Brier / ECE | **Corrected Brier / ECE** | Raw score Brier / ECE |
|---|---|---|---|
| C, 4 | 0.264 / 0.210 | **0.147 / 0.074** | |
| C, 16 | 0.240 / 0.167 | **0.140 / 0.046** | |
| C, 32 | 0.210 / 0.127 | **0.139 / 0.040** | 0.229 / 0.274 |
| C, 64 | 0.169 / 0.074 | **0.138 / 0.036** | |
| A, 32 | 0.169 / 0.071 | **0.140 / 0.036** | |
Local recalibration works well in this pool (ECE about 0.04 vs 0.27 raw). Brier values barely change with K once K >= 8.

## Shifted evaluation (SYNTHETIC perturbation: critical-visit logits -0.5), COST19
C, K = 16 / 32: frozen 0.67 / 0.81 → **0.88 / 0.97** (flag 0.95 / 0.96). A, K = 16 / 32: 0.74 / 0.87 → **0.85 / 0.93**. CAL05 stays at 0.00. The order-statistic rules are unchanged by the correction (still fail: M1 0.38 at C, K = 32). COST19 degrades less only because it flags nearly everything.

## Paired comparisons on identical replicates (TEST, successful fits)
| Cell | COST19 vs | Attained only by COST19 / only by other | Exact McNemar p | Flag-rate difference (COST19 minus other), 95% bootstrap CI |
|---|---|---|---|---|
| C, 16 | v6.1 | 234 / 32 | 4e-39 | +7.0 pts (6.8 to 7.3) |
| C, 16 | M1 | 107 / 37 | 4e-9 | +3.6 pts (3.3 to 3.9) |
| C, 32 | v6.1 | 284 / 0 | 6e-86 | +10.0 pts (9.8 to 10.1) |
| C, 32 | M1 | 143 / 1 | 1e-41 | +7.6 pts (7.4 to 7.7) |
| A, 16 | M1 | 121 / 69 | 2e-4 | +3.5 pts (3.2 to 3.8) |
| A, 32 | M1 | 206 / 6 | 4e-53 | +8.0 pts (7.8 to 8.2) |
(Model A vs v6.1: K = 16 +7.4 pts, K = 32 +10.3 pts; all in `platt_test.json`.) Unlike M1-vs-v6.1, these pairs are not structurally one-sided, so McNemar is meaningful as a description of Monte-Carlo paired outcomes, with the usual caveat that replicates are overlapping resamples of one 221-cluster pool; the flag-rate gaps are the more informative quantity.

## Net reading
Corrected COST19 attains the target for K >= 16 in this pool but flags 3.5-8 points more visits than the design-effect rule M1 and 7-10 points more than v6.1. The M1 and v6.1 rows of the frozen record are unchanged.
