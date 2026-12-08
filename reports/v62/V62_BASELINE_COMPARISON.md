# v6.2 baseline comparison (TEST partition, 221 hospital-year clusters, 2000 replicates per cell)

Source: `results/v62/real_test.json`, `raw_real_test.npz`, `paired_tests.json`, `synthetic_synthetic.json` (SYNTHETIC), `real_test_shift-0.5.json`. alpha = 0.05, delta = 0.10, target attainment 0.90. Real data: NHAMCS model scores only (public survey, adult visits, ESI-like immediacy label). Model C is primary, model A secondary.

## Primary endpoint: attainment P(R <= 0.05), Wilson 95% CI, model C (flag rate in brackets)
| K clusters | v6.1 (M0) | v6.2 design-effect (M1) | One-per-cluster (M2) | Marginal CRC | Cost-sensitive p>=1/20 |
|---|---|---|---|---|---|
| 8 | 0.90 [0.89,0.91] (0.91) | 0.95 [0.94,0.96] (0.95; defers 53%) | 1.00 (flags all) | 0.59 (0.83) | 0.67 (0.80) |
| 16 | 0.88 [0.86,0.89] (0.88) | 0.94 [0.93,0.95] (0.91) | 1.00 (flags all) | 0.57 (0.82) | 0.75 (0.84) |
| 32 | 0.86 [0.84,0.87] (0.86) | 0.93 [0.91,0.94] (0.88) | 1.00 (flags all) | 0.56 (0.82) | 0.84 (0.88) |
| 64 (exploratory) | 0.81 [0.80,0.83] (0.84) | 0.89 [0.88,0.91] (0.86) | 0.89 [0.87,0.90] (0.91) | 0.53 (0.81) | 0.93 (0.93) |

Model A (secondary), K = 16 / 32: v6.1 0.82 / 0.79; M1 0.93 / 0.89 [0.88,0.90]; marginal 0.53 / 0.50; cost-sensitive 0.84 / 0.93. The simple calibrated classifier (flag if calibrated p >= 0.5) attains 0.00 at every K (sensitivity about 0.14, flags 8-18%); it is not a safety rule.

## Pre-specified criteria
- v6.1 shortfall established (Wilson upper < 0.90 at some K >= 16): **yes** for both models.
- Validity of M1 (A >= 0.90 and Wilson lower >= 0.88 at K = 16 and 32): **met for model C, not met for model A** (K = 32: 0.89, lower bound 0.88).
- Failure criterion (valid variant flags > 95% at K >= 16): not triggered (M1 flags 0.88-0.91).

## Paired comparison M1 vs M0 (same replicates)
M1's threshold is never above M0's by construction (DEFF >= 1), so M1 gained attainment in 132 (C, K=16) and 142 (C, K=32) replicates and lost in none; the McNemar test is therefore uninformative beyond showing the direction (p < 1e-39). The informative number is the price: flag rate +3.4 points (95% bootstrap CI 3.3 to 3.6) at K = 16 and +2.4 points (2.3 to 2.5) at K = 32 for model C; +3.9 and +2.3 points for model A.

## Secondary metrics, model C, K = 32 (means over replicates)
| Rule | Sensitivity | False escalation | Balanced acc. | Macro F1 | R 95th pct |
|---|---|---|---|---|---|
| M0 v6.1 | 0.965 | 0.836 | 0.565 | 0.314 | 0.059 |
| M1 | 0.972 | 0.864 | 0.554 | 0.290 | 0.053 |
| Marginal CRC | 0.951 | 0.787 | 0.582 | 0.352 | 0.077 |
| Cost-sensitive | 0.860 | 0.882 | 0.489 | 0.231 | 0.823 |
Score quality on held-out clusters: Brier 0.229 (raw) vs 0.210 (Platt); ECE 0.274 vs 0.127. The raw model score is poorly calibrated at NHAMCS; calibration does not fix discrimination. Every safe rule flags 84-100% of visits, so the workload cost of the safety guarantee is large, as in v6.1. Subgroup results were not computable (no subgroup fields in the export).

## Synthetic check (SYNTHETIC, known truth, 1000 replicates; target 0.90)
| Intraclass corr. | K | v6.1 | M1 | M1 oracle rho |
|---|---|---|---|---|
| 0 | 32 | 0.89 | 0.91 | 0.89 |
| 0.09 | 32 / 64 | 0.88 / 0.85 | 0.95 / 0.94 | 0.96 / 0.94 |
| 0.23 | 32 / 64 | 0.80 / 0.81 | 0.95 / 0.95 | 0.95 / 0.96 |
M1 restores validity in simulation at these correlations, with the estimated rho performing about as well as the true one at K >= 32; at small K (4-16) it defers often (up to 92% at K = 4 with rho 0.23) and the oracle version defers more. With no clustering M1 is slightly conservative (rho_hat is clipped at 0 and noisy).

## Robustness under shifted evaluation (SYNTHETIC perturbation: critical-visit logits -0.5)
Every rule fails: at K = 32, model C, v6.1 0.18, M1 0.38, marginal 0.02. The cost-sensitive rule rises to 0.81 only because it flags 88%. No method is claimed to be robust to this kind of shift; the guarantee needs exchangeability.

## Not compared
Original ALC-FS (v6) equals v6.1 for the ALC-FS rule and differs only in the marginal baseline, so no separate arm was run. No temporal evaluation, no second real hospital source (MC-MED not authorized for this task), no per-hospital risk.
