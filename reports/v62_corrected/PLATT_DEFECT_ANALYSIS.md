# Platt defect analysis

Frozen code: `triagesafe/v62/alc_fs_c.py::platt_fit` (unchanged at commit 2f0997f). Dates: investigation after the Phase-2 review flagged mismatching replays.

## What the frozen code does
Logistic regression of y on `a + b*logit(score)` by plain Newton iteration: start (a, b) = (0, 1), tiny ridge 1e-6, up to 25 full steps, stop when the largest step is below 1e-9, **return the last iterate whether or not it converged**. No step control, no check that the loss decreases, no convergence flag.

## Reproduction (trace, not assumption)
Replicate (model C, K = 8, replicate 0, TEST pool; 254 calibration visits, 20% critical, scores from logit -4.4 to +7.2, not separable). Loss and step per iteration:
| Iter | Loss | cond(Hessian) | Step | Share of rows with p < 1e-6 or > 1 - 1e-6 |
|---|---|---|---|---|
| 0 | 195.3 | 1.4 | (1.97, 1.47) | 0% |
| 1 | 181.1 | 4.6 | (-2.13, -2.02) | 0% |
| 2 | **252.7** | 1.5 | (3.11, 4.11) | 0% |
| 3 | **543.7** | 14 | (-27.2, -28.1) | 3.5% |
| 4 | 5,431 | 600 | (12,765, 13,564) | 74% |
| 5 | 2.7e6 | 1.0 | (2.2e7, -2.2e8) | 100% |
The very first step overshoots (the slope flips sign), the loss rises from iteration 2, and once probabilities saturate the Hessian vanishes and the step explodes. The `overflow in exp` warnings are a consequence, not the cause.

## Factors investigated
| Factor | Finding |
|---|---|
| Missing step control / line search | **Root cause.** Loss increases at iteration 2 although the Newton direction was a descent direction; a damped step prevents it |
| Convergence criteria | Contributing: none is enforced; the diverged iterate is returned silently and used downstream |
| Hessian conditioning | Not a cause: condition number is 1.4-14 until after the loss has already blown up |
| Extreme logits | Not required: a deterministic synthetic sample with N(0, 2^2) scores and 30 rows diverges. Wide score range raises the risk of overshoot |
| Initialisation | Likely contributing (slope fixed at 1 while the data wanted a different slope), but **not isolated separately** from the missing damping in this analysis |
| Separation | Not a cause here: the diverging replicate is not separable (positives overlap negatives from logit -2.3 to 6.2) |
| Regularisation | 1e-6 is too small to prevent overshoot |
| Class imbalance | Not a cause: divergence occurs at about 20% prevalence |
| Probability clipping | Not a cause; clipping the logit input only bounds scores to +-20.7 |

## Extent
Share of replicates with a diverged frozen fit (|a| or |b| >= 20), TEST partition, 2000 replicates per cell (`results/v62_corrected/platt_test.json`, field `fit.frozen_fit_diverged_share`):
| K | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|
| Model C | 27.1% | 25.6% | 22.8% | 16.2% | 7.0% |
| Model A | 19.5% | 16.3% | 11.8% | 5.7% | 0.8% |
Smaller calibration samples are hit hardest. In a grid of 600 synthetic cases (scale 1-6, n 30-300, 30 seeds) the frozen fit diverged in 353.

## Minimal deterministic regression test
`tests/test_platt_v621.py::test_regression_frozen_fit_diverges_on_ordinary_data` (scale 2, n = 30, seed 4: frozen coefficients exceed 1e3) and `test_corrected_fit_converges_on_the_same_data_and_matches_reference` (corrected fit matches an independent BFGS solution to 1e-5). The frozen defect test deliberately asserts the defect so the frozen file can stay unchanged.

## What the defect affected
Only Platt-based outputs: baselines CAL05 and COST19, and Platt Brier and ECE, in `real_dev.json`, `real_test.json`, `real_test_shift-0.5.json`. The order-statistic rules (v6.1, design-effect, one-per-cluster, marginal CRC, naive) never use the Platt fit.
