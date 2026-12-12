# Method re-implementation status

Scripts: `verify_v62_independent.py` (parts R, S), `verify_platt_defect.py`; earlier `scripts/v62/audit_v62.py`. Replays use the runner's seeding scheme and the same data file (shared by necessity), and otherwise own code. Replays: 120 TEST replicates per (model, K) for K in {8, 32, 64}, models C and A, comparing per-replicate risk R and flag rate to `raw_real_test.npz`.

| Method | Definition (frozen protocol/implementation) | Independently re-implemented? | Replay result |
|---|---|---|---|
| M0 v6.1 ALC-FS | rank r = largest r with P(Bin(n, 0.05) >= r) >= 0.90, threshold s_(r); flag if score >= threshold; r = 0 flags everyone | Yes (pure-Python exact `math.comb`) | max abs difference 0.0 (R and flag), all cells |
| M1 design-effect | rho_hat = ANOVA ICC of probit-ranked scores, clipped to [0,1]; DEFF = 1 + (n/K - 1) rho_hat; n_eff = floor(n/DEFF); r_eff from M0 rule at n_eff; r = max(1, floor(r_eff (n+1)/(n_eff+1))) | Yes (manual ANOVA with tie-averaged ranks and `statistics.NormalDist`) | 0.0 difference, all cells |
| M2 one-per-cluster | random permutation of critical calibration visits, first visit per cluster, then M0 | Yes, own loop; uses the same RNG stream (permutation call) so equality is possible | 0.0 difference, all cells |
| Marginal CRC | largest j with j/(n+1) <= alpha, threshold s_(j) | Yes (different formulation from floor-index) | 0.0 difference |
| Naive quantile | s[min(floor(alpha n), n-1)] | Yes | 0.0 difference |
| Platt calibration | logistic regression y ~ a + b logit(score) on all calibration visits | Yes (scipy BFGS with analytic gradient; fit accuracy checked: max per-sample gradient 5e-9) | **MISMATCH**: see below |
| Simple calibrated classifier (CAL05) | flag if Platt p >= 0.5 | Yes | **MISMATCH** (inherits Platt defect) |
| Cost-sensitive (COST19) | flag if Platt p >= 1/20 | Yes | **MISMATCH** (inherits Platt defect) |

## Defect found in the frozen Platt fit
`triagesafe/v62/alc_fs_c.py::platt_fit` uses plain Newton steps (25 iterations, no step control). In a large share of replicates it diverges (coefficients of order 1e7), which gives nonsensical flags (for example flag rate 0.44 instead of 0.94 at K = 8). Share of replicates with a diverged frozen fit (|a| or |b| >= 20), TEST partition, 2000 replicates:

| K | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|
| model C | 27.1% | 25.6% | 22.8% | 16.2% | 7.0% |
| model A | 19.5% | 16.3% | 11.8% | 5.7% | 0.8% |

Effect on reported baseline numbers (stored vs recomputed with the verified BFGS fit; `platt_defect_results.json`):
| Cell | COST19 attainment (stored → corrected) | COST19 flag rate | CAL05 flag rate | Platt ECE | Platt Brier |
|---|---|---|---|---|---|
| C, K=16 | 0.75 → 0.98 | 0.84 → 0.95 | 0.15 → 0.05 | 0.167 → 0.046 | 0.240 → 0.140 |
| C, K=32 | 0.84 → 1.00 | 0.88 → 0.96 | 0.12 → 0.05 | 0.127 → 0.040 | 0.210 → 0.139 |
| A, K=32 | 0.93 → 0.99 | 0.94 → 0.96 | 0.07 → 0.04 | 0.071 → 0.036 | 0.169 → 0.140 |
CAL05 attainment is 0.00 in both versions (flags only about 5% of visits). BFGS "non-converged" flags (17-46%) are scipy precision-loss messages; the solutions have gradients near 1e-9 and were stable under a Nelder-Mead polish (coefficient shift <= 4e-8).

## What was not affected
All order-statistic methods (M0, M1, M2, MARG, NAIVE), hence the primary endpoint, the M1-vs-M0 comparison and the paired tests, reproduce exactly. The synthetic experiment does not use Platt. The shifted-evaluation run's Platt baselines are affected by the same defect (not recomputed).

## What was not independently re-implemented or verified
- Metrics derived from counts (balanced accuracy, macro F1, false escalation) and the raw-score Brier/ECE: recomputed only through the same formulas, not separately coded.
- Synthetic simulation (`run_synth`), including known-risk computation: not re-implemented.
- Shifted-evaluation run: not replayed.
- Model-score generation (upstream of `nhamcs_scores.npz`): outside scope.
- Replays cover 120 replicates per cell, not all 2000, except for the order-statistic cells checked in the paired analysis.

## Frozen artefacts that now contain incorrect statements (not modified, per instruction)
`V62_BASELINE_COMPARISON.md` (CAL05 and COST19 columns and rows, Platt ECE/Brier), `V62_RESEARCH_DECISION.md` ("Calibrated: no ... Platt scaling halves it but a calibrated 0.5 cutoff has sensitivity 0.14"), and `real_test.json`, `real_test_shift-0.5.json`, `real_dev.json` fields `CAL05`, `COST19`, `score_quality.brier_platt/ece_platt`. Correcting them needs a new versioned file or commit, which was not authorised here.
