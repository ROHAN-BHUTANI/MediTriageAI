# Independent correction audit

Same assistant as the implementer; "independent" means separately written code and numerical methods, not a second human. Script: `scripts/v62_corrected/verify_corrected.py`; output `results/v62_corrected/verification_corrected.json`. The implementation's own unit tests (`tests/test_platt_v621.py`, 15 passed) are not counted as verification.

| Check | Method | Result |
|---|---|---|
| Coefficients | scipy BFGS with analytic gradient on 798 sampled fits (K = 4, 16, 32, 64; both models; every 40th replicate), compared to the corrected fit | max coefficient difference 5.2e-7 |
| Optimality | first-order condition evaluated at the corrected solution | max gradient 1.4e-5 (sum scale, thousands of rows) |
| Probability validity | own sigmoid, counts of non-finite or out-of-range | 0 invalid |
| Decisions | own threshold on own probabilities vs stored flag rates and miss rates for CAL05 and COST19 | max flag-rate difference 0.0, max miss-rate difference 0.0 |
| Determinism | refit twice | identical |
| Stored JSON vs raw arrays | recomputed attainment, flag rate, Wilson CI (`scipy.stats.binomtest`), failure counts | max difference 3.7e-7 |
| Paired statistics | manual exact McNemar (`math.comb`), t-interval, discordant counts and mean difference vs stored table (8 comparisons) | all discordant counts and means match, p-values match to 1e-12 relative |
| Brier and ECE | own formulas on 200 sampled replicates (C, K = 32) | Brier 0.1381 vs stored 0.1385; ECE 0.0396 vs 0.0399 (sampling difference) |
| Frozen record untouched | `git diff HEAD` empty for `results/v62/real_test.json`, `raw_real_test.npz`, `triagesafe/v62/alc_fs_c.py`, `scripts/v62/run_v62.py`; SHA-256 recorded | unchanged |
| Regression suite | ALC-FS, v6.1, v6.2 and Platt tests together | 52 passed, 1 skipped |

## Not independently verified
- The shifted-evaluation corrected run and the DEV smoke run were produced by the same script and not separately replayed.
- The 798 fit checks are a sample (every 40th replicate), not all 20,000 fits per run; the whole-run stability rests on the reported failure statistics (2 explicit failures, 0 non-convergence at K >= 8).
- Verification shares the replicate-draw scheme and the data file with the runner.
- Order-statistic rules were not recomputed here (verified in the Phase-2 review).

## Residual risks
1. The convergence rule was changed after a DEV smoke run (disclosed; correctness-only, no evaluation outcome used).
2. The corrected COST19 rule has no guarantee; its high attainment is a property of this pool and its cutoff.
3. Explicit failures at K = 4 mean those cells summarise 1999 of 2000 replicates.
4. The frozen result files still contain the faulty Platt fields. They are corrected only through these reports and `results/v62_corrected/`, and are not rewritten.
