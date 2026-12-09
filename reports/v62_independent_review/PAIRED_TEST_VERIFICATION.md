# Paired-test verification (frozen record at commit 2f0997f)

Verification script: `reports/v62_independent_review/verify_v62_independent.py` (part P). Output: `verification_results.json`. Nothing in `results/v62/` or `scripts/v62/` was modified.

## 1. Can `scripts/v62/paired_tests.py` be run safely?
It exits if `results/v62/paired_tests.json` exists, so running it as-is is safe but uninformative. I executed a copy of its source with only the output path redirected (`reports/v62_independent_review/paired_tests_rerun.json`). **Result: byte-for-byte equal parsed content to the committed `paired_tests.json`** (same seed 1, same arrays). PASS.

## 2. Inputs and pairing structure
- Inputs: `raw_real_test.npz`, arrays `{model}_K{K}_{M0_v61|M1_deff}_{R|flag}`, 2000 entries each, for models C and A, K in {4, 8, 16, 32, 64}.
- Pairing: replicate i of both methods uses the same calibration clusters (the runner derives both thresholds from the same draw, seed `SeedSequence([20260902, model, K, i])`), and the same held-out clusters. Independent replay of thresholds (earlier audit and this review) matched the stored risks exactly.
- **Structural dominance:** in all 10 model-by-K cells, M1's risk R is <= M0's and M1's flag rate is >= M0's in every one of the 2000 replicates. This follows from the definition (DEFF >= 1, so M1's rank is never above M0's). Consequence: discordant pairs can only go one way (M0-only count is 0 in every tested cell).

## 3. Test selection and hypotheses
- Attainment: exact two-sided McNemar test on the 2000 paired indicators 1[R <= 0.05]. Null: P(M1 attains, M0 fails) = P(M0 attains, M1 fails). Because one discordant cell is structurally empty, the null is false by construction and the p-value (1e-39 to 1e-68) carries no information beyond "M1 is more conservative". It should not be presented as evidence of a statistical improvement.
- Flag-rate difference: mean paired difference with a percentile bootstrap CI (2000 resamples). Appropriate.
- Multiple comparisons: four McNemar tests (2 models x K = 16, 32); every p-value is below the Bonferroni threshold 0.0125. Not applicable in a meaningful sense given the structural dominance.

## 4. Independent recomputation (manual exact binomial McNemar via `math.comb`, t-interval, bootstrap with another seed)
| Cell | Discordant (M1-only, M0-only) | p (manual) | Flag-rate difference | t 95% CI | Bootstrap CI (seed 2) | Committed CI |
|---|---|---|---|---|---|---|
| C, K=16 | 132, 0 | 3.67e-40 | 0.0342 | 0.0328-0.0357 | 0.0328-0.0356 | 0.0328-0.0357 |
| C, K=32 | 142, 0 | 3.59e-43 | 0.0242 | 0.0234-0.0250 | 0.0233-0.0250 | 0.0234-0.0250 |
| A, K=16 | 225, 0 | 3.71e-68 | 0.0388 | 0.0372-0.0404 | 0.0372-0.0403 | 0.0372-0.0404 |
| A, K=32 | 204, 0 | 7.78e-62 | 0.0229 | 0.0222-0.0236 | 0.0222-0.0236 | 0.0222-0.0236 |
All numbers agree with the committed file. PASS.

## 5. Interpretation limits
- The 2000 replicates are overlapping resamples from one fixed pool of 221 hospital-year clusters, not independent draws from a population. The p-values and CIs describe Monte-Carlo resampling variability within that pool; they do not measure uncertainty about a different pool, split, year or country.
- With 2000 replicates any systematic difference becomes "significant"; effect size (gain in attainment vs extra flagged visits) is the relevant quantity.
- The CIs for flag-rate difference are tight because the difference is nearly deterministic given the pool, not because the population-level cost is known that precisely.

## Verdict
Paired comparison: **reproducible**. Statistical interpretation: the McNemar p-values should be described as uninformative (structural dominance), which the frozen reports do not state.
