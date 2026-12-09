# Site C attainment shortfall (n=360): diagnosis

Run: `scripts/v62_yale/diagnose_site_c.py` -> `results/yale_diagnostics/site_c_diag.json`. Frozen results unchanged. The 5 frozen splits reproduce the frozen attainment (differences <= 0.0005, from the new replicate seeding only for the extra checks); 10 additional split seeds (20261101-20261110) were added as a sensitivity analysis, not a change to the primary analysis. Written after seeing the Yale results and ChatGPT's critique; the diagnostic was not pre-registered.

## Finding
Site C has 1,130 calibration critical visits and about 1,100 test critical visits. For one split the 2,000 replicates share one calibration pool and one test set, so attainment within a split is mostly decided by how that split's pool and test tails compare.

| Quantity (site C, n=360, v6.1, rank 13) | 5 frozen splits | 10 extra splits | all 15 |
|---|---|---|---|
| Attainment vs the test set (as in the primary analysis), mean | 0.851 | 0.896 | 0.881 |
| spread between splits (sd) | 0.185 | 0.113 | 0.136 |
| worst split | 0.523 | 0.624 | 0.523 |
| Attainment judged against the calibration pool itself | 0.954 | 0.956 | 0.955 |
| Attainment with test-set bootstrap | 0.844 | 0.861 | 0.856 |
| Calibration draws with replacement (sensitivity) | 0.815 | 0.860 | 0.845 |
| Mean miss rate on test critical visits | 0.037 | 0.038 | 0.038 |

2 of 15 splits are below 0.80, none below 0.50.

## Explanations
- **Supported: split-level realization of the pool vs test tails.** Judged against its own pool the rule attains 0.955 in every split (sd 0.004), so the rule works as designed relative to the pool it is calibrated from. Against the test set attainment varies from 0.52 to 0.996. The difference between the 5% score quantile of the test critical visits and that of the pool correlates 0.83 with attainment across the 15 splits: bad splits are those where the test tail is heavier than the pool tail. With about 1,100 critical visits per side the realized 5% tail differs by chance, and the 5th-percentile quantile of the test side sets the miss rate.
- **Partly supported: test-set noise.** The binomial standard error of the miss rate is about 0.0065. Bootstrapping the test set lowers mean attainment from 0.881 to 0.856 and 15-50% of replicates sit within one standard error of the 5% boundary in the worst splits. It adds noise but does not alone explain the spread.
- **Not supported: replicate overlap as the cause.** Two draws of 360 overlap in about 115 visits, but replicates are conditionally independent given the pool and the pool-relative attainment is fine. The earlier wording ("replicates strongly dependent") overstated this; the correct statement is that replicates share one pool and one test set.
- **Unresolved: repeat visits.** Without a patient ID this cannot be assessed (see PROTOCOL_LIMITATIONS.md).

## Reading
Over 15 splits, mean attainment is 0.881 with a standard error of about 0.035 (95% interval about 0.81-0.95), which is consistent with the 0.90 target and also with a modest shortfall. The primary-analysis miss at C n=360 is better described as high split-to-split variability at a small site than as evidence that the rule fails there. This does not show the guarantee holds; it shows five splits were too few to tell. Mean miss rate (0.038) is below 0.05, so the rule is conservative on average at this site; the failures are tail-sampling luck.
