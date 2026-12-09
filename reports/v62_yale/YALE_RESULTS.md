# Yale ED replication: results (protocol frozen in commit a2ec63a)

Source: `results/v62_yale/yale_results.json`, produced by `scripts/v62_yale/run_yale.py` (5 splits x 3 sites, 2000 replicates, alpha 0.05, delta 0.10). Not independently re-verified yet.

## Setting
Critical = ESI 1-2 is 39% / 24% / 5% of visits at sites A / B / C. Pooled gradient-boosting score, test AUROC 0.908 / 0.863 / 0.867 (A / B / C, stable across splits). Calibration critical pool: 37,890 / 11,656 / 1,130; test critical: 37,686 / 11,836 / 1,124.

## Test 1: within-site, visit-level (mean attainment of P(R <= 0.05) over 5 splits; worst split in brackets)
| n | A | B | C |
|---|---|---|---|
| 45 | 0.900 (0.89) | 0.897 (0.86) | 0.881 (0.81) |
| 90 | 0.947 (0.94) | 0.940 (0.90) | 0.927 (0.84) |
| 180 | 0.951 (0.94) | 0.945 (0.89) | 0.920 (0.79) |
| 360 | 0.920 (0.88) | 0.897 (0.76) | 0.851 (0.52) |

v6.1 flags 59-75% of visits (the critical class is common at A and B, so the workload is high). Marginal CRC attains 0.42-0.68 and the naive quantile 0.32-0.48, so both fail, consistent with the NHAMCS finding that v6.1 is the only one of the three near the target.

**Pre-set criterion (mean >= 0.88 at every site and n, no split below 0.80): NOT met.** Misses: C at n=360 (mean 0.851, worst split 0.52), and worst splits below 0.80 at B n=360, C n=180, C n=360. Likely cause, not proven: at n=360 the calibration draw is 32% of the 1,130-visit site-C pool, so replicates are strongly dependent and each split behaves nearly all-or-nothing, and the test set (about 1,100 critical visits) adds evaluation noise of roughly 0.007 in R. Site A and B, with large pools, are close to or above 0.90 at every n except the worst B/C splits. The no-patient-ID limitation (repeat visits) could also contribute and cannot be checked.

## Test 2: cross-site transfer (v6.1, n=360, mean over 5 splits)
| source -> target | attainment | mean R |
|---|---|---|
| B -> A | 0.979 | 0.030 |
| C -> A | 0.996 | 0.029 |
| pooled others -> A | 0.980 | 0.030 |
| A -> B | 0.766 | 0.042 |
| C -> B | 0.959 | 0.034 |
| pooled others -> B | 0.773 | 0.042 |
| A -> C | 0.637 | 0.047 |
| B -> C | 0.812 | 0.038 |
| pooled others -> C | 0.685 | 0.045 |

Pre-set "failure demonstrated" criterion (attainment < 0.5 for some pair): NOT met; the lowest is 0.637. Transfer degrades attainment for targets B and C (0.64-0.81 from A or pooled) but not for A, where calibration on other sites is conservative. Direction depends on the pair, so this is evidence that calibration does not transfer reliably, not a uniform failure.

## What this supports
- Supports (limited): the v6.1 order-statistic rule is close to the target within site when pools are large, and beats marginal and naive rules by a wide margin.
- Does not support: that the within-site guarantee holds at small sites with large n relative to the pool; cluster-aware rule benefit (not testable with 3 sites).
- Not a new method and not clinical validation. Critical definition and 5% target remain unreviewed assumptions.

## Independent re-check (split 20261001)
`verify_yale.py` refits the model, rebuilds the partition and recomputes the v6.1 rank (via `binom.ppf`, not the project code) and attainment/flag rate for 3 sites x n in {45, 360} with the same seeds. All 6 cells match the JSON exactly (output in `verify_yale_output.txt`). No leaky feature names (no ESI, disposition or site); partitions are disjoint by construction; n_min check: rank(44)=0, rank(45)=1. This confirms the code reproduces itself and the rule is implemented as specified. It does not address the repeat-visit (no patient ID) limitation or the unreviewed critical definition.
