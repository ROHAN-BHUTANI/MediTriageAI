# Draft pre-registered protocol: independent replication of cluster-aware calibration (DRAFT, not executed)

Status: draft only. No dataset was accessed. It must be reviewed, and data access authorised by the user and the data steward, before anything is run. It becomes frozen only when committed with a date before any outcome is computed.

## Question
On an independent source with multiple hospitals (or hospital-years), does the design-effect rule restore empirical attainment of P(R <= alpha) >= 1 - delta compared with the pooled order-statistic rule (v6.1), and at what workload cost, with the rule and its parameters frozen in advance?

## Candidate data (none accessed; availability and permission unverified)
- A second multi-hospital emergency dataset with an ESI-like acuity label, a chief complaint and hospital identifiers (and ideally dates). Candidates must be named by the user; MC-MED is a single hospital and cannot give hospital-level clusters, so it supports only a different test (temporal or visit-level).
- If only one hospital is available, the replication is **temporal blocks** (months or quarters as clusters) and is labelled as such, not as hospital-level evidence.

## Frozen elements
Models are the existing MIMIC-trained models (no refit on the new source). Rules: v6.1 (M0), design-effect (M1, exact definition and ICC estimator as in `triagesafe/v62/alc_fs_c.py`), one-per-cluster (M2), marginal CRC, naive quantile, and the corrected cost-sensitive rule (`platt_v621.py`, p >= 0.05). alpha = 0.05, delta = 0.10. Thresholds, K grid and criteria are fixed before data access.

## Design
- Partition clusters once into DEV and TEST by a seeded permutation; use DEV only for code checks; evaluate on TEST once. Calibration and evaluation clusters are disjoint in every replicate. No threshold is tuned on evaluation clusters.
- K grid chosen so that the evaluation set keeps at least 1,500 critical visits (to avoid the evaluation-noise confound found in v6.2).
- 2000 replicates per K, seeds recorded, manifest saved, outputs in a new directory, never overwriting.

## Endpoints and criteria (to be fixed before access)
- Primary: attainment with Wilson 95% CI; the rule is "supported" at K if attainment >= 0.90 and the lower bound >= 0.88 at all K above a pre-set minimum for both models.
- Secondary: mean and 95th-percentile miss rate, flag rate (workload), defer rate, ICC estimate and its variability, ICC-sensitivity (x0.5, x1.5), paired workload differences with bootstrap CIs, Brier and ECE with the corrected fit, failure counts.
- Failure criteria: v6.1 meets the target (no shortfall to correct); or M1 misses the criterion for the primary model; or the shortfall appears only in one split; or valid rules flag more than 95% of visits.
- Report uncertainty across splits (repeat the DEV/TEST partition with several seeds) so that results are not tied to one split.

## Interpretation limits stated in advance
Empirical attainment, not a guarantee; no per-hospital, subgroup or drift claim; the critical definition and the 5% target are unreviewed research assumptions; replication on a single additional source remains weak evidence of generalisation.

## What remains to do before running
Name the dataset and obtain written permission; confirm label definition and cluster identifiers; fix the K grid and minimum K; decide on a matched-workload comparison; have the protocol reviewed.
