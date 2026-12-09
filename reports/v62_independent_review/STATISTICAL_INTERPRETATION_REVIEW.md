# Statistical interpretation review

Evidence: `results/v62/*.json`, `raw_*.npz` (frozen), plus `verification_results.json`, `platt_defect_results.json` (this review). The sensitivity analysis in section 4 is an exploratory re-analysis on the TEST partition using the frozen M1 function with a rho override; it selects nothing and changes no decision.

## 1. Do the attainment rates support the stated conclusion?
Stated conclusion: v6.1 falls short of the 0.90 target under hospital-year clustering; the design-effect rule (M1) restores validity for the primary model at a workload cost; this is empirical, not a guarantee.
- **v6.1 shortfall:** model C K=16 / 32: 0.88 [0.86, 0.89] / 0.86 [0.84, 0.87]; model A 0.82 / 0.79. The Wilson upper bounds are below 0.90, so the shortfall is supported *within the pool*. The mechanism (within-cluster dependence) is consistent with the synthetic study (ICC 0.09: 0.88 at K=32; ICC 0.23: 0.80) and with the NHAMCS pool ICC of 0.11 (normal-score ICC on test-pool critical visits).
- **M1 validity:** model C K=16 / 32: 0.94 [0.93, 0.95] / 0.93 [0.91, 0.94], criterion met; model A K=32: 0.89 [0.88, 0.90], criterion not met. The conclusion "met for one model of two" is correctly stated. Correct reading: M1 is **more conservative than v6.1 by construction** (rank never above v6.1's), so higher attainment is expected; the informative question is whether the extra conservatism is the right amount, which depends on the ICC estimate (section 4).

## 2. Replicate counts and confidence intervals
2000 replicates per cell give Wilson half-widths of about 0.01-0.02 near 0.9. The CIs treat replicates as independent, but they are overlapping resamples (K of 221 clusters, without replacement; K=64 is 29% of the pool) from one fixed pool and one fixed random split. They quantify Monte-Carlo error only. Not quantified: variation across alternative cluster splits, across years or hospitals not in the pool, and the effect of the only 221 clusters. The DEV half was run only for 100 smoke replicates and never fully evaluated, so replication across halves is absent.

## 3. Cluster dependence and effective sample size
- The design-effect formula assumes an equal-cluster-size DEFF for the *score*; the risk that matters is the clustered indicator 1[S < T]. Normal-score ICC (0.11) is used as a proxy; cluster sizes here are heterogeneous (median 8 critical visits, range 0-68). No theory ties the proxy to the indicator's design effect.
- There is no finite-sample guarantee for M1, and the rank mapping `r = floor(r_eff (n+1)/(n_eff+1))` is a heuristic. Empirical attainment of 0.93 is not a probability statement about a new calibration draw from another population.
- M2 (one visit per cluster) has an order-statistic argument for the cluster-weighted target (consistent with Dunn et al. Theorem 5 in spirit; the PAC-type extension is my derivation), but it flags everyone below K about 45 and targets a different quantity from the pooled visit-weighted risk used for evaluation, so its 1.00 attainment at K < 64 reflects deferral, not skill.

## 4. Sensitivity to the estimated intraclass correlation (exploratory, 300 replicates, frozen `m1_threshold`)
Pool ICC 0.110 (C) and 0.112 (A); estimated rho_hat has mean about the pool value but SD 0.045-0.069 (coefficient of variation about 40-60%).
| Model, K | rho_hat used | Attainment | Mean flag rate |
|---|---|---|---|
| C, 32 | estimated | 0.947 | 0.887 |
| C, 32 | pool value | 0.950 | 0.888 |
| C, 32 | 0.5 x pool | 0.933 | 0.881 |
| C, 32 | 1.5 x pool | 0.967 | 0.897 |
| C, 32 | 0 (= ignoring clustering) | 0.870 | 0.863 |
| A, 32 | estimated | 0.900 | 0.883 |
| A, 32 | pool value | 0.920 | 0.884 |
| A, 32 | 0.5 x pool | 0.887 | 0.876 |
| A, 32 | 1.5 x pool | 0.943 | 0.892 |
| A, 32 | 0 | 0.783 | 0.860 |
(K=16 is similar; see `verification_results.json`.) Attainment moves by 3-6 points as rho varies by a factor 2, while flag rate moves by about 1 point, so the safety margin is sensitive to the ICC estimate and the model-A result sits at the edge of the criterion. This is an argument for an estimation-aware (upper-bound) version, which was not built.

## 5. Workload increase
M1 flags 2.3-3.9 points more visits than v6.1 (bootstrap CIs in `PAIRED_TEST_VERIFICATION.md`). Every rule that meets the target flags 84-100% of visits at NHAMCS, so the cost is small relative to a very large baseline; "decision efficiency" is not improved.

## 6. Secondary model
Model A K=32: M1 0.89 (the stored 2000-replicate value; 0.90 in the 300-replicate re-analysis, consistent within Monte-Carlo error). The criterion is not met for A. v6.1 on A is worse (0.79). A single-model success is not general.

## 7. Distribution shift
The synthetic perturbation (logit -0.5 on critical evaluation visits) drives every order-statistic rule below the target (C, K=32: v6.1 0.18, M1 0.38, marginal 0.02). This is expected, since a shifted critical-score distribution violates exchangeability. The Platt baselines in that run are affected by the same defect as in the main run, so their shift numbers (for example COST19 0.81) are not reliable. The correct statement: no rule tested is robust to a shift of this size, and the guarantee requires exchangeability between calibration and deployment critical scores.

## 8. Correction to the calibration statements
The frozen reports said the score is "not calibrated" and that Platt scaling "halves" ECE. With the verified fit, the raw score has ECE 0.27 (K=32, C), while locally recalibrated Platt probabilities have ECE about 0.04 and Brier 0.139 (raw 0.229). So local recalibration works well in this pool; the earlier 0.127 came from diverged fits. The cost-sensitive rule (flag if p >= 0.05) then attains the target in this pool (0.98-1.00 at K >= 16 for model C) with 95-96% of visits flagged, which is more workload than M1 (88-91%) but is not a guarantee (it has no finite-sample statement). The M1-vs-v6.1 conclusion is unaffected; the "baseline comparison" narrative needs correction.

## 9. Empirical attainment vs mathematical guarantee
- M0: exact training-conditional guarantee under exchangeable critical scores (Vovk Prop. 2b); violated by clustering (shown).
- M1: no guarantee; empirical attainment in one pool; sensitive to rho_hat.
- M2: argument for the cluster-weighted target only.
- Nothing bounds per-hospital risk, subgroup risk, temporal drift or an unseen country.
- The 5% target and the critical definition remain unreviewed research assumptions.

## Verdict
The stated conclusion (modest, empirical, one dataset) is supported for the order-statistic comparison. Statements about the Platt baselines, calibration and shifted baselines in the frozen reports are not.
