# v6.2 pre-registered experimental protocol (frozen before any v6.2 result was computed)

## Data and governance
- **Real data used:** the de-identified NHAMCS score export `results/triagesafe/nhamcs_scores.npz` (public CDC survey; 25,072 adult visits, 442 hospital-year clusters; model scores only, produced by models trained on MIMIC-IV-ED and never fit on NHAMCS). Local, git-ignored, already on disk. No new data accessed.
- **Not used:** MC-MED (credentialed PhysioNet data; no authorization given in this brief), `data/mimic_derived/`, anything new. MC-MED comparison is therefore **not performed**; hospital replication is limited to NHAMCS.
- **Synthetic:** clustered Gaussian simulation to check the rules against known truth; labelled SYNTHETIC wherever reported.
- **Unsupported by the export:** temporal splits (no date field), subgroup analysis (no demographics in the export), native hospital identifiers (clusters are hospital-years). Reported as limitations.

## Splits
Clusters are partitioned once with seed 20260901 into DEV (221) and TEST (221) by random permutation. All decisions about code correctness use DEV and synthetic data only. The final analysis is run once on TEST with fresh seeds. Within a partition, each replicate draws K calibration clusters; evaluation uses all other clusters of the same partition (cluster-disjoint from calibration). No threshold is tuned on evaluation clusters. No hyperparameters exist: rho_hat estimator, c = 19 and the Platt model are fixed by the method definition.

## Design
- alpha = 0.05, delta = 0.10 (primary), models C (primary) and A (secondary).
- K in {4, 8, 16, 32, 64, 110} calibration clusters; 2000 replicates per (K, model); seeds: replicate i uses `SeedSequence([20260902, model_id, K, i])`.
- Missing data: clusters with no critical visit stay in the draw (they contribute non-critical visits); a replicate with fewer than 2 critical calibration visits returns "flag everyone".
- Unit of evaluation risk: pooled critical visits of the held-out clusters of that partition (visit-weighted).

## Endpoints
- **Primary:** attainment A = P(R(T) <= alpha) over replicates, with Wilson 95% CI, per method and K.
- **Validity criterion (pre-specified):** a method is "valid" at K if A >= 0.90 and the Wilson lower bound >= 0.88 at all K >= 16; the v6.1 shortfall is "established" if the Wilson upper bound < 0.90 at some K >= 16.
- **Secondary:** mean and 95th percentile of R; sensitivity (1 - R); flag rate; defer rate (flag-everyone); false escalation rate P(flag | not critical); balanced accuracy; macro F1 (flag vs critical); Brier score and 10-bin ECE of the raw score and of the Platt-calibrated score on held-out clusters.
- **Efficiency comparison:** median flag rate among replicates, and flag rate cost relative to M0 at equal K.
- **Paired comparison v6.2 vs v6.1:** same replicates; McNemar-type exact test on attainment indicators; paired bootstrap CI for flag-rate difference.

## Ablations
M1 with oracle rho (true ICC from all clusters) vs estimated; M2 with repeated subsampling not run (single subsample as defined).

## Robustness (labelled SYNTHETIC perturbation of real scores)
Evaluation-cluster scores of critical visits shifted by -0.5 on the logit scale, to show how all rules fail when exchangeability is broken. No method is expected to be valid under it.

## Failure criteria for the contribution
No variant meets the validity criterion; or the improvement over v6.1 appears only on DEV; or valid variants flag more than 95% of visits at K >= 16.

## Independent audit
A separate script recomputes M0 and M1 for a subset of replicates with a different implementation (direct binomial CDF and a manual ANOVA ICC), checks split disjointness, and cross-checks reported numbers with a regenerated table. Anything not reproduced is listed.

## Amendment 1 (made after a 100-replicate DEV smoke run, before any TEST run)
The DEV smoke run (`results/v62/real_dev.json`, kept) showed v6.1 attainment falling to 0.69 at K = 110 of 221 clusters. Cause analysis: at K = 110 the evaluation set is only 111 held-out clusters (about 1,200 critical visits, sampling SE of R about 0.008), comparable to the safety margin of the rank rule at that n (about 0.008), so finite-evaluation noise deflates attainment for every method, and the cluster-disjoint design cannot test large K. Changes: real-data K is restricted to {4, 8, 16, 32, 64}; K = 64 is exploratory (evaluation noise confound), and the pre-specified validity criterion applies to K = 16 and 32 only. Synthetic experiments use known population risk and do not have this limitation. The DEV observation was used only to restrict K; no method definition, metric or criterion was changed on outcome grounds. The shifted-evaluation robustness run uses logit shift -0.5 on critical evaluation visits.
