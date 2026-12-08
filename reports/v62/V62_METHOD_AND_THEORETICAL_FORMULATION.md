# v6.2 method: cluster-aware ALC-FS (working name ALC-FS-C)

## Research question
When a hospital's calibration data come as K hospital-year clusters with dependent visits, can a modification of the v6.1 order-statistic rule restore P(R(T) <= alpha) >= 1 - delta for the pooled critical-visit miss rate of held-out clusters, at acceptable workload cost?

## Notation
Score S, critical set, R(t) = P(S < t | critical) over the target population, flag if S >= t. Calibration: K clusters, n_c critical visits in cluster c, n = sum n_c.

## Rules (fixed before running)
- **M0, v6.1 ALC-FS**: T = s_(r), r = pac_rank(n, alpha, delta). Exact if critical calibration scores are exchangeable with target critical scores. Not exact under clustering.
- **M1, ALC-FS-D (design-effect)**: rho_hat = ANOVA intraclass correlation of normal scores of critical calibration scores (ranks mapped by the normal quantile function), clipped to [0, 1], needs K >= 2. mbar = n / K, DEFF = 1 + (mbar - 1) rho_hat, n_eff = n / DEFF, r_eff = pac_rank(floor(n_eff), alpha, delta); if r_eff = 0 flag everyone, else r = max(1, floor(r_eff (n + 1) / (floor(n_eff) + 1))) and T = s_(r). **Heuristic**: effective-sample-size adjustment in the style of Korn-Graubard; no finite-sample guarantee, and uncertainty in rho_hat is not propagated.
- **M2, one-per-cluster subsampling (Dunn et al. style, single subsample)**: draw one critical visit uniformly from each cluster that has one, apply M0 to that sample. Exact for a new random cluster's random critical visit if clusters are exchangeable; the target differs from the pooled visit-weighted risk when critical counts differ across clusters (they do: median 8, range 0 to 68 here). Wasteful: uses at most K scores.

## Baselines
- Marginal split CRC (v6.1 `marginal_threshold`), naive empirical quantile.
- Simple calibrated classifier: Platt scaling of logit(S) fitted on all calibration visits (critical and not), flag if calibrated probability >= 0.5.
- Cost-sensitive decision: same calibrated probability, flag if p >= 1/(1 + c) with c = 19 = (1 - alpha)/alpha, the Bayes rule when a missed critical costs 19 times a false flag. No guarantee.
- Selective escalation: M0-M2 report "defer" when no feasible rank exists (flag everyone); the defer rate is reported.

## What can and cannot be claimed
- M0: exact training-conditional guarantee under exchangeable critical visits (Vovk 2013, order statistics). Violated here by clustering.
- M2: exact under cluster exchangeability and a cluster-weighted target. Not proved for the pooled target.
- M1: no guarantee. Any validity is empirical, for this data and these cluster sizes.
- Nothing here bounds the miss rate of one particular hospital, a subgroup, or after drift. The critical definition (ESI-like immediacy 1-2) and alpha = 0.05 are research assumptions with no clinical review.

## Expected advantages and failure modes
M1 should raise attainment toward 0.90 at modest extra workload; it can fail if rho_hat is noisy at small K (the known main cause of undercoverage in survey intervals, as reported in a JSSAM simulation study found via search) or if clustering also changes the score shift, not just correlation. M2 should be valid but flag nearly everyone until K approaches 45.
