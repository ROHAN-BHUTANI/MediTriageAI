# v6.2 independent verification

Same assistant as the implementer, so this is a mechanical second implementation, not a human review. Script: `scripts/v62/audit_v62.py`, output `results/v62/audit_v62.json`.

| Check | Result | Evidence |
|---|---|---|
| Rank rule against written method | PASS | Pure-Python exact binomial (`math.comb`) reproduces the first feasible n = 45 and gives zero rank for n = 44 |
| M0 and M1 re-implementation | PASS | Manual ANOVA ICC (own tie-averaged probit ranks) and exact binomial ranks replayed 150 test replicates at K = 8 and 32 (model C); per-replicate risk R differs from the runner by exactly 0.0 |
| Calibration/evaluation separation | PASS | Calibration and evaluation clusters disjoint in every replayed replicate (0 overlapping rows); DEV and TEST partitions disjoint (221 + 221); no thresholds tuned on evaluation clusters; no hyperparameters |
| Attainment and Wilson CIs | PASS | Recomputed from raw arrays with `scipy.stats.binomtest(...).proportion_ci(method='wilson')`; max difference from the JSON 4e-7 |
| Sample-size calculation | PASS | n_min = 45 (alpha 0.05, delta 0.10) |
| Unit tests | PASS | `tests/test_alc_fs_c.py` 9 passed (v6.1 equivalence, no-clustering reduction, monotone in rho, ICC recovery, determinism, exact guarantee under iid) |
| Baseline comparability | PASS WITH LIMITATIONS | All methods share draws, evaluation sets and metrics. The cost-sensitive and calibrated-classifier baselines use Platt scaling fit on all calibration visits, a different information set from the order-statistic rules |
| Reproducibility | PASS WITH LIMITATIONS | Deterministic seeds (`SeedSequence([20260902, model, K, i])`), manifest in each JSON (python 3.12.10, numpy 2.4.4, scipy 1.17.1). Replay shares the seeding scheme and data file with the runner. Not re-run from scratch on a second machine |
| Result-to-manuscript consistency | NOT APPLICABLE | No v6.2 manuscript was written; v6.1 paper is unchanged |

## Not independently reproduced or verified
- M2 (subsampling) and the Platt/cost baselines were not re-implemented.
- Synthetic results were not independently recomputed.
- The NHAMCS score file was produced by earlier code; its provenance rests on the v6.1 audit.

## Methodological risks that remain
1. **Post-hoc amendment.** Real-data K was restricted after a 100-replicate DEV smoke run (Amendment 1). The reason is stated, only K changed, and no method or criterion changed; a reviewer may still discount it.
2. **Finite pool.** 221 hospital-years in the TEST partition. Calibration clusters come from the same pool as evaluation clusters, so results describe resampling within this pool, not a new hospital, a new year or a new country.
3. **Heuristic rule.** M1 has no finite-sample proof; its validity here is empirical. At model A, K = 32 it misses the pre-specified criterion (0.89).
4. **Dominance by conservatism.** M1 always selects a threshold at or below v6.1's, so any attainment gain costs flagged patients (+2 to 4 points); a rank-matched comparison against v6.1 at equal workload was not run.
5. **Target definition.** Pooled visit-weighted risk across clusters. Per-hospital risk is not controlled; one-per-cluster subsampling targets a different (cluster-weighted) quantity.
6. **Evaluation noise at large K.** K = 64 is flagged exploratory.
7. **Uncalibrated scores and a weak model.** Discrimination at NHAMCS is poor, so safe rules flag most visits; this limits any claim of decision efficiency.
8. Warnings of numerical overflow in `exp` occur for extreme scores and give probability 0, which is the correct limit.

## Pre-commit check notes (added at commit time)
- **Deviations from the written protocol:** (1) the oracle-rho ablation was run only on the synthetic data, not on NHAMCS; (2) the paired M1-vs-M0 comparison was first computed in an inline script, now saved as `scripts/v62/paired_tests.py` (same seed and logic; it refuses to overwrite `paired_tests.json`, so it was not re-run); (3) the audit replay covers model C at K = 8 and 32 only; (4) repeated subsampling and an M2 re-implementation were not done.
- **Literature references still needing systematic or primary-source verification:** Korn and Graubard 1998 (checked only via NCHS/SAS/StatCan snippets), Vovk 2013 volume and pages (snippet), arXiv:2306.06342, 2601.01223, 2609.30781, 2512.14727 (snippets only), the JSSAM survey-interval simulation study, and the claim that randomised exact binomial rules are classical (not searched). Dunn, Wasserman and Ramdas (JASA 2023) and Learn-then-Test (arXiv:2110.01052) were confirmed to exist by search. No literature search of systematic-review grade was performed.
- **Status:** no v6.2 manuscript exists; nothing here is publication-ready, clinically validated or approved.
