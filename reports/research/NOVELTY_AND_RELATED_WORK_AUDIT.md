# Novelty and related-work audit (2026-12-01)

The full search record (five rounds with Perplexity, Elicit, Consensus, Scite, SciSpace, YILA, arXiv and Crossref verification, with what was read versus only seen as a snippet) is in `docs/GAP_ANALYSIS.md`. This file adds the statistical-method lineage for ALC-FS and narrows the claim.

## Method lineage (verified on Crossref)
| Work | Relation to ALC-FS |
|---|---|
| Wilks 1941, Ann. Math. Stat. 12:91-96, doi:10.1214/aoms/1177731788 | Order-statistic tolerance limits and the sample size for them: the same Beta/binomial identity. EXACT PRIOR for the construction. |
| Clopper and Pearson 1934, Biometrika 26:404-413, doi:10.1093/biomet/26.4.404 | The one-sided bound U(k, n, delta). EXACT PRIOR. |
| Vovk 2013, Mach. Learn. 92:349-376, doi:10.1007/s10994-013-5355-6 | Training-conditional validity of inductive conformal predictors (PAC-type guarantee over the calibration draw). CLOSELY RELATED. |
| Angelopoulos et al. 2025, Ann. Appl. Stat. 19(2):1641-1662, doi:10.1214/24-AOAS1998 (Learn then Test) | High-probability risk control by testing candidate thresholds. CLOSELY RELATED; our rule is a single order statistic, no multiplicity. |
| Angelopoulos et al. 2022, arXiv:2208.02814 (Conformal Risk Control) | The marginal rule used as a baseline. |

## Application-level neighbours (from the earlier rounds)
CRS-Triage (MIMIC-IV-ED + MC-MED, no conformal, separate splits); Zendal (federated ESI 1-2, within-dataset); Shahid (cross-site CRC violations in segmentation, shrinkage remedy); imaging conformal-triage and pitfalls papers; Lee et al. (retrieval for LLM triage). None found that applies a high-probability miss-rate rule with a sample-size formula to ESI across independent hospitals. This is "not found", not "absent"; the search was screening-grade and not a PRISMA review.

## Narrowed claim
- NOT novel: the rule, the bound, the sample-size formula, marginal-vs-conditional distinction.
- Claimed: (a) the ESI 1-2 under-triage application with an explicit critical-denominator target; (b) the measured behaviour of source / naive / marginal / ALC-FS thresholds across calibration sizes at MC-MED and NHAMCS, including the workload price and the failure under hospital-year dependence; (c) the zero-shot MIMIC to MC-MED and NHAMCS transfer evidence and embedding-gain replication.
- A reviewer may reasonably call this "classical statistics applied to a clinical task". The honest category is an applied empirical study.
