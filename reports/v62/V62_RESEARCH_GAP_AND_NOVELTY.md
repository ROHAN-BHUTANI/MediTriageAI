# v6.2 research gap and novelty assessment (written before any v6.2 code or experiment)

Baseline verified: repository `C:/Users/bhuta/Desktop/MediTriageAI_Data_Engine`, branch `training-pipeline`, HEAD `3913db6`. Staged changes: none. Untracked: `data/mimic_derived/`, `results/triagesafe/baselines_dev_quick.json` (untouched), `reports/prepush/` (audit reports).

## 1. What v6.1 actually does (read from `triagesafe/alc_fs.py`, `alc_fs_v61.py`)
For n critical calibration scores, sorted, it takes T = s_(r) with r = the largest rank such that P(Bin(n, alpha) >= r) >= 1 - delta (r = 0 means flag everyone). Flag if score >= T. This is the Vovk-style training-conditional (PAC) guarantee for a continuous score, with exchangeable critical calibration and target visits. It has no model of clusters, no use of non-critical visits, and no shift handling. v6.1 only corrects the baseline `marginal_threshold`.

## 2. Measured weakness of v6.1 (existing results, not new)
With whole hospital-year clusters drawn at NHAMCS the attainment of P(R <= 0.05) is 0.84 against a nominal 0.90. A permutation null restores about 0.90, so the shortfall comes from within-cluster dependence (ICC of the critical score 0.098, about 11 critical visits per cluster on average). The v6.1 guarantee is therefore not valid when the calibration sample is a handful of hospital-years.

## 3. Candidate directions considered
| Direction | Closest prior work (verified by search this session) | Verdict |
|---|---|---|
| Cluster-aware calibration for hierarchical data | Dunn, Wasserman, Ramdas, JASA 2023 118(544):2491-2502 (arXiv:1809.07441: single/repeated subsampling, CDF pooling); Distribution-free inference with hierarchical data (arXiv:2306.06342); Korn and Graubard 1998, Survey Methodology 24(2) (Clopper-Pearson with effective sample size = n / design effect) | Method not novel. Subsampling and design-effect adjustment are existing tools |
| Randomised threshold to remove integer slack (0.96 to 0.92 vs 0.90) | Randomised exact binomial tests and intervals are classical statistics (not searched this session; treat as prior art until shown otherwise) | Not novel; small gain |
| Multi-constraint control (miss and workload) | Learn then Test (Angelopoulos et al., arXiv:2110.01052) covers multiple risks and fixed-sequence testing | Not novel |
| Training-conditional guarantee itself | Vovk, Machine Learning 92:349-376 (2013) | Not novel (already acknowledged in v6.1) |
| Unseen-hospital guarantee | Searches surfaced marginal, group-conditional and hierarchical-coverage work in clinical settings (for example arXiv:2601.01223, arXiv:2609.30781, not read in full) but no theorem I could confirm for coverage at a new hospital | Open gap, but a distribution-free theorem needs hospital-level exchangeability, which one national survey cannot test |

## 4. Honest novelty position
No element of a cluster-aware ALC-FS is a new statistical method. The defensible contribution is **empirical and methodological-comparative**: a pre-registered, hospital-cluster-disjoint comparison of three ways to restore the high-probability guarantee for a clinical under-triage threshold when calibration data come as hospital-years (ignore clustering, design-effect effective-n, one-visit-per-cluster subsampling), reporting validity, workload cost and failure modes on real clustered triage scores. That fills a gap in the applied literature I could find, but a systematic search was not performed, and a reviewer can fairly call it an application of known tools.

Evidence that would establish the claim: (a) v6.1 attainment significantly below 0.90 (Wilson upper bound < 0.90) in held-out cluster-disjoint evaluation, (b) a v6.2 variant with Wilson lower bound >= 0.88 at all pre-specified sizes, (c) bounded workload cost, replicated on a second independent source.
Evidence that would disprove it: the v6.1 shortfall disappears out of sample; or no variant restores validity without flagging nearly everyone; or the result holds only in one cluster split.

## 5. Not verified
Peer-reviewed status and exact claims of arXiv:2601.01223, 2609.30781 and 2512.14727 were taken from search snippets. Korn-Graubard details come from NCHS and SAS documentation snippets, not the original paper.
