# Phase 7D: Remaining unresolved issues

Status words: **RESOLVED** (settled by evidence), **PARTLY RESOLVED**, **UNRESOLVED** (evidence missing; no definitive claim made), **PENDING** (known work not yet done).

## A. Newly identified or still open after the corrections
| # | Issue | Status | Detail |
|---|---|---|---|
| 1 | MC-MED release 118,385 visits / 70,545 patients vs local 106,293 / 61,027 | **UNRESOLVED** | Unchanged from Phase 7B. Disclosed in manuscript Section 3.1 and Limitation 13. |
| 2 | OALD acronym expansion | **UNRESOLVED** | Not recorded anywhere; manuscript calls it a provisional project label. |
| 3 | Reverse-direction share of loss recovered (about 35%) | **PARTLY RESOLVED** | Arithmetic verified, but the reference value (0.615) comes from a different cohort and class mix; no reverse decomposition has been run. Stated as approximate. A decomposition using existing scores would be new analysis and needs authorization. |
| 4 | Why Phase 6A used six of ten forward seeds | **UNRESOLVED** | The seed list is in the analysis script and the reports ("6 seeds used") but no rationale is recorded. Possibly a consistency choice; this is a guess and is not in the manuscript. |
| 5 | Table 5 operating curves are in-sample | **DISCLOSED** | Cutpoints are set and evaluated on the same development half; they are descriptive. A held-out version exists only in the Section 8 draw-based results. |
| 6 | Provenance of some Critical-recall values | **PARTLY RESOLVED** | 0.244 / 0.411 (n=1000 draws) are in the Phase 6A output JSONs in the session scratchpad, not in a repo report; the repo report text gives 0.24, 0.21 and 0.38 without distinguishing settings. Needs the script and JSONs archived in `experiments/` (not done). |
| 7 | Original "0.14 to 0.19" range | **PARTLY RESOLVED** | Not traceable as written; replaced by traceable numbers. Which architecture the audit calls "proposed" is unverified. |
| 8 | Table 4 forward cells without intervals | **PENDING** | Disclosed. |
| 9 | Table 4 vs Table 5 differences cannot be separated | **DISCLOSED** | Seeds, partition, cutpoint source and draws all differ together; no factor is isolated. |

## B. Carried over from Phase 7B/7C (unchanged by this phase)
| Issue | Status |
|---|---|
| Missing CIs (forward Phase 3 cells, derived High recall and false escalation, per-class P/R, robustness cells) | PENDING |
| Eight `[CITE-PENDING]` groups; refs 5 to 18 only earlier-verified; Wilks and Clopper-Pearson titles unchecked | PENDING |
| CRS-Triage not read in full | PENDING |
| Clinician review of severe under-triage definition and the four-class ESI merge | PENDING |
| Documented literature search | PENDING |
| Figures F1 to F10 not generated (F9, F10 need raw scores or re-inference) | PENDING |
| Reverse source models hit the 15-epoch cap | PENDING (disclosed) |
| Stale "sealed MIMIC test" wording in historical documents; "10 seeds" header in 5C `RESULTS_TABLES.md`; "0.01" age-removal sentence | PENDING; historical files intentionally unedited |
| Phase 6A script and JSON outside the repo; all artifacts untracked | PENDING |
| Author, ethics, data-use, funding, competing-interest statements | PENDING |
| Every cohort and partition exposed; no pristine external confirmation | Limitation (permanent for this draft) |

## C. Already resolved (not reopened)
Seed count for Phase 5C (six; 0,1,2,5,6,7). Age-removal effect about 0.02. Stale P2 range. Seed/partition disclosure for Table 5 (P3). P1 overclaim wording.

## D. Scientific and literature limitations that remain
Two US academic hospitals; exposed cohorts and partitions; ESI label noise; one preregistered hypothesis only; intervals exclude retraining variance and have no multiplicity control; the strongest rule uses target class counts; forward and reverse experiments differ in design; no prospective or clinical evaluation; literature coverage is not systematic. The corrected manuscript still must not be described as submission-ready or publication-ready.
