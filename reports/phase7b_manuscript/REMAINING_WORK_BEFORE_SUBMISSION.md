# Phase 7B: Remaining work before submission

The draft is **not submission-ready**. It is complete for supervisor review.

## A. Blocking
1. **MC-MED size gap UNRESOLVED**: release 118,385 visits / 70,545 patients vs local 106,293 / 61,027 (gap 12,092 / 9,518). Identify how the local file was obtained (version, subset, filter), and document it. Until then the manuscript does not claim the full release.
2. **Citations**: replace every `[CITE-PENDING]` (ESI, label noise, recalibration, multimodal fusion, outcome-supervised triage, MiniLM, temperature scaling, label shift, ordinal models). Re-verify refs 5–18 against primary pages; check Wilks and Clopper–Pearson titles; add the Scientific Data MC-MED paper and PhysioNet standard citations with full author lists.
3. **Read CRS-Triage in full** (MC-MED tables, conformal content) and decide on comparison.
4. **Documented literature search** (databases, terms, dates, inclusion). The manuscript makes no absence-of-prior-work claim; keep it that way until done.
5. **Historical report errors** (5C header "10 seeds"; "0.01" age-removal sentence; stale "sealed MIMIC test may be used" language in files listed in the conflict register). Correct only with the author's authorization; the manuscript uses the resolved values.

## B. Analyses and artifacts (each needs authorization; none done)
6. Per-class and CI tables that currently lack intervals (forward Phase 3 CIs; DERIVED High recall / false escalation).
7. Figures F9, F10 (need raw scores or re-inference).
8. Seed and optimisation checks: reverse source models hit the 15-epoch cap; confirm effect on conclusions.
9. Copy the Phase 6A script and JSON from the scratchpad into `experiments/`; decide an archive policy for the many untracked artifacts (nothing is committed).
10. Fixed-prior or external-site check: all cohorts and partitions are exposed. A pristine confirmation requires new data under a new protocol (not authorized).

## C. Scientific review
11. Clinician review of the severe under-triage definition (1 − High+Critical recall) and of the ESI→4-class mapping.
12. Explain or soften the label-noise/prevalence-shift reading; keep causal language out.
13. Supervisor review of framing: exploratory diagnostic study, not a novel-algorithm paper; OALD reported as an investigated hypothesis that did not beat simpler comparators; its acronym is undefined in project documents.
14. Journal selection and formatting; author contributions, ethics and data-use statements (PhysioNet credentialed use; no patient-level data in the manuscript), conflicts of interest, funding.
15. Code and data availability statement (data are credentialed; share code and aggregates only).

## D. Standing constraints
No commit or push without explicit authorization. Credentialed data stays local. No MIMIC test partition use. No new training without authorization.
