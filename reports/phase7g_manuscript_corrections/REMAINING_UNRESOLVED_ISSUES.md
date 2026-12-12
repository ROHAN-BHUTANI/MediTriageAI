# Phase 7G: remaining unresolved issues

No solution is asserted where evidence is missing. Items carried from Phase 7F Section 6 are renumbered; status is as of Phase 7G.

## Resolved in this phase (wording and disclosure only)
M-1, M-2, M-3, M-4; minor m1, m2, m3, m4, m5, m6 (disclosure only), m7, m8, m10, m11.

## Still open
| # | Issue | Status in Phase 7G |
|---|---|---|
| 1 | MC-MED release 118,385 visits / 70,545 patients versus local file 106,293 / 61,027 | Unexplained. `[UNRESOLVED]` kept in Sections 3.1 and 10. |
| 2 | OALD acronym expansion | Not recorded anywhere; not guessed. |
| 3 | Reverse-direction share of macro-F1 loss recovered | Only the crude ratio (about 35%) exists; no reverse decomposition. M-2 now states it is not comparable with the forward 58%. |
| 4 | Why Phase 6A used six of ten forward seeds | Not recorded. |
| 5 | Size of the in-sample bias in Table 5 | Not quantified. Now stated as unquantified (Section 5.5, Limitation 17). |
| 6 | Critical recall 0.244 / 0.411 (n = 1,000 draws, development remainder) | Only in the Phase 6A output JSON outside the repository; repo report text gives 0.24 / 0.21 / 0.38 without settings. |
| 7 | Eight pending citation groups; refs 5 to 18 re-verification; Wilks and Clopper-Pearson titles; MC-MED journal paper; documented literature search; CRS-Triage full read | Open. Literature readiness remains FAIL. |
| 8 | Clinician review of the severe-under-triage definition and the four-class ESI merge | Open. |
| 9 | Missing intervals (forward Table 4 cells, derived High recall and false escalation, per-class P/R, robustness cells) | Open. |
| 10 | Figures F1 to F10 | None generated. |
| 11 | Reverse source models reached the 15-epoch cap | Effect unchecked. |
| 12 | Original "0.14 to 0.19" range | Never traced; replaced in 7D, not reconciled. |
| 13 | Known errors in historical reports (10-seeds header; 0.01 age sentence; stale "sealed" wording) | Left unedited by design. |
| 14 | No pristine confirmation cohort | All partitions exposed. |
| 15 | Phase 6A script and outputs outside the repository; nothing committed | Open. |
| 16 | **m9: supervisor package wording** | Not applied (see `MINOR_CORRECTIONS_REGISTER.md`); needs your explicit instruction. Package files also still point to the 7D manuscript. |
| 17 | **Forward-direction reference value** | New observation, see D-1 below. |
| 18 | In-domain MIMIC "0.03 to 0.04" ECE range, Section 3.4 percentages, derived High recall / false escalation, Section 8 SD ranges and satisfaction rates, 1.75 / 2.09 stays per patient | Not re-verified in 7F or 7G (carried from 7B). |

## Observation found while editing (no number changed)
**D-1.** Draft 1.1 described the reverse reference value (0.615, MIMIC source-validation) as coming from "a different cohort" but did not say that the forward decomposition's reference (the same model's MC-MED test macro-F1, 0.559) is likewise a source-hospital value measured on a cohort with a different class mix from the target. M2-c now says so for both. This weakens, not strengthens, any like-for-like reading and is consistent with M-2. No value changed.

## Methodological discrepancies found in Phase 7G
- Reverse OALD, temperature+bias and fixed-threshold values were re-checked against Phase 5C (PHASE5C_REPORT.md lines 23, 24, 28; RESULTS_TABLES.md lines 7, 33, 36): all match the manuscript. The intervals of OALD [0.392, 0.412] and fixed [0.408, 0.418] overlap, so the manuscript says "did not outperform" (point estimates), not that OALD was significantly worse.
- No numerical error was found. No result was changed.
