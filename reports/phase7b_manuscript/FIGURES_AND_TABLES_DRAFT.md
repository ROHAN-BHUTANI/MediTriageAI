# Phase 7B: Figures and tables draft

## A. Tables (built from existing aggregates only; already embedded in the manuscript)
| ID | Content | Source | Status |
|---|---|---|---|
| Table 1 | MC-MED age-free test: 8 architectures, macro-F1 / Critical recall / severe under-triage with CIs | `04_RESULTS_TABLES.md` A1 | In manuscript |
| Table 2 | Per-class precision and recall (no CIs) | P2 | In manuscript |
| Table 3 | Zero-shot MC-MED→MIMIC, 8 models, CIs | B1, C1, B2 | In manuscript |
| Table 4 | Adaptation methods at n=1000, both directions | `5C/RESULTS_TABLES.md`; POST Phase 3 | In manuscript; forward cells have no CI |
| Table 5 | Safety Pareto (recall floor) with FE and PPV | CF s3 | In manuscript |
| Table S1 (proposed) | Local vs released cohort sizes; MC-MED gap UNRESOLVED | conflict register | Not yet built |
| Table S2 (proposed) | Number-by-number source map | `MANUSCRIPT_EVIDENCE_TRACEABILITY.md` | Exists as that file |

Marker convention in tables: R = reported; DERIVED = arithmetic on stored aggregates; no-CI = no interval available.

## B. Figures: specifications only. None generated.
Raw predictions or per-draw score files are not available in the repo for most of these (the Phase 6A analysis script and JSON are in a session scratchpad, not the repo). Drawing any figure from remembered or retyped numbers would be fabrication, so each spec states what is needed.

| ID | Proposed figure | Data needed | Available now? |
|---|---|---|---|
| F1 | Study design: cohorts, partitions, exposure status of each | text only | Yes (diagram; no data) |
| F2 | Age-free vs with-age macro-F1 per architecture, with CIs | A1, A2 | Yes (aggregates) |
| F3 | Within- vs cross-hospital macro-F1, 8 models | A1, B1 | Yes (aggregates) |
| F4 | Per-class recall, both sites | P2 | Yes (no CIs) |
| F5 | Critical-class confusion rows (MC-MED vs MIMIC) | confusion matrices in `04_RESULTS_TABLES.md` | Yes (means over seeds) |
| F6 | Methods vs sample size n, both directions (macro-F1) | `5C/RESULTS_TABLES.md`; POST | Yes; forward lacks CIs |
| F7 | Severe under-triage vs false escalation scatter by method | Table 4, CF | Yes (aggregates) |
| F8 | Pareto frontier with recall floor | CF s3 | Yes (aggregates) |
| F9 | Critical cases per target sample (distribution, zero-Critical draws) | per-draw counts | **No** (only summary rates); regenerate needs the 30-draw script |
| F10 | Reliability / calibration curves | raw predicted probabilities | **No**; needs re-inference of saved checkpoints, which is a new evaluation and needs authorization |

Rules for building F2–F8: plot only values in the traceability file; draw CI bars only where a CI exists; no interpolated lines between sample sizes beyond what was run; state the seed count (3 for age-free MC-MED/MIMIC, 6 reverse, 10 forward) in each caption.

## C. Draft captions
- **F3.** Macro-F1 within MC-MED and zero-shot on MIMIC for eight age-free fusion architectures (3 seeds each; 1,000 patient-grouped bootstrap CIs on test-sample variability only). MIMIC test partition was not used; the MIMIC figures come from the previously exposed partition identified in the report, not from a pristine hold-out.
- **F7.** Severe under-triage (1 − High+Critical recall) against false escalation for each adaptation rule at n=1000 in the reverse direction; project-specific metric definitions are given in Methods.
- **F8.** Macro-F1 against recall floor for the high-acuity constraint; exploratory, 30 draws, no deployment claim.

## D. Before generating anything
1. Obtain authorization for any re-inference or regeneration.
2. Copy the Phase 6A script into `experiments/` (not done).
3. Re-check every plotted value against the traceability file.
