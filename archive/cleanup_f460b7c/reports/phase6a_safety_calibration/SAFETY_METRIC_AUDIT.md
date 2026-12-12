# Phase 6A: Safety metric audit

Class map (project convention): Critical = ESI 1 (class 3), High = ESI 2 (class 2), Medium = ESI 3 (class 1), Low = ESI 4-5 (class 0). Confusion matrix `cm[true, pred]`. Definitions below are taken from `experiments/oald_v1_reverse/rev_eval.py` (`mets`) and `experiments/oald_v1/oald_eval.py` (`mets_cm`).

| metric | formula | denominator (event set) | in saved Phase 5C/OALD artifacts? | reliably computable from saved scores? |
|---|---|---|---|---|
| Macro-F1 | mean over 4 classes of 2TP/(row+col sum) | all stays | yes (mean, bootstrap CI, run_sd) | yes |
| Balanced accuracy | mean per-class recall | all stays | yes | yes |
| Critical recall | cm[3,3] / cm[3,:] | true Critical only (432 in reverse dev, 436 in confirm; 10,175 in forward dev) | yes (aggregate) | yes, but unstable when Critical is rare |
| High recall (class 2 alone) | cm[2,2] / cm[2,:] | true High | forward `high_recall` yes; reverse 5C: no | yes |
| **High+Critical recall** | cm[2:,2:].sum() / cm[2:,:].sum() | true High + true Critical | yes | yes |
| **Severe under-triage** | cm[2:,:2].sum() / cm[2:,:].sum() | true High + true Critical | yes | yes, **identical to 1 - High+Critical recall by construction** |
| **False escalation** | cm[:2,2:].sum() / cm[:2,:].sum() | true Low + true Medium | yes | yes (large denominator, well measured) |
| Escalation PPV (1 - false discovery among escalations) | cm[2:,2:].sum() / cm[:,2:].sum() | all predicted High/Critical | no | yes (computed in Phase 6A) |
| Per-class precision / recall | cm diag / col, row sums | per class | not stored (only crit recall and aggregates) | yes, regenerable; not generated in this phase |
| Confusion matrices | cm | all | not stored (only aggregates) | yes, regenerable deterministically from scores + draw seeds |
| QWK | 1 - sum(W*O)/sum(W*E), W=(i-j)^2/9 | all | yes | yes |
| Brier, ECE (10 bins, top-label) | standard | all | yes for probability methods | yes (not recomputed here) |

## Key distinctions (do not treat as interchangeable)
- "Severe under-triage" in this repo = a true High/Critical stay predicted Low/Medium (a 2-level boundary error across Medium|High). It is exactly 1 - High+Critical recall. It is NOT "Critical missed" and NOT "any under-triage". A Critical patient predicted High counts as correctly escalated; a High patient predicted Critical also counts as correct.
- Critical recall depends on the third cutpoint t3 (High|Critical boundary); High+Critical recall depends only on t2 (Medium|High boundary). The two constraints act on different thresholds.
- Clinical under-triage definitions vary across the literature (for example, ESI 1-2 assigned ESI 3-5, or any lower acuity than a reference standard). I have not verified any one definition against a primary source in this phase. The repo's definition should be stated as project-specific.
- Reference label caveat: ESI is nurse-assigned and has inter-rater variability (Mistry et al. 2018, abstract-level in the project's prior-art table). "Under-triage" here means disagreement with the recorded ESI, not with true patient need. Recall of ESI 1-2 is not recall of clinical deterioration.
- Outcome anchoring: only admission is harmonised across sites; ICU and mortality are not available for MIMIC locally (earlier phase). No outcome-based safety metric is available.

## Availability gaps
- Phase 5C `results.json` has no per-draw values, so seed-to-seed and draw-to-draw spread of safety metrics is not in the artifact (only `run_sd` over seed x draw runs of the point metrics).
- No stored confusion matrices or per-class precision.
- Temperature/bias parameters per draw not retained.
- Patient-cluster information exists (MRN / subject in the data arrays) and was used for patient-level bootstrap in Phase 5C and in the Phase 6A Pareto CIs.

## Interpretation limits
- Meeting a numeric recall target on a small sample is a statement about that sample's order statistics. It is not a safety guarantee for the next patient (see `CALIBRATION_FEASIBILITY.md`).
- False escalation (0.15 to 0.8 depending on the recall target) is a workload and crowding cost, not a harmless error. It must always be shown next to recall.
- No threshold in the repo is justified by clinical or regulatory literature. This audit found no pre-existing clinically justified R_min (see Phase 6A decision).
