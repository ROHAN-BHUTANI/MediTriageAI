# Phase 7A: Figures and tables plan

Nothing here has been generated. Each entry names the source, whether regeneration needs new computation, and the risks. "Aggregate only" means built from stored aggregate JSON/markdown with no row-level data. Row-level patient data and per-visit scores must stay local (PhysioNet DUA); figures contain aggregates only.

## Tables
| ID | Content | Source (existing) | Build from | New computation? | Notes and risks |
|---|---|---|---|---|---|
| T1 | Cohort characteristics, MC-MED vs MIMIC-IV-ED (sizes, patients, prevalence, missingness, EMS share, vocabulary overlap, admit rate) | `reports/transfer_mimic/agefree_v1/04_RESULTS_TABLES.md` (Dataset comparison); `mimic_exclusion_report.json`; `data/mm_mcmed/meta.json`; `OUTCOME_HARMONIZATION_REPORT.md` | stored aggregates | none | Resolve MC-MED 118,385 vs 106,293 (MET G8) |
| T2 | Partition roles and exposure history (what each partition was used for, by which phase) | MET A6; `MIMIC_TEST_EXPOSURE_AUDIT.md`; `PHASE5B...`; `PHASE5C_REPORT.md` | manual from reports | none | Reviewer-critical; wording must say "exposed", never "held-out" |
| T3 | Decision-rule and metric glossary (fixed, temp+bias, prevalence cuts, macro-F1 cuts, OALD, BBSE; macro-F1, Critical recall, severe under-triage, false escalation, escalation PPV, c-index) | `SAFETY_METRIC_AUDIT.md`; protocol files | manual | none | State severe under-triage = 1 - High+Critical recall |
| T4 | Protocol timeline: freeze dates, code hashes, deviations, seed reduction | `PROTOCOL_FROZEN.md`; `01_FROZEN_PROTOCOL.md`; `code_frozen/SHA256SUMS_after_seed_edit.txt` | manual | none | Mark which hypothesis was preregistered |
| T5 | In-domain and zero-shot external results, 8 age-free models: macro-F1, Critical recall, severe UT with CIs and seed sd; derived High recall and false escalation | `04_RESULTS_TABLES.md` A1, B1; `summary_agefree.json` (confusion_mean) | stored aggregates | none for A1/B1; derived columns are arithmetic on stored matrices | Label derived columns DERIVED; no CIs exist for them; do not interpolate |
| T6 | Method comparison at n=1000, both directions: macro-F1, High+Critical recall, Critical recall, severe UT, false escalation (with CIs where stored) | `reports/oald_48h/phase5c_reverse_transfer/RESULTS_TABLES.md`; `POST_AUDIT_AND_CONCLUSION.md` Phase 3; `experiments/oald_v1/eval_phase3_exploratory_output.json` | stored aggregates | none | Forward Phase 3 CIs for FE/UT per method: check JSON; do not invent missing cells |
| T7 | Paired macro-F1 differences with patient-bootstrap CIs (primary: prevalence cuts minus OALD, n=100..10000, both directions; temp+bias; macro-F1 cuts) | `RESULTS_TABLES.md` (5C paired section); Phase 3 text; `EXPERIMENT_RESULTS.md` | stored aggregates | none | Forward per-n paired values beyond n=1000 are not in the reports I read; check `eval_phase3_exploratory_output.json` |
| T8 | Per-class precision/recall at n=1000 for the preferred rule, both directions | not stored (per-draw confusion matrices and per-class values not retained) | regenerate deterministically from saved scores | **yes** (read-only, existing scores, dev/confirm as in 5C) | Needs authorization; use only partitions allowed in that phase; flag exposure |
| T9 | Critical-case counts per calibration sample by n, both directions | `RESULTS_TABLES.md` (reverse, 10 draws); `CALIBRATION_FEASIBILITY.md` (30 draws) | stored aggregates | none | Use the 30-draw version, state draw dependence |
| TS1 | All 8 architectures original vs age-free, all metrics | `results/mm/TABLES.md`; `04_RESULTS_TABLES.md` | stored | none | Label age status per row |
| TS2 | Missing-modality robustness | `reports/recovery/04...` | stored | none | No CIs, 3 seeds; "noise below about 0.01" |
| TS3 | Specialist (admitted-only) per-class | `results/mm/TABLES.md` Table 5 | stored | none | Selection-bias caveat; no external eval |
| TS4 | Preprocessing parity | `03_FEATURE_LEAKAGE_AND_DATA_VALIDITY.md` | manual | none | |
| TS5 | Protocol deviations and corrections log (MET G list) | MET G | manual | none | Includes 10-seed header error, -0.110 vs -0.083, age 0.01 vs 0.02 |

## Figures
| ID | Content | Source | Needs new computation? | Risks / honest-presentation rules |
|---|---|---|---|---|
| F1 | Study design schematic: source, target dev/confirm, calibration draws, evaluated rules, exposure labels | manual | none | Mark every cohort "exposed" |
| F2 | Model/pipeline diagram (frozen encoder, MLP, decision rules) | `RESEARCH_PROTOCOL_OALD.md` | none | Do not draw OALD as "proposed" |
| F3 | In-domain vs zero-shot macro-F1 by model, per-seed points plus mean | `04_RESULTS_TABLES.md` Table S1 (per-seed values) | none | Show seed spread, not only the narrow MIMIC CI |
| F4 | Macro-F1 vs calibration size n (100..10000), methods overlaid, both directions, with bootstrap bands | `RESULTS_TABLES.md`; forward `eval_output.json`, `eval_phase3_exploratory_output.json` | none if JSON has per-n values | Bands are conditional on trained encoders; say so; forward original-run and Phase 3 values differ, use Phase 3 (equalised) |
| F5 | Gap decomposition (threshold-recoverable / ranking residual / cut-mismatch) for the concat model | `RANKING_THRESHOLD_DIAGNOSTICS.md` | none | Upper bounds using labels; one model family, 3 seeds |
| F6 | Pareto: macro-F1 vs High+Critical recall, with false-escalation annotation, both directions, with CI bands | Phase 6A JSON (`phase6a_out_{reverse,forward}.json`) and `CALIBRATION_FEASIBILITY.md` section 3 | none, but **the JSON and script are in the session scratchpad, not the repo** | Copy them into `experiments/` with authorization first; mark "descriptive, not a calibrated procedure, no R_min justified"; do not plot a recommended point |
| F7 | Critical cases per calibration sample vs n, and draw-to-draw SD of held-out High+Critical recall vs n | `CALIBRATION_FEASIBILITY.md` sections 2 and 4 | none (same JSON) | Reverse direction only for Critical scarcity; show 30 draws share a pool |
| F8 | Confusion matrices (MC-MED test and MIMIC) for concat and the augmentation model | `04_RESULTS_TABLES.md` | none | Mean over seeds; raw counts, not rates only |
| F9 | Ranking (c-index) vs threshold performance: scatter or paired bars before/after prevalence cuts, both directions | `RESULTS_TABLES.md` (c-index); `RANKING_THRESHOLD_DIAGNOSTICS.md` | none | c-index unchanged by cutpoints is an identity; do not present as a finding on its own |
| F10 | Outcome supervision: admission AUROC and triage macro-F1, `ord` vs `ord_out`, forward | `EXPERIMENT_RESULTS.md` H3 | none | Forward only; reverse not isolable |

## Figures and tables that must NOT be produced from existing evidence
- Any reliability/coverage plot implying a guarantee for recall floors (Phase 6A shows it is not met).
- Any "improvement over baseline" bar chart for OALD.
- Any ROC/operating-point figure computed on the MIMIC sealed test or the MC-MED test split for new analyses.
- Any chart pooling the 5-class TriageSafe numbers with the four-class numbers.

## Reproducibility checklist before building figures
1. Save Phase 6A script and JSON into `experiments/` (needs authorization; currently scratchpad only, MET G18).
2. Record the SHA-256 of every input artifact used per figure.
3. Confirm no figure script opens the MIMIC test split or the MC-MED forward `test` keys.
4. Check per-n forward JSON fields before promising F4/T7 cells.
5. Decide whether `results/`, `experiments/` and `data/` artifacts should be committed or archived (nothing is committed; those paths are git-ignored or untracked).
