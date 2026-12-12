# Phase 7B: Manuscript evidence traceability

Every important number in `MEDiTRIAGEAI_MANUSCRIPT_DRAFT.md` with its original report and table location. Paths are relative to the repo root. **Type:** R = directly reported in the source; D = derived (arithmetic on stored aggregates, stated); L = counted/read from a local aggregate this phase. "CI" = interval exists in source. Abbreviations: A1/B1/P1/P2/A2/S1 = tables in `reports/transfer_mimic/agefree_v1/04_RESULTS_TABLES.md`; T1/T2/T3 = tables in `results/mm/TABLES.md`; 5C = `reports/oald_48h/phase5c_reverse_transfer/`; EXP = `reports/oald_48h/EXPERIMENT_RESULTS.md`; POST = `reports/oald_48h/POST_AUDIT_AND_CONCLUSION.md`; RTD = `reports/oald_48h/RANKING_THRESHOLD_DIAGNOSTICS.md`; CF = `reports/phase6a_safety_calibration/CALIBRATION_FEASIBILITY.md`.

## Datasets (Section 3)
| Manuscript value | Type | Source and location |
|---|---|---|
| MC-MED release: 118,385 visits; 70,545 patients | R (public page) | PhysioNet MC-MED v1.0.0 page, read 2026-12-10 |
| Local MC-MED file: 106,293 rows; 61,027 MRN | L | `data/mc_med/visits.csv` row/MRN count this phase; matches `reports/recovery/02_DATASET_FEASIBILITY.md` |
| 105,834 used; 459 dropped; 60,837 patients | R | `data/mm_mcmed/meta.json` (`n_used`, `dropped_missing_esi`); `PHASE5B_REVERSE_TRANSFER_FEASIBILITY.md` item 2/risk list |
| Class counts 10,344 / 70,068 / 24,554 / 868 | R | `reports/recovery/02_DATASET_FEASIBILITY.md` table row MC-MED |
| Prevalence 0.098/0.662/0.232/0.008 | D | counts above divided by 105,834 |
| Test split prevalence 0.100/0.655/0.236/0.0085; Critical n=136 | R | `04_RESULTS_TABLES.md` Dataset comparison; A1 header |
| Splits 73,965/15,902/15,967; 42,585/9,126/9,126 patients | R | `reports/recovery/04_FINAL_RESULTS_AND_ASSESSMENT.md`; `PHASE5B...` item 2 |
| MIMIC release about 425,000 stays; published 5 Jan 2023 | R (public page) | PhysioNet MIMIC-IV-ED v2.2 page, read 2026-12-10 |
| MIMIC local 418,084 = 292,652 + 62,711 + 62,721 | R | `PHASE5B...` item 1; `MIMIC_TEST_EXPOSURE_AUDIT.md` s6 |
| 355,363 stays; 171,084 patients; 58,662 multi-stay | R | `results/mm_agefree/mimic_exclusion_report.json` |
| MIMIC class counts 25,161/191,298/118,494/20,410 | R | same |
| Missingness MC-MED / MIMIC | R | `04_RESULTS_TABLES.md` Dataset comparison; `mimic_exclusion_report.json` |
| EMS 19.9% / 36.2%; vocabulary 10,077 / 50,772; overlap 92.5% / 20.5% | R | `04_RESULTS_TABLES.md` Dataset comparison |
| ESI 1-2 share 24% vs 39% | R | `reports/final_research_audit/03_FEATURE_LEAKAGE_AND_DATA_VALIDITY.md` |
| Admission 40.7% / 39.0% | R | `reports/oald_48h/OUTCOME_HARMONIZATION_REPORT.md` |
| MIMIC test scored by ≥14 models | R | `MIMIC_TEST_EXPOSURE_AUDIT.md` s1 |
| Dev/confirm sizes forward 178,702 / 176,661 stays; 85,694 patients | R | `EXP` setup line; `PHASE6A DATA_AND_PARTITION_AUDIT.md` s3 |
| Reverse dev 30,160 patients / 52,838 stays; confirm 30,677 / 52,996; 436 Critical | R | `5C/results.json` `config`; `PHASE5C_REPORT.md` |

## Methods details (Sections 4-5)
| Claim | Source |
|---|---|
| Hidden 256, dropout 0.2, tower/gate/concat structure, specialist head | `scripts/mm/mm_lib.py` class `Net` |
| AdamW lr 2e-3, wd 1e-4, batch 512, ≤30 epochs, patience 5, class-weighted CE, val macro-F1 selection, augmentation (vital drop prob U(0,0.5); text drop 0.1) | `scripts/mm/mm_lib.py` `train_net` |
| MiniLM, max length 32, mean pool, L2 | `reports/final_research_audit/03...` preprocessing parity table |
| OALD formulation, comparators, protocol | `reports/oald_48h/RESEARCH_PROTOCOL_OALD.md` |
| Bootstrap 1,000 (transfer) / 200 (adaptation); patient-grouped | `02_METRIC_AND_BOOTSTRAP_VERIFICATION.md` s3; `RESEARCH_PROTOCOL_OALD.md`; `5C/PROTOCOL_FROZEN.md` |
| Six seeds (0,1,2,5,6,7), 10 draws, sizes | `5C/results.json` `config`; `rev_eval.py:13`; `PROTOCOL_FROZEN.md` Addenda A, B |
| Reverse runs hit the 15-epoch cap | `PROTOCOL_FROZEN.md` line 32 (observed compute) |
| Phase 6A design (30 draws, R grid, Clopper-Pearson) | `CF` s1 |
| 72/72 recomputation, re-inference exact | `02_METRIC_AND_BOOTSTRAP_VERIFICATION.md` s2 |

## Results: within-hospital (Section 6.1)
| Value | Type/CI | Source |
|---|---|---|
| Age-free macro-F1, crit recall, severe UT for 8 models with CIs (Table 1) | R, CI | A1 |
| Per-class P/R (Table 2) | R, no CI | P2 |
| Concat − text +0.073 [0.054,0.092]; − vitals +0.171 [0.156,0.187]; all seeds higher | R, CI | `01_INDEPENDENT_EXPERIMENT_AUDIT.md` A5 |
| With-age +0.074 [0.053,0.095]; +0.127 [0.112,0.144] | R, CI | T2 rows `concat_mt - text_mt`, `concat_mt - struct_mt` |
| Plain gate − concat −0.002 [−0.010,0.006]; ind+aug pair +0.013 [0.005,0.021] | R, CI | `01_INDEPENDENT...` A5 |
| LightGBM 0.555; candidate − LightGBM +0.007 [−0.004,0.019] | R, CI | T1, T2 |
| Multi-task urgency +0.001 [−0.009,0.012] | R, CI | `recovery/04` multi- vs single-task; T2 `concat_mt - concat_st_urg` |
| Critical sd up to 0.09 (with-age) | R | T1 (0.092 for gated+aug; 0.090 vitals) |
| Confusion row for Critical (0/15/61/60) | R, no CI | `04_RESULTS_TABLES.md` "Gated + ind. + aug., MC-MED test" |
| High recall 0.37–0.53; FE 0.09–0.16 (MC-MED age-free); concat 0.461/0.086; gated+ind+aug 0.515/0.115 | **D**, no CI | `results/mm_agefree/summary_agefree.json` `archs.*.af_mcmed.confusion_mean` (script in session scratchpad `p7_derive.py`); HC recall equals 1−UT (matched to 3 decimals for all 24 cells) |
| Robustness cells (0.439, 0.485, 0.47–0.48, 0.41 vs 0.433, 0.50 vs 0.376/0.433) | R, no CI | `recovery/04` robustness table |

## Results: zero-shot transfer (Section 6.2–6.3)
| Value | Type/CI | Source |
|---|---|---|
| MIMIC macro-F1, CIs, differences, crit recall, UT (Table 3) | R, CI | B1; C1 and B2 of `04_RESULTS_TABLES.md` |
| Crit precision 0.43–0.66; prevalence 0.85% vs 5.7% | R | B1; `01_INDEPENDENT...` overclaim 4 |
| HC recall 0.23–0.35; FE 0.055–0.104 (MIMIC) | **D**, no CI | `summary_agefree.json` `af_mimic.confusion_mean`; concat 0.253, gated+aug 0.346 |
| Fusion margin +0.073 → +0.022 [0.021,0.024] | R, CI (test-sample only) | `01_INDEPENDENT...` A5 |
| Augmentation +0.018–0.021 external, 3/3 seeds | R | `01_INDEPENDENT...` A5 |
| Seed sd 0.004–0.015 | R | `05_FINAL_INTERPRETATION_AND_LIMITATIONS.md`; `01...` |
| AUROC 0.814→0.748 (concat); ECE 0.085–0.098 vs 0.03–0.04 | R | `01_INDEPENDENT...` A5; A1/B1 |
| Reweighting recovers ~0.02 (0.370→0.393) | R | `01_INDEPENDENT...` A5 last row |
| Decomposition 0.189 = 0.109 + 0.063 + 0.017; c-index 0.814→0.739; prevalence 0.477 vs oracle 0.479; argmax crit recall 0.063, UT 0.747; oracle 0.326/0.414 | R (label-using upper bounds; 3 seeds) | RTD Results |

## Results: adaptation (Section 6.4–6.6)
| Value | Type/CI | Source |
|---|---|---|
| Reverse n=1000 table (macro-F1 with CI; HC recall, crit recall, UT, FE) | R, CI for macro-F1 | `5C/RESULTS_TABLES.md` "n = 1000" |
| Reverse macro-F1 across n (0.475…0.490; OALD 0.404…0.393; tempbias 0.420…0.410) | R | `5C/RESULTS_TABLES.md` n=100…10000 |
| Primary +0.081 [+0.073,+0.087]; +0.071 to +0.097 | R, CI | `5C/RESULTS_TABLES.md` paired section; `PHASE5C_REPORT.md` |
| prev − tempbias +0.066 [0.059,0.072]; mf1 − prev −0.040 [−0.046,−0.033] | R, CI | same, n=1000 |
| Forward Phase 3 table (0.333/0.342; 0.361; 0.481; 0.455; 0.479/0.453; 0.372; CR/UT/FE) | R, no CI | POST Phase 3 table |
| Forward 0.468 (n=100), 0.481 (1,000), 0.481 (10,000) | R | POST Phase 3 table |
| OALD − prev (ord_out) −0.083 [−0.086,−0.080]; mf1 − prev −0.002 | R, CI for first | POST Phase 3 paired line |
| Original gap −0.110 [−0.113,−0.106] and defects | R | EXP headline; POST Phase 2 |
| 0.481 − 0.361 = 0.120 | **D**, no CI | POST Phase 3 table |
| Forward HC recall ≈ 0.62 (prev ce_uw), ≈ 0.41 (OALD) | **D**, no CI | 1 − stored UT 0.38 / 0.59 (two-decimal values) |
| Admission AUROC 0.702→0.756; AUPRC 0.584→0.651; macro-F1 −0.004 to −0.010; c-index 0.744→0.734; 0.455 vs 0.472; zero-shot +0.002 | R | EXP H3; POST Phase 4 item 3 |
| Encoders c-index 0.7925 vs 0.7952; val macro-F1 0.595 vs 0.615 | R | `PHASE5C_REPORT.md`; `5C/RESULTS_TABLES.md` last line |
| ECE 0.017 (forward n=1000); 0.008–0.035 (reverse) | R | EXP; `PHASE5C_REPORT.md` |
| Forward zero-shot table (0.388/0.333/0.340/0.342; AUROC; c-index) | R | EXP zero-shot table |
| Reverse OALD severe UT 0.67; forward 0.59 vs 0.38; crit recall 0.09 vs 0.39 / 0.14 vs 0.28 | R | Table 4 rows (reverse n=1000; forward Phase 3) |

## Results: safety (Section 8)
| Value | Type/CI | Source |
|---|---|---|
| Table 5 (reverse and forward Pareto with CIs, FE, PPV) | R, CI for macro-F1 | CF s3 |
| Cost 0.013/0.04/0.09 (reverse), 0.003/0.027/0.085 (forward) | D from Table 5 / R in CF text | CF s3 "Reading the Pareto" |
| 27% to 47% escalation at floors 0.7 to 0.8 | R | CF s3 last bullet |
| Fixed thresholds 0.411 @0.62 (reverse), 0.21 recall (forward) | R | CF s3 |
| Critical cases per sample (1.0/3.4/9.0/27.0; 37%, 3% zero) | R | CF s2 (30 draws); 5C table is 10 draws (0.7/3.2/10.4/28.9; 40%, 10%) |
| 9/14/29 cases | R (arithmetic) | CF s1; `PHASE6A_FINAL_DECISION.md` |
| Draw SD ranges; satisfaction 16–61%, 91–93%, 68–97%, 83–100%; cp0.8 n=100 0.324, FE 0.69; infeasible 77% | R | CF s4 findings 1,3,4 and table |
| Stays per patient 1.75 / 2.09; 0.688 vs 0.695 check | R | CF s4 finding 2 |
| Critical recall unchanged under HC floor (0.24 reverse n=1000; 0.21/0.38 curves) | R | CF s3, s4 finding 6 |

## Limitations (Section 10)
Each item traces to: exposure — `MIMIC_TEST_EXPOSURE_AUDIT.md`, `PHASE5B...`, `PHASE5C_REPORT.md`; label noise — `03_FEATURE_LEAKAGE...`, `SAFETY_METRIC_AUDIT.md`; outcomes — `OUTCOME_HARMONIZATION_REPORT.md`; seeds and CI scope — `5C/PROTOCOL_FROZEN.md`, `POST` Phase 2; sampling unit — CF; reproducibility — `git status` (untracked), `PHASE6A` appendix.

## Numbers deliberately not used
Anything from `docs/PAPER_RESULTS_DRAFT.md`, `.planning/PROJECT.md`, DGX historical numbers, and TriageSafe five-class numbers (`results/triagesafe/SUMMARY_final.md`).
