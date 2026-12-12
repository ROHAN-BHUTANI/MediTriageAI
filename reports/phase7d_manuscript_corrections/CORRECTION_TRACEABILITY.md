# Phase 7D: Correction traceability

Every number introduced or restated by a correction, with its source and how it was checked this phase. Paths relative to the repo root unless marked scratchpad. "Re-read" = opened this phase and the value matched. P6A = Phase 6A script `phase6a_analysis.py` and outputs `phase6a_out_reverse.json`, `phase6a_out_forward.json` in the session scratchpad (outside the repo; read-only; they use saved scores and development-half data only).

| Number in corrected text | Meaning | Source and location | Check |
|---|---|---|---|
| 0.083 [0.080, 0.086] | Forward n=1000: prevalence cutpoints minus OALD, `ord_out` scores (advantage; source sign −0.083) | `reports/oald_48h/POST_AUDIT_AND_CONCLUSION.md` Phase 3, "Paired (n=1000, ord_out scores)" line | Re-read |
| 0.120 (no CI) | Forward temperature+bias vs prevalence (source sign −0.120); also 0.481 − 0.361 | same line; Phase 3 table rows (0.361, 0.481) | Re-read; arithmetic 0.481 − 0.361 = 0.120 |
| 0.081 [0.073, 0.087] | Reverse n=1000 preregistered primary, `ce_uw` prevalence minus `ord_out` OALD | `reports/oald_48h/phase5c_reverse_transfer/RESULTS_TABLES.md` line 75; `PHASE5C_REPORT.md` line 17 | Re-read (two files) |
| 0.079 [0.071, 0.087] | Reverse n=1000, `ord_out` prevalence minus OALD (same scores) | `RESULTS_TABLES.md` line 75 | Re-read |
| 0.066 [0.059, 0.072] | Reverse n=1000, `ce_uw` prevalence minus temperature+bias | `RESULTS_TABLES.md` line 75 | Re-read; table values 0.484 − 0.418 = 0.066 |
| 0.110 superseded | Original forward gap | POST lines 17 to 18 (original −0.110, corrected interpretation) | Re-read |
| 0.413, 0.484 | Reverse `ce_uw` unadapted (n=0) and prevalence n=1000 macro-F1 | `RESULTS_TABLES.md` line 7 (n=0 fixed 0.413 [0.408,0.418]); line 34 (0.484) | Re-read |
| 0.615 | `ce_uw` mean source-validation macro-F1 on MIMIC | `RESULTS_TABLES.md` line 82 (0.6149007919733551); `results.json` line 1987; `PHASE5C_REPORT.md` line 33 | Re-read (three files) |
| 0.071 / 0.202 ≈ 35% | Crude reverse ratio | derived: 0.484 − 0.413 = 0.071; 0.615 − 0.413 = 0.202; 0.071 / 0.202 = 0.351 | Recomputed |
| 58% / 33% / 9% (0.109 / 0.063 / 0.017 of 0.189) | Forward label-using decomposition, concatenation | `reports/oald_48h/RANKING_THRESHOLD_DIAGNOSTICS.md` (table row concat 0.559 / 0.370; shares) | Re-read lines 19 to 27; arithmetic 0.109/0.189 = 57.7%, 0.063/0.189 = 33.3%, 0.017/0.189 = 9.0% |
| 0.475 (n=100) reverse, 0.468 (n=100) forward | Prevalence macro-F1 at n=100 | 5C-RT n=100 table; POST Phase 3 table | Carried from Phase 7B traceability; not re-opened this phase |
| 0.485 vs 0.481 (forward); 0.486 vs 0.484 (reverse) | Prevalence-matched macro-F1: Table 5 vs Table 4 | CF lines 46 and 58; 5C-RT line 34; POST line 29 | Re-read |
| 6 seeds, [0,1,2,5,6,7], both directions (Experiment D) | Seed list | P6A script line 10; `reports/phase6a_safety_calibration/PHASE6A_FEASIBILITY_REPORT.md` line 15; CF lines 3, 35, 68, 113 | Re-read |
| Forward Experiment B: 10 seeds | | `DATA_AND_PARTITION_AUDIT.md` line 40; POST line 21 | Re-read |
| Table 5 on dev; in-sample | | P6A script lines 43 to 44 and 71; CF line 34 ("population view on dev") | Re-read |
| 0.244 (reverse), 0.411 (forward) Critical recall, n=1000, `ce_uw` prevalence | Held-out dev remainder, 6 seeds x 30 draws | P6A outputs: `agg['ce_uw|1000|prev']['crit_recall']` | Read (scratchpad JSON; not in repo). CF line 98 text quotes 0.24 for reverse |
| 0.209 (reverse), 0.377 (forward) | Full-dev-half population curves | P6A outputs `pareto['ce_uw|prev_full_dev']['point']['crit_recall']` (also at R=0.7, 0.9) | Read; CF line 65 quotes 0.21 and 0.38 |
| 0.284 (reverse), 0.39 (forward) | Table 4 evaluation-half Critical recall, n=1000 `ce_uw` prevalence | 5C-RT line 34; POST line 29 | Re-read |
| 0.7 Critical cases, 40% zero (10 draws) vs 1.0, 37% (30 draws) at n=100 | | `PHASE5C_REPORT.md` lines 40 to 42; CF section 2 table; `DATA_AND_PARTITION_AUDIT.md` line 34 | Re-read |
| 0.348 to 0.369; 0.370 to 0.393; 0.400 to 0.415 (about 0.02; 0.015 to 0.023) | Reweighting to MC-MED prevalence | `reports/final_research_audit/01_INDEPENDENT_EXPERIMENT_AUDIT.md` line 39 | Re-read; differences 0.021, 0.023, 0.015 |
| 0.09 to 0.19 | Zero-shot loss range across eight architectures | Manuscript Table 3 (from `reports/transfer_mimic/agefree_v1/04_RESULTS_TABLES.md` B1/C1) | Checked against Table 3 rows (−0.093 to −0.188) |
| 106,293 / 61,027 | Local MC-MED file counts | Phase 7B conflict register (count made then); `reports/recovery/02_DATASET_FEASIBILITY.md` | Carried; not repeated this phase |

## Numbers not changed in this phase
All other manuscript numbers are unchanged and keep their Phase 7B traceability (`reports/phase7b_manuscript/MANUSCRIPT_EVIDENCE_TRACEABILITY.md`). They were not re-derived in Phase 7D.
