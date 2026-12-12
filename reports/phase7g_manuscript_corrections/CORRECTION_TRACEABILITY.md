# Phase 7G: correction traceability

Every edit in `MEDiTRIAGEAI_MANUSCRIPT_PHASE7G.md`, its location, source and verification result. 'Numeric tokens added/removed' is an automatic comparison of numbers appearing in the new versus the old wording of that edit; every added number was an existing manuscript or source value (verified in the Verification column), a section or limitation index, or a table row label.

| Edit | Location | Source | Verification | Numeric tokens added | Numeric tokens removed |
|---|---|---|---|---|---|
| H0 | Header banner | Phase 7G instruction | Text only; no number involved. | 1.2, 4 | 3 |
| M1-a | Abstract, Results (recall-floor sentence) | Table 5 (reverse columns); Phase 6A output JSON; `reports/phase6a_safety_calibration/PHASE6A_FINAL_DECISION.md` item 2; Section 5.5 | Numbers 0.013/0.04/0.09 and 0.27/0.39/0.57 unchanged; they match Table 5 reverse rows (checked programmatically in 7F: 0 mismatches). 'Six seeds' matches Section 5.5 and the Phase 6A script SEEDS. | - | - |
| M1-b | Section 5.5 (end of first paragraph) | Section 5.5 item (iii); Phase 6A script (population Pareto on development half) | Text only; no new number. | 5 | - |
| M1-c | Section 5.5 (R grid) | Table 5 row labels; `PHASE6A_FINAL_DECISION.md` items 2 and 3 | R values match Table 5 row labels. 'Described for 0.7, 0.8, 0.9' matches Section 8 text (CP counts 9, 14, 29) and the Phase 6A decision note (R=0.7 to 0.9). | 0.5, 0.6, 0.95, 5, 8 | - |
| M1-d | Table 5 caption | Section 5.5 | Text only. | - | - |
| M1-e | Section 8, trade-off heading line | Section 5.5 | Text only. | - | - |
| M1-f | Section 8, paragraph after Table 5 (first sentence) | Table 5 | Text only; numbers unchanged. | - | - |
| M1-g | Section 8, paragraph after Table 5 (last sentences) | Section 5.5; Table 5 caption | Text only. | - | - |
| M1-h | Section 8, Critical-recall settings | Phase 6A output JSON | Numbers unchanged (0.209, 0.377 as in 7D and 7F). | - | - |
| M1-i | Section 9, item (v) | Section 8; Table 5 | Text only; no new number. | 5, 8 | - |
| M1-j | Section 11, Conclusion (also M-4) | Section 8; Phase 6A `DATA_AND_PARTITION_AUDIT.md` line 34 | 0.82% matches Section 3.1 and Phase 6A CALIBRATION_FEASIBILITY (reverse: Critical is 0.82%). | 0.82% | - |
| M1-k | Section 10, Limitations (new items 17 and 18) | Section 5.3, 5.5; `reports/oald_48h/POST_AUDIT_AND_CONCLUSION.md` heading (post-hoc diagnostic outside the frozen protocol) | Text only; no new number. | 11, 17, 18, 4, 5, 5.3, 8, 9 | - |
| M2-a | Abstract, Conclusions | Section 6.3; Section 7; `reports/oald_48h/phase5c_reverse_transfer/RESULTS_TABLES.md` (0.615, 0.413, 0.484); 7F audit 3b | Figures 58% and ~35% unchanged. Arithmetic re-checked: (0.484-0.413)/(0.615-0.413) = 0.071/0.202 = 35.1%. Forward shares 0.109/0.189 = 57.7%. | - | - |
| M2-b | Section 6.3 (last sentence of first block) | Section 7 | Text only. | 7 | - |
| M2-c | Section 7, reverse paragraph (end) | Section 6.2 (0.559 to 0.370; prevalence 0.85% versus 5.7%); `RESULTS_TABLES.md` (0.615) | 0.559 and 0.615 appear in 7D (Table 1, Section 7). Class-mix difference between MC-MED and MIMIC is in Section 6.2. | 0.559, 0.615, 1, 35%, 58% | - |
| M2-d | Section 7 (ranking limitation sentence; also m8) | Table 4; Table 1 | 0.481 forward prevalence rule; 0.559 concatenation in-domain; unchanged. | 0.615 | - |
| M2-e | Section 9, item (iii) | Section 7 | Figures unchanged. | - | - |
| M2-f | Section 11, Conclusion | Section 7 | Figures unchanged. | - | - |
| M3-a | Section 6.6, H2 | Reverse: `reports/oald_48h/phase5c_reverse_transfer/PHASE5C_REPORT.md` lines 23, 24, 28 and `RESULTS_TABLES.md` lines 7, 33, 36. Forward: `POST_AUDIT_AND_CONCLUSION.md` Phase 3 table; Table 4 | VERIFIED against Phase 5C before editing: n=1000 rows fixed 0.413 [0.408,0.418]; ce_uw temp+bias 0.418 [0.409,0.427]; ord_out OALD 0.403 [0.392,0.412]. Forward values equal Table 4 (0.372; 0.333/0.342; 0.361). Wording says 'did not outperform' (point estimates), not a significance claim; the OALD and fixed-threshold intervals overlap. | 0.333, 0.342, 0.361, 0.372, 0.403, 0.413, 0.418 | - |
| M3-b | Section 6.4, paired differences (last sentence) | Phase 5C `RESULTS_TABLES.md` lines 33, 36 | Verified as for M3-a. | 0.418 | - |
| M4-a | Abstract, Conclusions | `reports/phase6a_safety_calibration/DATA_AND_PARTITION_AUDIT.md` lines 34 and 41; `CALIBRATION_FEASIBILITY.md` lines 15 and 24; `PHASE6A_FINAL_DECISION.md` item 4 | 0.82% and 5.7% match Section 3 and Phase 6A. 'At n=100: 37% zero-Critical (MC-MED); min 2 Critical (MIMIC)' verified in DATA_AND_PARTITION_AUDIT lines 34 and 41. No new statistic added. | 0.82%, 5.7% | - |
| M4-b | Section 8, Critical-case scarcity (last sentences) | `DATA_AND_PARTITION_AUDIT.md` line 41 ('all 4 classes are present at every n (n=100: min 2 Critical)'); `CALIBRATION_FEASIBILITY.md` lines 15 and 24 (reverse target Critical 0.82%, forward 5.7%) | Direction/target mapping re-read in Sections 5.3 and 5.4 (calibration samples are drawn from the target development half). No new number. | 0.82% | - |
| M4-c | Section 10, Limitation 7 | Phase 6A DATA_AND_PARTITION_AUDIT line 41 | No new number; 'at least 2' already in 7D Section 8. | 100, 2, 5.7% | - |
| m1 | Section 7, Degradation paragraph | Sections 3 and 5 | Text only. | - | - |
| m2-a | Abstract, Results | `reports/oald_48h` PROTOCOL_FROZEN.md and Phase 5B/5C reports; 7F search found no external registry entry | Text only. | - | - |
| m2-b | Section 5.1 | As m2-a | Text only. The registry statement is limited to what 7F searched (project records). | - | - |
| m2-c | Section 5.4 | As m2-a | Text only. | - | - |
| m2-d | Section 6.4, paired differences | As m2-a | Text only. | - | - |
| m2-e | Section 6.4, statistical status | As m2-a | Text only. | - | - |
| m2-f | Section 6.6 | As m2-a | Text only. | - | - |
| m2-g | Section 10, Limitation 3 | As m2-a | Text only. | - | - |
| m3 | Section 6.2, calibration | `reports/transfer_mimic/agefree_v1/04_RESULTS_TABLES.md` Table B1 ECE column (lines 24 to 29) | VERIFIED: fusion-model ECE values are 0.098, 0.085, 0.092, 0.069, 0.095, 0.071; range 0.069 to 0.098. The in-domain '0.03 to 0.04' was not re-verified (carried from 7B). | 0.069 | 0.085 |
| m4 | Abstract, Results | Forward n=100: `POST_AUDIT_AND_CONCLUSION.md` line 29 (ce_uw 0.468). Reverse n=100: Phase 5C `RESULTS_TABLES.md` line 14 (ce_uw prev 0.475) | VERIFIED: 0.468 (forward ce_uw, n=100) and 0.475 (reverse ce_uw, n=100). Both already appear in Section 6.4 of 7D. | 0.468, 0.475 | - |
| m6-a | Abstract, Methods | `POST_AUDIT_AND_CONCLUSION.md` heading; Section 5.3 | Text only. | - | - |
| m6-b | Section 5.3 (last sentence) | As m6-a | Text only. | - | - |
| m6-c | Table 4, forward block header | As m6-a | Text only. | - | 3 |
| m6-d | Section 6.4, note below Table 4 | As m6-a | Text only. | - | 3 |
| m7 | Section 8, 'Why no recall floor is recommended' (last sentence) | `reports/phase6a_safety_calibration/PHASE6A_FINAL_DECISION.md` items 1 and 6 | Decision doc item 1 (no justified constraint) and item 6 (repo `triagesafe/crc.py` implements CRC for under-triage). The existence of `crc.py` was recorded in Phase 6A; not re-opened in 7G. | - | - |
| m10 | Section 9, item (i) | Section 6.1 | Text only; matches 6.1 statement. | 6.1 | - |
| m11 | Section 6.2, augmentation | `reports/final_research_audit/01_INDEPENDENT_EXPERIMENT_AUDIT.md` line 34 (in-domain effect -0.002, +0.013, -0.008) | VERIFIED: the three in-domain differences are -0.002, +0.013, -0.008. | 0.008, 0.013, 6.1 | - |

## Reverse-direction OALD check (M-3), source Phase 5C
| Quantity (n = 1,000, evaluation half) | Manuscript | Source |
|---|---|---|
| Fixed source thresholds (`ce_uw`) | 0.413 [0.408, 0.418] | `RESULTS_TABLES.md` line 7; `PHASE5C_REPORT.md` line 23 |
| Temperature + bias (`ce_uw`) | 0.418 [0.409, 0.427] | `RESULTS_TABLES.md` line 33; `PHASE5C_REPORT.md` line 24 |
| OALD (`ord_out`) | 0.403 [0.392, 0.412] | `RESULTS_TABLES.md` line 36; `PHASE5C_REPORT.md` line 28 |
| Prevalence-matched, n = 100 / 1,000 (`ce_uw`) | 0.475 / 0.484 | `RESULTS_TABLES.md` lines 14 and 34 |

## Numbers in the "added" column that are not index labels
0.403, 0.413, 0.418, 0.333, 0.342, 0.361, 0.372 (M3-a, M3-b: existing Table 4 values); 0.559, 0.615 (M2-c, M2-d: existing Table 1 / Section 7 values); 0.82% and 5.7% (M4: Section 3 prevalences); 0.468, 0.475 (m4: Section 6.4 n = 100 values, verified in sources); 0.5, 0.6, 0.95 (M1-c: Table 5 row labels); 0.069 (m3: Table B1); 0.008, 0.013 (m11: in-domain augmentation differences, 01_INDEPENDENT_EXPERIMENT_AUDIT line 34). No new metric, interval or percentage was computed. The "58%" and "35%" in M2-c are existing values.
