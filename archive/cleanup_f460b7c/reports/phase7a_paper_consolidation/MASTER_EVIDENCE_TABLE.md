# Phase 7A: Master evidence table

Date 2026-12-10. Branch `training-pipeline`. Read-only consolidation: no training, no new model evaluation, no sealed or exposed partition touched. Every number below is copied from an existing report or aggregate JSON (path given), or is marked **DERIVED-7A** (arithmetic on stored aggregate confusion matrices, method stated). A blank or "n/a" means the metric is not in the evidence base; I did not fill it.

**Status legend.** CONF = designed as confirmatory (none qualify, see section A6). EXPL = exploratory (all cross-hospital results). DEV = computed on a development partition. EXPOSED = partition previously used or scored by earlier work. VERIFIED = re-computed independently in an earlier audit (`reports/final_research_audit/01,02`).

## A. Dataset evidence

### A1. MC-MED (Stanford ED, 2020-22; PhysioNet, credentialed, local only)
| Item | Value | Source |
|---|---|---|
| Raw rows locally | 106,293 visits, 61,027 patients | `reports/recovery/02_DATASET_FEASIBILITY.md` |
| Used (ESI present) | 105,834 visits; 459 dropped for missing ESI; 60,837 patients | `data/mm_mcmed/meta.json`; `reports/oald_48h/PHASE5B_REVERSE_TRANSFER_FEASIBILITY.md` |
| Dataset paper size | 118,385 adult visits (Kansal et al., Sci Data 2025, as cited in project docs) | `docs/GAP_ANALYSIS.md`; **UNRECONCILED vs 106,293, see G8** |
| Split (patient-grouped by MRN, seed 20261201) | train / val / test = 73,965 / 15,902 / 15,967 visits; 42,585 / 9,126 / 9,126 patients; overlap 0 (recomputed) | `reports/recovery/04...`; `reports/final_research_audit/01...` |
| Class counts, all used visits | Low 10,344 / Medium 70,068 / High 24,554 / Critical 868 (Critical 0.82%) | `reports/recovery/02...` |
| Test class counts | Low 1,600 / Medium 10,460 / High 3,771 / Critical 136 | `reports/transfer_mimic/agefree_v1/04_RESULTS_TABLES.md` |
| Natural vital missingness | temp 8.1%; HR/RR/SpO2 about 0.1-0.2%; SBP/DBP about 0.4% | same, Dataset comparison |
| Admission outcome | admit rate 40.7% (Observation counted as admit; strict Inpatient+ICU 26.9%); ICU 2.1%; death 0.64% | `reports/oald_48h/OUTCOME_HARMONIZATION_REPORT.md` |

### A2. MIMIC-IV-ED (BIDMC; PhysioNet, credentialed, local only)
| Item | Value | Source |
|---|---|---|
| Total stays | 418,084 = train 292,652 + val 62,711 + test 62,721 | `reports/oald_48h/PHASE5B...`; `MIMIC_TEST_EXPOSURE_AUDIT.md` |
| Used in all age-free and OALD work | train+val only: 355,363 stays, 171,084 patients (58,662 with more than one stay). Test partition excluded by code (verified by code reading, not by access logs) | `results/mm_agefree/mimic_exclusion_report.json`; exposure audit section 5 |
| Class counts (train+val) | Low 25,161 / Medium 191,298 / High 118,494 / Critical 20,410 (Critical 5.7%) | same |
| Exclusions | 0 invalid ESI, 0 empty complaints, 0 duplicate stay ids in this cohort; the project's earlier builder had already removed stays without ESI or complaint | `reports/transfer_mimic/agefree_v1/05...` |
| Vital missingness | temp 4.1%; HR 2.5%; RR 3.3%; SpO2 3.3%; SBP 2.8%; DBP 3.1% | `mimic_exclusion_report.json` |
| Patient-level split | build: `StratifiedGroupKFold` grouped by `subject_id`, train/val/test overlap 0 | exposure audit section 6 |
| Admission outcome | admit rate 39.0% of 334,770 evaluable (HOME or ADMITTED); whether ADMITTED includes observation is unverified | `OUTCOME_HARMONIZATION_REPORT.md` |

### A3. Label definition and four-class mapping (both sites)
ESI 1 to Critical (class 3), ESI 2 to High (2), ESI 3 to Medium (1), ESI 4-5 to Low (0). The 5-to-4 merge is the project's choice, not an ESI-handbook category. ESI is nurse-assigned at triage. MIMIC-IV-ED documentation calls the field triage acuity "assigned by care provider" and does not name ESI (data dictionary; `NOVELTY_AND_LIMITATIONS.md` row 7). Code identity across sites is not construct identity (`reports/final_research_audit/03...`).
**Severe under-triage** (project term) = true High or Critical predicted Low or Medium; **identical to 1 minus High+Critical recall by construction** (`reports/phase6a_safety_calibration/SAFETY_METRIC_AUDIT.md`). **False escalation** = true Low or Medium predicted High or Critical, over true Low+Medium. These are project-specific definitions, not verified against a primary clinical source.

### A4. Missingness and input compatibility
Inputs (all models in the paper line): frozen multilingual MiniLM embedding of the chief complaint (English only; max length 32), 6 triage vitals (temp C, HR, RR, SpO2, SBP, DBP), sex, EMS-vs-other arrival. Age excluded in all transfer work (MIMIC-IV-ED has none). Temperature F to C in MIMIC. No diagnosis, disposition, outcome or post-triage field enters inputs (`03_FEATURE_LEAKAGE_AND_DATA_VALIDITY.md`). Not at parity: MIMIC vitals were pre-cleaned to plausible ranges by the project's earlier builder, MC-MED raw. Arrival mode carries one binary signal (EMS vs not) because MC-MED training only saw that contrast. Forward direction normalises MIMIC with MC-MED train statistics; the reverse direction uses MIMIC-train statistics (`PHASE5B...` item 5).

### A5. Population and workflow differences
| Item | MC-MED | MIMIC-IV-ED | Source |
|---|---|---|---|
| Prevalence Low/Med/High/Crit | 0.100/0.655/0.236/0.0085 (test) | 0.071/0.538/0.333/0.057 | `04_RESULTS_TABLES.md` |
| High+Critical share | 24% | 39% | `03...` |
| EMS arrival | 19.9% | 36.2% | `04_RESULTS_TABLES.md` |
| Unique normalised complaints | 10,077 | 50,772 | same |
| Exact complaint string seen in MC-MED train | 92.5% of MC-MED test | 20.5% | same |
| P(admit given class) Low/Med/High/Crit | 0.047/0.365/0.659/0.935 | 0.021/0.285/0.576/0.745 | `OUTCOME_HARMONIZATION_REPORT.md` |
Vital medians and IQRs are similar; the audit withdrew the inference that this makes vital shift unlikely (conditional shift untested).

### A6. Dataset exposure (what can and cannot be called held-out)
| Partition | Status | Evidence |
|---|---|---|
| MC-MED test (15,967) | EXPOSED: scored by all 8 architectures x 3 seeds, diagnostics, in-domain reference | `recovery/04`, Stage-1 |
| MC-MED all 60,837 patients | EXPOSED: earlier reverse-direction shift work (`ts_mcmed_shift.py`, `shift_final.json`) and ALC-FS development | `PHASE5B...` exposure list |
| MC-MED dev / confirm halves (Phase 5C) | EXPL, DEV / EVAL-ONLY but not pristine: confirm half scored by all 5C methods | `PHASE5C_REPORT.md` |
| MIMIC train+val (355,363) | EXPOSED as external evaluation cohort for age-free work and OALD; used as source training in 5C; used by earlier TriageSafe/ALC-FS work | `01_FROZEN_PROTOCOL.md`; `PHASE5B...` |
| MIMIC dev / confirm halves (OALD) | EXPL: confirm half scored by all OALD evaluations | `oald_48h/RESEARCH_PROTOCOL_OALD.md` |
| MIMIC "sealed" test (62,721) | **NOT pristine**: scored by at least 14 models in the TriageSafe line, plus audits. Not used by anything in this paper line | `oald_48h/MIMIC_TEST_EXPOSURE_AUDIT.md` |
| Yale, NHAMCS | no patient IDs; previously used by ALC-FS diagnostics; cannot support patient-clustered confirmation | `PHASE5A...` |
No cohort in the evidence base qualifies as pristine confirmation.

## B. Baseline model evidence (in-domain and zero-shot external; 3 seeds each; age-free retrains for the cross-site tables)

Caution on naming: "Original" = trained with age on MC-MED (24 checkpoints, `results/mm/checkpoints/`); "age-free" = retrained without age (24 checkpoints, `results/mm_agefree/checkpoints/`). Macro-F1 differs by at most 0.02 for text-containing models (corrected from "0.01", see G5) and by 0.045 for vitals-only. These are different checkpoints; the cross-site tables use only age-free.

### B1. MC-MED test, original (with age). Source: `results/mm/TABLES.md` Table 1 and 3. Mean over 3 seeds; CI = patient-grouped bootstrap (1000), seed-averaged, test-sample uncertainty only.
| Model | Macro-F1 [95% CI] | Crit recall [95% CI] | Severe under-triage (mean ± sd) | Per-class P/R (Low, Med, High, Crit) |
|---|---|---|---|---|
| Text only | 0.485 [0.465, 0.508] | 0.130 [0.080, 0.192] | 0.505 ± 0.007 | .45/.55, .76/.75, .49/.48, .47/.13 |
| Vitals only | 0.433 [0.415, 0.450] | 0.324 [0.254, 0.392] | 0.585 ± 0.029 | .27/.17, .72/.83, .54/.38, .32/.32 |
| Concat fusion | 0.559 [0.542, 0.578] | 0.444 [0.372, 0.524] | 0.477 ± 0.016 | .49/.58, .78/.81, .60/.48, .34/.44 |
| Gated (plain, no mask no aug) | 0.564 [0.547, 0.583] | 0.446 [0.372, 0.527] | 0.450 ± 0.029 | per-class not tabulated in `TABLES.md`; see age-free B2 |
| Gated + indicators + augmentation (candidate) | 0.562 [0.545, 0.581] | 0.404 [0.333, 0.486] | 0.477 ± 0.024 | .51/.57, .78/.81, .60/.49, .37/.40 |
| LightGBM text-emb + structured | 0.555 [0.538, 0.574] | 0.348 [0.284, 0.426] | 0.460 ± 0.002 | .49/.59, .79/.80, .59/.51, .34/.35 |
| LightGBM structured only | 0.432 [0.414, 0.449] | 0.294 [0.222, 0.365] | 0.577 ± 0.003 | n/a |
Seeds 3. Other variants (gated + indicators 0.565; gated + aug 0.553; concat + ind + aug 0.568) in `TABLES.md`. Paired differences in Table 2 there: concat vs text +0.074 [0.053, 0.095]; concat vs vitals +0.127 [0.112, 0.144]; candidate vs concat +0.003 [-0.005, 0.012]; candidate vs LightGBM +0.007 [-0.004, 0.019].

### B2. Age-free models, MC-MED test (in-domain) and MIMIC (zero-shot external). Source: `reports/transfer_mimic/agefree_v1/04_RESULTS_TABLES.md` Tables A1, B1, P1, P2. 3 seeds.
| Model | MC-MED macro-F1 [CI] | MC-MED crit recall [CI] | MC-MED sev. UT [CI] | MIMIC macro-F1 [CI] | MIMIC crit recall [CI] | MIMIC sev. UT [CI] |
|---|---|---|---|---|---|---|
| Text only | 0.485 [0.464, 0.508] | 0.137 [0.079, 0.200] | 0.489 [0.473, 0.505] | 0.348 [0.346, 0.350] | 0.053 [0.050, 0.056] | 0.774 [0.772, 0.777] |
| Vitals only | 0.387 [0.369, 0.405] | 0.309 [0.236, 0.388] | 0.590 [0.574, 0.606] | 0.294 [0.292, 0.295] | 0.068 [0.065, 0.072] | 0.713 [0.711, 0.716] |
| Concat fusion | 0.559 [0.539, 0.577] | 0.402 [0.323, 0.486] | 0.506 [0.490, 0.522] | 0.370 [0.368, 0.372] | 0.063 [0.060, 0.066] | 0.747 [0.745, 0.750] |
| Gated (plain) | 0.557 [0.538, 0.574] | 0.426 [0.347, 0.508] | 0.478 [0.462, 0.494] | 0.381 [0.379, 0.383] | 0.070 [0.067, 0.073] | 0.707 [0.704, 0.710] |
| Gated + indicators | 0.550 [0.531, 0.568] | 0.436 [0.349, 0.517] | 0.504 [0.488, 0.521] | 0.379 [0.376, 0.381] | 0.079 [0.076, 0.082] | 0.725 [0.723, 0.728] |
| Gated + augmentation | 0.555 [0.536, 0.571] | 0.412 [0.333, 0.491] | 0.434 [0.418, 0.450] | 0.400 [0.398, 0.402] | 0.081 [0.077, 0.085] | 0.654 [0.651, 0.657] |
| Concat + ind. + aug. | 0.550 [0.531, 0.568] | 0.395 [0.315, 0.471] | 0.476 [0.460, 0.494] | 0.388 [0.386, 0.390] | 0.093 [0.089, 0.097] | 0.708 [0.705, 0.710] |
| Gated + ind. + aug. | 0.563 [0.544, 0.580] | 0.441 [0.359, 0.521] | 0.451 [0.434, 0.468] | 0.400 [0.397, 0.402] | 0.086 [0.082, 0.090] | 0.669 [0.666, 0.672] |
MIMIC CIs cover test-sample noise only and are narrow (about ±0.002); seed sd is 0.004-0.015, which is the relevant uncertainty (`01_INDEPENDENT_EXPERIMENT_AUDIT.md`). Per-class P/R/F1 for all eight models are in `04_RESULTS_TABLES.md` Tables P1 (MIMIC) and P2 (MC-MED).

### B3. High recall, High+Critical recall and false escalation (DERIVED-7A)
Not in any report. Computed from the stored seed-mean confusion matrices (`results/mm_agefree/summary_agefree.json`, key `confusion_mean`, aggregate counts, no row-level data). High recall = cm[2,2]/row; High+Critical recall = 1 minus severe under-triage (checked: matches the stored under-triage to 3 decimals for all 24 cells); false escalation = true Low/Medium predicted High/Critical over true Low+Medium. No confidence intervals exist for these derived values (not computed; not invented). Mean-confusion arithmetic, not a mean of per-seed ratios.
| Model | MC-MED High recall | MC-MED False esc. | MIMIC High recall | MIMIC High+Crit recall | MIMIC False esc. |
|---|---|---|---|---|---|
| Text only | 0.498 | 0.164 | 0.197 | 0.226 | 0.077 |
| Vitals only | 0.371 | 0.097 | 0.249 | 0.287 | 0.104 |
| Concat fusion | 0.461 | 0.086 | 0.202 | 0.253 | 0.055 |
| Gated (plain) | 0.486 | 0.098 | 0.243 | 0.293 | 0.069 |
| Gated + indicators | 0.454 | 0.085 | 0.221 | 0.275 | 0.061 |
| Gated + augmentation | 0.531 | 0.125 | 0.294 | 0.346 | 0.096 |
| Concat + ind. + aug. | 0.486 | 0.101 | 0.234 | 0.292 | 0.070 |
| Gated + ind. + aug. | 0.515 | 0.115 | 0.274 | 0.331 | 0.083 |
MC-MED High+Critical recall for the same rows = 1 minus the B2 under-triage column. Same arithmetic for the original (with-age) MC-MED models gives High recall 0.38-0.52 and false escalation 0.09-0.15 (not tabulated here).

### B4. Other model-level evidence
- Fusion vs single modality in-domain (all seeds): vs text +0.073 [0.054, 0.092], vs vitals +0.171 [0.156, 0.187] (age-free, independent re-computation, `01_INDEPENDENT...` A5). External: vs text +0.022 [0.021, 0.024] (test-sample CI only; 3/3 seeds higher).
- Gate vs concat: plain gate -0.002 [-0.010, 0.006] in-domain; indicators+augmentation pair +0.013 [0.005, 0.021] in-domain and +0.012 external. Not shown to be caused by gating. Mask augmentation: +0.018 to +0.021 external macro-F1 in three matched pairs, about 0 in-domain; one external dataset, 3 seeds.
- LightGBM on the same features (0.555) is within +0.007 [-0.004, 0.019] of the best neural model (in-domain, original).
- Missing-modality robustness (artificial corruption, 3 seeds, no CIs, differences below about 0.01 are noise): all vitals missing, no-augmentation fusion 0.439 < text only 0.485; with augmentation 0.47-0.48; text removed, fusion 0.41 < vitals only 0.433 (`recovery/04`). Supports augmentation, not the gate.
- Multi-task vs single-task urgency: +0.001 [-0.009, 0.012] (no gain). Specialist head: admitted patients only (6,378 test visits), macro-F1 about 0.36-0.38, ED class recall 0.22, no external evaluation. Exploratory.

## C. Cross-hospital transfer evidence

Common design: frozen encoder (MLP on MiniLM + vitals, age-free); "n" = labelled target stays per calibration sample, one stay per patient, drawn from target-dev; evaluation on target-confirm (patient-disjoint). All of C is EXPL and DEV/EXPOSED (A6). CIs below are patient-bootstrap over confirm patients, conditional on trained encoders.

### C1. Forward: MC-MED to MIMIC-IV-ED. Source: `reports/oald_48h/EXPERIMENT_RESULTS.md`, `POST_AUDIT_AND_CONCLUSION.md`, `RANKING_THRESHOLD_DIAGNOSTICS.md`. Target-confirm 176,661 stays / 85,694 patients. 10 seeds x 10 draws.
**Zero-shot (n=0), fixed source decision rule**
| Model | macro-F1 | QWK | under-triage | admission AUROC | c-index |
|---|---|---|---|---|---|
| ce_w | 0.388 | 0.360 | 0.69 | 0.706 | 0.749 |
| ce_uw | 0.333 | 0.284 | 0.79 | 0.706 | 0.753 |
| ord | 0.340 | 0.286 | 0.82 | 0.702 | 0.744 |
| ord_out | 0.342 | 0.280 | 0.81 | 0.756 | 0.734 |
BBSE label-shift hurt 3 of 4 models (ce_w 0.368 vs 0.388). Label-free EM prior shift is invalid for these models and was dropped (`RANKING_THRESHOLD_DIAGNOSTICS.md`).
**Few-shot, macro-F1, original run (n = 100 / 1000 / 10000)**
| Method | n=100 | n=1000 | n=10000 |
|---|---|---|---|
| ce_uw + prevalence-quantile cuts (C3) | 0.475 | 0.482 | 0.483 |
| ord_out + prevalence cuts (O2) | 0.452 | 0.458 | 0.459 |
| ce_w / ce_uw + temperature+bias (C1) | 0.373 / 0.371 | 0.359 / 0.361 | 0.367 / 0.369 |
| ord_out + OALD (O1, "full model") | 0.380 | 0.372 | 0.373 |
Original run flaw (owned in the report): C3/O2 used the unlabeled scores of all about 178.7k target-dev stays, OALD/C1 only the n sample; and the "best comparator" was picked on confirm.
**Equalised-information re-run (Phase 3, exploratory, all methods see only the n sample): macro-F1 / Crit recall / severe UT / false escalation**
| Method | n=100 mF1 | n=1000 mF1 (CR, UT, FE) | n=10000 mF1 |
|---|---|---|---|
| Fixed source thresholds (ce_uw / ord_out), n=0 | 0.333 / 0.342 | n/a | n/a |
| Temp+bias (ce_uw) | 0.371 | 0.361 (.15, .63, .11) | 0.369 |
| OALD full (ord_out O1) | 0.380 | 0.372 (.09, .59, .14) | 0.373 |
| Prevalence cuts, sample-only (ce_uw) | 0.468 | 0.481 (.39, .38, .25) | 0.481 |
| Prevalence cuts, sample-only (ord_out) | 0.442 | 0.455 (.36, .39, .28) | 0.455 |
| Macro-F1-optimised cuts (ce_uw / ord_out) | 0.457 / 0.425 | 0.479 / 0.453 | 0.484 / 0.459 |
Paired (n=1000, ord_out scores): OALD minus prevalence cuts -0.083 [-0.086, -0.080]; macro-F1-optimised vs prevalence cuts -0.002.
**Ranking vs threshold (Stage 1, labels used for the upper bounds; 3-seed age-free fusion models; MIMIC train+val, not the confirm half)**: concat macro-F1 gap 0.559 to 0.370 = 0.189: threshold-recoverable 0.109 (about 58%), ranking residual 0.063 (about 33%), cut-family mismatch 0.017 (about 9%). Prevalence-quantile cuts reach 0.477 vs oracle cross-fit cuts 0.479. c-index 0.814 in-domain to 0.739 external; proposed model c-index 0.763. Argmax Critical recall 0.063 and under-triage 0.747; with oracle cuts Critical recall 0.326 and under-triage 0.414.

### C2. Reverse: MIMIC-IV-ED to MC-MED (Phase 5C). Source: `reports/oald_48h/phase5c_reverse_transfer/PHASE5C_REPORT.md`, `RESULTS_TABLES.md`, `results.json`. Confirm 52,996 stays / 30,677 patients / 436 Critical. **6 seeds (0,1,2,5,6,7) x 10 draws** (the table header says "10 seeds": wrong, G10). Encoders: `ce_uw`, `ord_out` only (no `ord`, no `ce_w`).
**n=1000, macro-F1 [95% CI] / High+Crit recall / Crit recall / severe UT / false escalation**
| Method | macro-F1 | HC recall | Crit recall | Sev. UT | False esc. |
|---|---|---|---|---|---|
| Source fixed thresholds, n=0 (ce_uw) | 0.413 [0.408, 0.418] | 0.611 | 0.467 | 0.389 | 0.205 |
| ce_uw temperature+bias | 0.418 [0.409, 0.427] | 0.338 | 0.087 | 0.662 | 0.056 |
| ce_uw prevalence cuts | 0.484 [0.475, 0.491] | 0.539 | 0.284 | 0.461 | 0.150 |
| ord_out prevalence cuts | 0.482 [0.473, 0.489] | 0.547 | 0.305 | 0.453 | 0.156 |
| ce_uw macro-F1-optimised cuts | 0.444 [0.439, 0.448] | 0.588 | 0.552 | 0.412 | 0.185 |
| ord_out OALD (O1) | 0.403 [0.392, 0.412] | 0.326 | 0.138 | 0.674 | 0.049 |
Macro-F1 across n (100/300/1000/3000/10000): ce_uw prevalence 0.475/0.481/0.484/0.488/0.490; OALD 0.404/0.399/0.403/0.397/0.393; ce_uw temp+bias 0.420/0.419/0.418/0.415/0.410. Preregistered primary (ce_uw prevalence minus OALD, n=1000): +0.081 [+0.073, +0.087]; positive at all 5 sizes (+0.071 to +0.097). ECE of probability methods 0.008-0.035.
Encoder ranking: c-index `ce_uw` 0.7952 (sd 0.0027) vs `ord_out` 0.7925 (sd 0.0035); source-val macro-F1 0.615 vs 0.595.
Critical cases per calibration sample (n=100/300/1000/3000/10000): mean 0.7/3.2/10.4/28.9/89.7; 40% of n=100 draws and 10% of n=300 draws have 0 Critical (10 draws).

### C3. Separation of regimes (what each number answers)
| Regime | Forward (MC-MED to MIMIC) | Reverse (MIMIC to MC-MED) |
|---|---|---|
| Zero-shot, source rule | 8 fusion models 0.294-0.400 (B2); OALD-line encoders 0.333-0.388 | 0.413 (ce_uw), 0.401 (ord_out) |
| Calibration (temp+bias, 4 params, likelihood) | 0.361 at n=1000 (about +0.03 over zero-shot ce_uw 0.333) | 0.418 (about +0.005 over fixed) and High+Crit recall collapses to 0.34 |
| Recalibration with label-shift correction | BBSE: negative for 3 of 4 models; label-prior reweighting of evaluation recovers only 0.02 | not run |
| Prevalence-matched cutpoints | 0.481 (sample-only) | 0.484 |
| Macro-F1-optimised cutpoints | 0.479 (no gain vs prevalence) | 0.444 (worse by 0.04) |
| Target ordinal channel (OALD) | 0.372 (worse by 0.083-0.110) | 0.403 (worse by 0.081) |
| Oracle cross-fit cuts (upper bound, not a method) | 0.479 (concat) | n/a |

### C4. Which comparisons are exploratory, which partitions are exposed
All of C. Forward confirm half: exposed to every OALD evaluation (10 seeds x 4 encoders x all methods). Reverse confirm half: exposed to all 5C methods; the cohort itself exposed since earlier shift work. 5C was a protocol-frozen replication of a pattern discovered in the forward direction, so it is replication-with-disclosure, not discovery and not confirmation. The primary 5C hypothesis was preregistered (`PROTOCOL_FROZEN.md`). Neither direction used a never-touched cohort.

## D. OALD evidence (a negative result; do not present as a successful algorithm)
| Item | Evidence | Source |
|---|---|---|
| Original hypothesis | separating a shared latent acuity from hospital-specific label thresholds, with admission as complementary supervision, improves cross-hospital triage over ordinary recalibration | `RESEARCH_PROTOCOL_OALD.md` (provisional name, not a verified novel name) |
| Architecture | two-tower MLP (384-d frozen MiniLM + text flag; vitals z + flags + sex/arrival), hidden 256, dropout 0.2; latent s; ordinal channel P(Y>=k)=sigmoid((s - tau[d,k])/kappa[d]); admission head sigmoid(alpha s + beta[d]); lambda_out 0.5 | same |
| Comparators | N0 fixed; C1 temp+bias; C3 prevalence cuts; BBSE; O1 (OALD); O2 prevalence cuts on ordinal scores; O3 temp+shift; macro-F1 cuts (post-hoc, exploratory) | same |
| Training | 4 encoders (`ce_w`, `ce_uw`, `ord`, `ord_out`) x 10 seeds forward; Adam 2e-3, batch 1024, 15 epochs max, patience 3; no tuning; source val for selection. Reverse: 2 encoders x 6 seeds | protocol; `PHASE5C_REPORT.md` |
| Primary result forward | full model 0.372 vs best ordinary baseline 0.482: -0.110 (CI -0.113 to -0.106); equalised information -0.083; severe UT 0.585 vs 0.392; Crit recall 0.09 vs 0.38 | `EXPERIMENT_RESULTS.md`; Phase 3 |
| Reverse | OALD minus prevalence cuts -0.081 [-0.087, -0.073]; OALD 0.403 vs no adaptation 0.413; severe UT about 0.67 | `PHASE5C_REPORT.md` |
| Hypotheses | H1 supported descriptively; H2 partly (beats fixed thresholds and temp+bias, not prevalence cuts); H3 mixed; H4 not supported | `EXPERIMENT_RESULTS.md` |
| Ranking | forward: c-index of s down 0.744 (`ord`) to 0.734 (`ord_out`); reverse: ordinal training no ranking gain (0.7925 vs 0.7952) | same |
| Outcome supervision | forward: admission AUROC 0.702 to 0.756, AUPRC 0.584 to 0.651 (`ord` to `ord_out`); triage macro-F1 after identical adaptation -0.004 to -0.010 (CI excludes 0); ord_out cuts 0.455 vs ord 0.472 at n=1000. Reverse: **not isolable** (no `ord` encoder), admission head not evaluated in 5C | same; `PHASE5C_REPORT.md` |
| Why it did not beat simple methods | decision-rule effect, not information or calibration: likelihood-fitted thresholds give calibrated probabilities (ECE 0.017) whose argmax under-calls minority classes; prevalence cuts place boundaries where macro-F1 and High/Critical recall reward them. Equalised information leaves the gap. This is a hypothesis consistent with data, not an established mechanism | `POST_AUDIT_AND_CONCLUSION.md` |

## E. Phase 6A safety evidence (`reports/phase6a_safety_calibration/`; exploratory; target-dev only; scripts in session scratchpad, not in the repo, see G18)
| Item | Evidence |
|---|---|
| Macro-F1 vs High+Critical recall (Pareto, reverse ce_uw, dev, mean 6 seeds) | floor 0.50/0.60/0.70/0.80/0.90/0.95 gives macro-F1 0.486/0.485/0.473/0.448/0.393/0.323; false escalation 0.124/0.186/0.270/0.386/0.574/0.747; prevalence matching 0.486 at recall 0.536, false esc 0.145 |
| Same, forward ce_uw | macro-F1 0.476/0.484/0.482/0.458/0.400/0.358; false esc 0.169/0.236/0.324/0.466/0.673/0.793; prevalence 0.485 at recall 0.615, false esc 0.247; fixed source thresholds 0.334 at recall 0.21 |
| Critical-case scarcity (reverse, 30 draws, dev) | n=100: mean 1.0 Critical, 37% of draws 0; n=300: 3.4, 3% 0; n=1000: 9.0; n=3000: 27.0; n=10000: 90.7. A one-sided 95% Clopper-Pearson bound with zero misses needs 9/14/29 constrained cases for R=0.7/0.8/0.9 |
| Calibration-size instability (reverse ce_uw) | draw-to-draw SD of held-out High+Crit recall 0.037-0.088 (n=100), 0.026-0.062 (300), 0.016-0.033 (1000), 0.007-0.016 (n>=3000). Empirical rule meets its target in 16%-61% of draws at n>=1000; Clopper-Pearson rule at n=100, R=0.8: 96% satisfaction but macro-F1 0.324 (below unadapted 0.411), infeasible in 77% of draws at R=0.9 |
| Sampling-unit mismatch | calibration = one stay per patient; evaluation = all stays of held-out patients (1.75 stays/patient reverse, 2.09 forward). Check (reverse, R=0.7, n=3000/10000): held-out recall 0.688 on all stays vs 0.695 on one stay per patient (target 0.70): explains about half the 1.2-point shortfall; remainder unexplained |
| Critical vs High+Critical | a High+Critical floor leaves Critical recall unchanged (0.21 reverse, 0.38 forward) |
| Why no clinically justified recall floor | no R_min in repo or in cited literature; 0.7/0.8/0.9 grid was illustrative; ESI is nurse-assigned; not preregistrable |
| Why rejected as a new method | repo's own `triagesafe/crc.py` already implements conformal risk control for under-triage with class-conditional guarantee; CRC, Learn-then-Test and Neyman-Pearson classification cover the construction; all cohorts exposed. Decision NO-GO (`PHASE6A_FINAL_DECISION.md`) |

## F. TriageSafe / ALC-FS line (separate manuscript, context only)
`paper/triagesafe.tex` (tracked, 117 lines): "How Much Local Data Is Enough? High-Probability Under-Triage Control for Emergency Triage Models Across Hospitals". Uses XLM-R and LightGBM on MIMIC-IV-ED with MC-MED and NHAMCS targets; critical = ESI 1-2 in that line (different from this paper's Critical = ESI 1). Its test numbers (e.g. text+vitals LightGBM argmax macro-F1 0.510 on a 5-class ESI target, `results/triagesafe/SUMMARY_final.md`) are on the exposed MIMIC test partition and are **not comparable** with the four-class numbers here. Yale replication: pre-set within-site criterion not met (site C n=360 mean 0.851, worst split 0.52); v6.2 decision "PROMISING BUT INSUFFICIENT EVIDENCE" (`reports/v62/V62_RESEARCH_DECISION.md`, `reports/v62_yale/YALE_RESULTS.md`). The two manuscripts must not double-count the same evidence.

## G. Conflicting or unreconciled numbers and claims (not silently resolved)
| # | Conflict | Where | Status |
|---|---|---|---|
| G1 | MIMIC "sealed" test can "serve once as confirmatory" vs "NOT pristine, scored by >=14 models" | `final_research_audit/08...` (c) and `07...` s6 vs `oald_48h/MIMIC_TEST_EXPOSURE_AUDIT.md` | Exposure audit governs. Stale wording remains in `08`, `07`, `06`, `docs/BASELINE_EXPERIMENT_A.md:31`, `docs/REVIEW_ROUND1.md` |
| G2 | CRS-Triage "UNVERIFIED, full text not read" vs "verified on arXiv: MIMIC-IV-ED + MC-MED, 70/10/20 splits, no conformal" | `NOVELTY_AND_LIMITATIONS.md`, Phase 6A audit vs `docs/GAP_ANALYSIS.md` | Partly resolved in this phase (register R1): existence, authors, v2 abstract read; full-text protocol claims still unverified |
| G3 | rs-9161309 "possibly strong overlap" vs unknown | `NOVELTY_AND_LIMITATIONS.md` | Resolved at abstract level this phase: FairED fairness benchmark, not a transfer study |
| G4 | Learn-then-Test venue: AOAS 19(2):1641-1662 "verified on Crossref" vs "venue unconfirmed" | `reports/research/NOVELTY_AND_RELATED_WORK_AUDIT.md` vs `reports/v62_independent_review/PRIMARY_SOURCE_LITERATURE_AUDIT.md` | Unresolved; cite arXiv:2110.01052 only until checked |
| G5 | Age removal costs "at most 0.01" vs "at most 0.02" | `agefree_v1/05...` vs `final_research_audit/01,08` | Audit value (0.02) governs; `05` not corrected |
| G6 | "Gate adds nothing over concat" vs "+0.013 [0.005, 0.021] for the indicator+augmentation pair" | `recovery/04` vs `final_research_audit/01` | Both true for different pairs; say "not demonstrated architectural advantage" |
| G7 | Vitals-only macro-F1 0.433 (with age) vs 0.387 (age-free) | `results/mm/TABLES.md` vs `04_RESULTS_TABLES.md` | Different checkpoints, not an error; state which in every table |
| G8 | MC-MED size: 118,385 (paper) vs 106,293 local (105,834 used) | `GAP_ANALYSIS.md` vs `recovery/02` | Unexplained; do not state a cohort-construction reason until the PhysioNet file is checked against the paper |
| G9 | Prior-shift explanation of the external drop: "consistent with" vs recovers only about 0.02 of 0.14-0.19 | `agefree_v1/05` vs `final_research_audit/01` | Audit governs: not the main explanation; cause unidentified |
| G10 | `RESULTS_TABLES.md` (5C) header "10 seeds" | 5C tables | Wrong; 6 seeds x 10 draws |
| G11 | Forward primary gap -0.110 vs equalised -0.083 | `EXPERIMENT_RESULTS.md` vs Phase 3 | Both reported; -0.110 overstated by an unlabeled-pool asymmetry (about 0.003-0.010) and a comparator picked on confirm; use -0.083 |
| G12 | Reverse n=100: 40% (10 draws) vs 37% (30 draws) draws with zero Critical | `PHASE5C_REPORT.md` vs Phase 6A | Different draw counts; not a contradiction |
| G13 | Forward zero-shot High+Critical recall: ce_uw fixed 0.21 (dev) vs age-free model argmax 0.23-0.35 (B3, train+val) | Phase 6A vs B3 | Different encoders; do not mix |
| G14 | Project docs describe a "publication-ready" 13-dataset XLM-R system; PAPER_RESULTS_DRAFT.md reports specialist macro-F1 2.81% and severity 17.71% | `.planning/PROJECT.md`, `docs/PAPER_RESULTS_DRAFT.md` | The draft is marked SUPERSEDED/DO NOT CITE (heuristic labels, placeholder numbers); DGX numbers (specialist accuracy about 0.948) unverifiable (`recovery/01`). None of it is usable evidence |
| G15 | Statement "MIMIC-IV-ED age" | n/a | MIMIC-IV-ED has no age in these files; all transfer work is age-free |
| G16 | Dev-versus-confirm fixed-threshold reverse macro-F1: 0.411 (Phase 6A held-out dev) vs 0.413 (5C confirm) | Phase 6A vs 5C | Different partitions; consistent |
| G17 | `experiments/`, `results/`, `data/` are git-ignored or untracked: most artifacts are not version-controlled and nothing is committed | `git status` | Reproducibility risk, see claims register |
| G18 | Phase 6A analysis script and JSON live in the session scratchpad, not in the repo | `PHASE6A...` appendix | Needs copying into `experiments/` with your authorization before any figure is built from it |
