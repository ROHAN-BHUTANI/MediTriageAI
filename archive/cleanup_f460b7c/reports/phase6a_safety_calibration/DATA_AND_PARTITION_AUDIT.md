# Phase 6A: Data and partition audit (read-only)

Date: 2026-12-10. Branch `training-pipeline`, repo root `C:/Users/bhuta/Desktop/MediTriageAI_Data_Engine`. Git status at start: 0 modified tracked files, 0 stashes; only untracked research folders. Hashes below are the first 16 hex chars of SHA-256.

## 1. Artifacts inspected (exact paths and hashes)
| artifact | path | sha256 (16) |
|---|---|---|
| Phase 5C report | `reports/oald_48h/phase5c_reverse_transfer/PHASE5C_REPORT.md` | df626ea3c2760bcc |
| Phase 5C tables | `.../RESULTS_TABLES.md` | a057bd014a7a778c |
| Phase 5C results | `.../results.json` | 5c9351b945a6bfed |
| Phase 5C protocol | `.../PROTOCOL_FROZEN.md` | 73780b92791cd8a5 |
| Reverse eval code (6-seed edit) | `experiments/oald_v1_reverse/rev_eval.py` | 843fda92cbae5775 |
| Reverse train code | `experiments/oald_v1_reverse/rev_train.py` | 95240c42e29d875b |
| Forward eval code / output | `experiments/oald_v1/oald_eval.py`, `eval_output.json` | fb78f29715d12496 (json) |
| Reverse score files (6 seeds x 2 encoders) | `results/oald_rev_v1/preds/{ce_uw,ord_out}_s{0,1,2,5,6,7}.npz` | e.g. ce_uw_s0 a3ff70ecbc67f9de, ord_out_s0 006616364ecf761c |
| Forward score files | `results/oald_v1/preds/{ce_uw,ord_out}_s{0,1,2,5,6,7}.npz` | e.g. ce_uw_s0 fba0b5dc918954fc, ord_out_s0 cc5e54865aeb133f |
| MC-MED arrays | `data/mm_mcmed/data.npz` | 554d7449f04f1f80 |
| MIMIC age-free cohort | `results/mm_agefree/mimic_cohort.npz` | f69e803da6860dbc |
| Project CRC code (prior work) | `triagesafe/crc.py` | 3db32d2a158f567b |
| Phase 6A analysis script (scratchpad, not in repo) | `.../scratchpad/phase6a_analysis.py` | 329af5f5265e2dec |

Full hash baseline of all protected result/report/experiment files (103 files) was taken before any Phase 6A work and re-checked at the end (see final decision).

## 2. Reverse direction: MIMIC-IV-ED -> MC-MED (Phase 5C)
- **Source training:** MIMIC age-free cohort `mimic_cohort.npz`: 355,363 stays (train 292,652, val 62,711). The sealed `data/mimic_iv_ed/splits/test.parquet` is NOT in this file and was not touched (per `MIMIC_TEST_EXPOSURE_AUDIT.md`; that partition is in any case exposed).
- **Target:** MC-MED, 105,834 visits, 60,837 patients (MRN).
- **Split (Phase 5C, seed 20261211):** patient-level 50/50. Target-dev = 30,160 patients, 52,838 stays (class counts Low 5,141 / Medium 35,122 / High 12,143 / Critical 432). Target-confirm = 30,677 patients, 52,996 stays, 436 Critical.
- **Permitted for Phase 6A:** target-dev only (calibration samples plus a patient-disjoint held-out remainder of dev for evaluation). Confirm was NOT used.
- **Patient separation:** demonstrable. `rev_eval.py` asserts zero MRN overlap between dev and confirm and one stay per patient per calibration draw. Phase 6A re-asserted one stay per patient per draw and zero overlap between each calibration sample's patients and its held-out remainder.
- **Same patient in calibration and evaluation?** Not within a draw. Across draws, calibration samples overlap (resamples of the same dev pool).
- **Exposure (all exploratory):** the whole MC-MED cohort was used in earlier shift studies (list in PROTOCOL_FROZEN.md). The confirm half has now been scored by all Phase 5C methods. Dev was used only for Phase 5C calibration draws, but it is still not pristine.
- **Predictions retained:** continuous scores for all 105,834 MC-MED stays (ce_uw: 4 logits; ord_out: 1 latent score + `tau`, `alpha`, `beta`), 6 seeds, 2 encoders. Probabilities are derivable. A seed-8 `ce_uw` file exists but is unused (incomplete set).
- **NOT retained:** per-draw hard predictions, per-draw confusion matrices, per-draw calibration parameters, temperature/bias fits. `results.json` stores only means, patient-bootstrap CIs and `run_sd` per method and n. Draw-to-draw variability for safety metrics therefore cannot be read from Phase 5C artifacts; I recomputed it deterministically from the saved scores.
- **All four classes in calibration samples?** No. At n=100, 37% of draws have 0 Critical (30 draws x 6 seeds, dev; Phase 5C reported 40% over its 10 draws); at n=300, 3% (min 0). See `CALIBRATION_FEASIBILITY.md`.

## 3. Forward direction: MC-MED -> MIMIC-IV-ED (OALD v1)
- **Source:** MC-MED train/val/test split by patient (73,965 / 15,902 / 15,967 stays; 42,585 / 9,126 / 9,126 patients). The MC-MED `test` scores in the forward npz files are previously exposed and were not loaded here.
- **Target:** `mimic_cohort.npz` (train+val of the MIMIC build; sealed test excluded). Split by `subject` (seed 20261210): target-dev 85,390 patients, 178,702 stays (Low 12,624 / Medium 96,230 / High 59,673 / Critical 10,175; mean 2.09 stays per patient); target-confirm 85,694 patients. `audit_eval_integrity.py` (earlier phase) confirmed zero patient overlap.
- **Exposure:** the confirm half was scored by all OALD-v1 evaluations. Dev was used for calibration draws and, in the original OALD run, for an unlabeled pool (an information asymmetry disclosed earlier). Exploratory.
- **Predictions retained:** same structure as above (scores for all 355,363 MIMIC stays; 10 seeds x 4 kinds). No per-draw outputs retained; `eval_output.json` holds aggregates (including high_recall/under_triage per method).
- **Calibration samples:** MIMIC has Critical prevalence 5.7% in dev, so all 4 classes are present at every n (n=100: min 2 Critical).

## 4. Prohibited-data check for this phase
| item | status |
|---|---|
| MIMIC sealed test partition | not opened or loaded |
| MC-MED `test` split (forward source test) | not used; `test` key in forward npz never read |
| Target-confirm partitions (both directions) | no label or score was used for any computation. Caveat: `np.load` reads the whole `urg` array into memory before it is sliced to dev indices; confirm labels were never indexed, printed or aggregated. |
| Previously exposed partition for threshold selection | none; thresholds were chosen only from calibration samples drawn from dev |
| Training / fine-tuning | none. Temperature+bias (4 parameters, existing Phase 5C method) was refit per calibration draw. |
| Outputs written | only the six reports in `reports/phase6a_safety_calibration/` (analysis script and JSON live in the session scratchpad) |

## 5. Which results are exploratory
Everything. Both targets have already shaped research decisions, there is no unexposed patient cohort available locally, and dev-remainder evaluation is internal validation, not external confirmation. Yale and NHAMCS lack patient identifiers (Phase 5A) and cannot serve as clustered confirmatory targets.
