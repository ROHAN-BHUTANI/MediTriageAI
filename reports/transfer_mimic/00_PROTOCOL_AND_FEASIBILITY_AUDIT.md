# MC-MED -> MIMIC-IV-ED zero-shot transfer: protocol and feasibility audit (2026-12-10)

**Verdict: NOT VALID: FEATURE OR LABEL INCOMPATIBILITY.** Stopped after the read-only audit. No inference was run, no model or data was changed, nothing was committed. Everything below is completed audit work unless marked PROPOSED.

## Blocking finding
The saved MC-MED models take **age** as an input (one z-scored column in the structured vector; `proposed_mt` first structured layer has 18 inputs = 6 vitals + age + sex + 4 arrival + 6 missing indicators). The local MIMIC-IV-ED data (`data/mimic_iv_ed/splits`, v2.2 standalone ED module) has **age missing for 100% of 355,363 train+validation stays** (`age` is NaN by construction in `scripts/build_mimic_iv_ed.py`; the MIMIC-IV core patients table with anchor_age is not in the local archive, and the only other local MIMIC file is MIMIC-III notes, which cannot be linked to ED stays). The saved pipeline has no age-missing convention and the checkpoints have no age-missing indicator. Any value supplied for age (for example the MC-MED training mean) would be a new, MIMIC-era imputation choice that the models never saw, which the protocol forbids ("STOP and report the incompatibility rather than quietly adapting"). Also, 100% constant age is a different input distribution from anything in training, so results would not be a clean zero-shot test.

## What was verified (read-only)
- Repository `training-pipeline`; untracked: `data/external_yale/`, `data/mimic_derived/`, `data/mm_mcmed/`, `reports/recovery/`, `results/triagesafe/baselines_dev_quick.json`. No tracked file modified.
- Checkpoints: `results/mm/checkpoints/` holds **24** state dicts = 8 multi-task configurations x 3 seeds (text_mt, struct_mt, concat_mt, gated_plain_mt, gated_ind_mt, gated_aug_noind_mt, concat_ind_aug_mt, proposed_mt), saved by `scripts/mm/run_mm_ext.py`; reproduced the original runs exactly (diff 0.00000). The brief says "eight": it is eight architectures, each with three seeds.
- Preprocessing is not stored with the checkpoints: it is recomputed from MC-MED training rows at load time (`mm_lib.Data`: vitals median and sd, age mean and sd, MiniLM embedding via `build_mcmed.embed`, max length 32). A MIMIC run would reuse those MC-MED statistics unchanged (no MIMIC fitting).
- MIMIC target: `mimic_esi` 1-5 is the triage acuity assigned by the nurse, the same concept as MC-MED `Triage_acuity`. Mapping would be identical: 1 Critical, 2 High, 3 Medium, 4-5 Low. Defensible, but prevalence differs sharply (train+val): Critical 5.7%, High 33.3%, Medium 53.8%, Low 7.1%, versus MC-MED Critical 0.8%, High 23.2%, Medium 66.2%, Low 9.8%. The MC-MED models would face a 7-fold higher critical prevalence.
- MIMIC split choice (decided before any result): evaluate on train+val splits (355,363 stays, 171,084 patients, mean 2.08 stays per patient, 58,662 patients with more than one stay), leave the sealed MIMIC test split untouched because it is reserved for the TriageSafe analyses. Models never saw MIMIC, so using these splits creates no training leakage; repeated stays matter only for resampling (resample by `subject_id`).

## Feature compatibility (details in 01_FEATURE_MAPPING.md)
| Feature | Status |
|---|---|
| Vitals (HR, RR, SpO2, SBP, DBP) | Compatible, same units |
| Temperature | Units differ: MC-MED degrees C (median 36.7), MIMIC degrees F (median 98.0). Deterministic conversion (F - 32) x 5/9, no fitting. Compatible after conversion. |
| Missing-value convention | Both NaN. MIMIC marks implausible vitals as NaN using project bounds (e.g. 70-115 F), MC-MED values are uncleaned (e.g. RR 0, HR 254). Documented difference. |
| Sex | Compatible (male = 'M') |
| Arrival mode | Compatible only as a coarse flag. In the MC-MED training data the arrival one-hot columns were EMS / Walk-in / Private Car / Other and the data values were 'Self', 'EMS', 'Other/Unknown', so Walk-in and Private Car columns were always 0 and 'Self' was folded into Other. The model effectively sees EMS vs not EMS. MIMIC AMBULANCE and HELICOPTER would map to EMS, WALK IN, UNKNOWN and OTHER to Other. |
| Chief complaint | Available for all stays, raw free text; same normalisation (lowercase, strip) and the same MiniLM encoder at max length 32 would be applied; the repo's older embedding cache was encoded with a different truncation length and would not be reused. Style differences (coded/nurse-entered MIMIC strings vs MC-MED) are a plausible source of shift. |
| **Age** | **Absent (100% missing). Blocking.** |

## Leakage checks that would apply (status)
Triage-time features only (vitals, chief complaint, sex, arrival): satisfied in the data. No disposition, diagnosis or admission fields are inputs. Normalisation from MC-MED only. No MIMIC labels used for selection, thresholds or calibration. Patient resampling by subject_id. These cannot rescue the age incompatibility.

## PROPOSED (not done, needs your approval)
1. Retrain the eight MC-MED architectures x 3 seeds with **age removed** from the input (MC-MED data only; no MIMIC data involved in training, selection or calibration), keep everything else identical, then run the zero-shot MIMIC evaluation on train+val stays. This is new training, so it needs a frozen protocol first and will be reported as an age-free variant, not as the saved models. Expected cost: about 40 minutes of CPU training plus MiniLM embedding of about 52,000 unique MIMIC complaints (about 10-20 minutes).
2. Alternative: evaluate only the LightGBM text+structured model with age removed (faster, same issue of retraining).
Neither changes the existing checkpoints or reports.

## Reproducibility of this audit
Checks were direct file and schema inspections: parquet schema and value distributions (aggregates only) for `data/mimic_iv_ed/splits/{train,val}.parquet`, `data/mc_med/visits.csv` columns, state-dict shapes of `results/mm/checkpoints/proposed_mt_s0.pt`, and `scripts/build_mimic_iv_ed.py` (age set to NaN). No MIMIC rows were displayed.

## Completed vs proposed
Completed: feasibility, compatibility, leakage audit, cohort definition, verdict. Not run: inference, per-checkpoint metrics, confidence intervals, comparison with MC-MED test results, exclusion counts beyond the cohort sizes above.
