# 03 Feature leakage and data validity

Audit 2026-12-10, read-only. VERIFIED = checked in code/data this session; ASSUMPTION = depends on documentation I did not independently confirm.

## Inputs and prediction-time availability
| Input | Source (MC-MED / MIMIC) | Available at triage? | Verdict |
|---|---|---|---|
| Chief complaint (frozen MiniLM embedding) | `CC` / `chiefcomplaint` | Yes (recorded at triage) | VERIFIED columns; timing per PhysioNet documentation (ASSUMPTION) |
| 6 vitals (temp, HR, RR, SpO2, SBP, DBP) | `Triage_*` / triage table | Yes (triage vitals) | VERIFIED column names |
| Sex | `Gender` / `gender` | Yes | VERIFIED |
| Arrival mode | `Means_of_arrival` / `arrival_transport` (edstays) | Yes | VERIFIED |
| Age | removed (MIMIC-IV-ED has none; also dropped from MC-MED models) | n/a | VERIFIED `DataAF` drops column 0; encoder width 11 (+6 indicators); `af_lib` asserts 5 non-vital columns |
MIMIC load list (`prep_mimic.COLS`) contains no disposition, diagnosis, ICD, acuity-derived, medication or timing column; `age`, `pain`, `race`, `intime` are deliberately not read. MC-MED builder reads `Admit_service` only as an auxiliary training target (admitted patients, masked loss) and ESI as the label; neither is a model input.

## Leakage assessment
- **Target leakage into inputs: none found.** No diagnosis, disposition, admission, outcome or post-triage field enters the input vector (checked MC-MED `build_mcmed.py` columns and MIMIC `COLS`).
- **Outcome-derived auxiliary label:** the specialist head is trained on `Admit_service`, an outcome known only after admission, for admitted patients. It shapes the shared representation during training but is not an input at inference, so this is multi-task supervision, not leakage into the urgency prediction. It does mean the representation is partly fitted to admitted-patient labels (selection bias already documented). The urgency results here do not use it for evaluation.
- **Label circularity (not leakage, but interpretive):** ESI is assigned by nurses from the same complaint and vitals the model sees; the model partly learns the nurse's triage rule. High agreement would not prove clinical benefit.
- **Train/validation/test contamination in MC-MED:** patient-grouped by MRN; overlap across the three splits is 0 patients (recomputed). Repeated visits by a patient stay within one split.
- **MC-MED vs MIMIC patient overlap:** different institutions (Stanford vs BIDMC) and different identifier spaces; overlap not checkable and not expected. The complaint embedding model was not fitted on either dataset.
- **Model selection on external data:** none (validation = MC-MED val). Architecture set and hyperparameters were fixed in the earlier MC-MED phase. Unresolved: the project's MIMIC train/val partitions were used in earlier, separate work (ALC-FS/TriageSafe) but those never trained these models.
- **Duplicate encounters:** MIMIC `stay_id` duplicates 0; 58,662 of 171,084 patients have several stays (handled by patient-level bootstrap; the metric point estimates are stay-weighted).

## Preprocessing parity (VERIFIED unless noted)
| Item | MC-MED | MIMIC | Parity |
|---|---|---|---|
| Temperature unit | Celsius (1/50/99th pct 35.8/36.7/38.5) | Fahrenheit converted `(F-32)*5/9` | OK |
| Vital order | Temp, HR, RR, SpO2, SBP, DBP | same order in `prep_mimic` | OK |
| Normalisation | train median/sd (nan-aware) | the same MC-MED train median/sd | OK, intended |
| Missing vitals | NaN -> z=0 (+flag for indicator models) | same code path (`build_inputs`) | OK |
| Vital cleaning | raw, uncleaned | pre-cleaned to plausible ranges by the project's earlier builder (NaN for implausible) | **Not at parity** (documented); MIMIC missingness 2.5-4.1% vs lower in MC-MED for HR/RR/SpO2 |
| Feature vector (11) | `[T,HR,RR,SpO2,SBP,DBP, male, EMS, Walk-in, PrivateCar, Other]` | `other = [male, ems, 0, 0, 1-ems]` | order and width verified; re-inference of all 24 checkpoints on the MIMIC arrays reproduces saved outputs |
| Arrival mode | MC-MED values: Self 84,929; EMS 21,262; Other/Unknown 102 -> training only ever sees EMS vs not-EMS | AMBULANCE/HELICOPTER -> EMS; WALK IN, UNKNOWN, OTHER -> Other | Valid and consistent (Self ~ walk-in); the model carries a single binary arrival signal; EMS share differs (20% vs 36%) |
| Text normalisation | lowercase+strip, same `embed()` (max length 32, mean pool, L2) | identical function | OK |
| Empty complaint | 0.04% empty in MC-MED | 0 in cohort (earlier builder removed stays without complaint) | The "text missing" flag only fires under augmentation/dropout, never naturally, in both sets |
| Cohort filter | ESI 1-5 only | ESI 1-5 only; earlier builder dropped stays without ESI or complaint | selection on ESI/complaint availability in both; documented |

## Repeated complaint text
- Exact normalised complaint strings seen in MC-MED training: 92.5% of MC-MED test visits but 20.5% of MIMIC stays (MIMIC has 50,772 unique strings vs 10,077 in MC-MED).
- This is **natural vocabulary/format difference between sites, not leakage**: short generic complaints ("abd pain", "chest pain") recur naturally, and the overlap is between train strings and test strings drawn from different people. Within MC-MED, identical strings in train and test are expected and legitimate; the split is by patient, so no individual's data crosses.
- Impact: text models score lower on unseen strings (concat 0.355 vs 0.420 on seen), but remain below in-domain even on seen strings. Vitals-only scores are the same in both strata (0.289 vs 0.295).

## Data-validity concerns affecting interpretation (not leakage)
1. Different labelling practice: High+Critical share 24% (MC-MED) vs 39% (MIMIC); Critical 0.85% vs 5.7%.
2. Different arrival mix and vital-cleaning (above).
3. MC-MED Critical test class is 136 visits.
4. ESI assigned by nurses; "Critical = ESI 1" is an operational triage group, not an outcome.
5. The external drop therefore mixes label-practice, case-mix, vocabulary, arrival-mix and preprocessing differences; none can be isolated without further experiments (prevalence reweighting alone recovers only ~0.02 of macro-F1).

## Reviewer-driven additions (2026-12-10, after ChatGPT review, adjudicated by me)
- Vital-sign marginals (medians, IQRs) being similar does **not** show the vitals-to-urgency relationship, joint structure, missingness mechanism or measurement process match; the earlier phrase "vital distributions are almost identical, so unlikely to explain the drop" is withdrawn. Conditional vitals shift is untested.
- Label-code vs construct equivalence: using ESI 1-5 at both hospitals establishes identical label codes, not identical clinical meaning (triage practice, nurse thresholds and workflow differ). The experiment cannot separate this from covariate shift.
- Seen/unseen complaint comparison is confounded by complaint type, length and difficulty; exact-string overlap also ignores semantic overlap. Class prevalence is similar in both strata (Critical 6.1% vs 5.7%), which removes only the prevalence confound.
- Not yet checked: whether MIMIC patients appear in both the train and validation partitions (immaterial for zero-shot evaluation, relevant if the validation partition is later used for calibration).
- Prevalence reweighting method (for the record): each MIMIC stay weighted by prior_MC-MED(true class) / prior_MIMIC(true class); frozen probabilities and argmax unchanged; this standardises the evaluation population under a label-shift assumption and is not recalibration.
