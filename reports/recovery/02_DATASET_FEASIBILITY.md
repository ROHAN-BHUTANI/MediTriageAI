# 02 Dataset feasibility (aggregates only; credentialed data stays local)

| Candidate | Source / access | Records | Text | Vitals | Urgency label | Specialist label | Verdict |
|---|---|---|---|---|---|---|---|
| **MC-MED** (Stanford ED, 2020-22) | PhysioNet, credentialed, already authorised locally | 106,293 visits in local file (105,834 with ESI), 61,027 patients | Free-text chief complaint (10,077 unique after normalising) | Temp, HR, RR, SpO2, SBP, DBP (natural missing: temp 8.1%, others <1%) | ESI 1-5 (Low 10,344 / Medium 70,068 / High 24,554 / Critical 868) | `Admit_service`, only for admitted visits (about 40%; 42,824 usable after mapping) | **Primary. Only candidate with both tasks.** |
| MIMIC-IV-ED | PhysioNet, credentialed, local | 418,084 stays (292,652 train rows) | Chief complaint | Temp, HR, RR, SpO2, SBP, DBP, pain (missing 2.5-7.6%) | ESI | None in ED module | Urgency only; reserve for a secondary check |
| NHAMCS | CDC, public | 25,072 adult visits used earlier | Coded reason-for-visit title | Limited | ESI-like immediacy | None used | Urgency only, hospital clusters |
| Yale ED | Public, downloaded | 560,486 visits, 3 sites | Coded complaints only | Triage vitals (about 30% missing) | ESI | None | Urgency only, no real text |
| Repo 13-dataset reconstruction, Kaggle synthetic triage, Hinglish files | Mixed public/synthetic | 4.6k to 13.8k | Yes | No | Heuristic or synthetic | Heuristic mapping | Not valid as evidence (synthetic or heuristic labels) |
| Real Hindi/Hinglish triage records | None found | n/a | n/a | n/a | n/a | n/a | **Not available**; Hindi/Hinglish cannot be claimed |

## Tasks and label mapping on MC-MED (no label derived from another label)
- Urgency = ESI: 1 -> Critical, 2 -> High, 3 -> Medium, 4-5 -> Low (the brief's four levels; ESI 4 and 5 are merged, 459 visits dropped for missing ESI).
- Specialist = admitting service mapped to the 13 original classes by service name (full table in `data/mm_mcmed/meta.json`). 10 services excluded as unmappable (e.g. pain management, interventional radiology, anaesthesiology). PEDS has no adult examples, so 12 classes are active. Discharged and observation patients have no specialist label and are masked in the loss and in evaluation.
- Limits: admitting service is a proxy for "recommended specialist" and exists only for admitted patients, so specialist metrics apply to admitted patients only. "Emergency Medicine" and "Critical Care" admissions are grouped into `ED`. English only.

## Split
Patient-grouped, seed 20261201: train 73,965 / val 15,902 / test 15,967 visits (42,585 / 9,126 / 9,126 patients). Test has 136 Critical visits, so critical-class estimates are wide.

## Leakage checks
Features are triage-time only (age, sex, arrival mode, vitals, chief complaint). Disposition, diagnosis, ED length of stay, admit service and times are not inputs. No patient appears in two splits.
