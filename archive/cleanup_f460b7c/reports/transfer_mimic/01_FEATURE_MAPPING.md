# Feature mapping, MC-MED model input vs MIMIC-IV-ED (documented, not executed)

| Model input (order in structured vector) | MC-MED source | MIMIC-IV-ED source | Transformation | Justification / status |
|---|---|---|---|---|
| vit[0] temperature | Triage_Temp (C) | temperature (F) | (F - 32) x 5/9; missing stays NaN -> MC-MED train median, z using MC-MED stats | Verified by medians (36.7 C vs 98.0 F). Deterministic. |
| vit[1] heart rate | Triage_HR | heartrate | none | Same unit |
| vit[2] resp rate | Triage_RR | resprate | none | Same unit |
| vit[3] SpO2 | Triage_SpO2 | o2sat | none | Same unit |
| vit[4] SBP | Triage_SBP | sbp | none | Same unit |
| vit[5] DBP | Triage_DBP | dbp | none | Same unit |
| age (z) | Age | **none (NaN for all stays)** | not possible | **Blocking, see audit** |
| male | Gender == 'M' | gender == 'M' | none | Compatible |
| arrival EMS | Means_of_arrival == 'EMS' | arrival_transport in {AMBULANCE, HELICOPTER} | map | Defensible; helicopter is EMS |
| arrival Walk-in / Private Car | never 1 in training | never 1 | 0 | MC-MED training had no such rows |
| arrival Other | 'Self', 'Other/Unknown' | WALK IN, UNKNOWN, OTHER | map | 'Self' was folded into Other in MC-MED training, so WALK IN maps to Other for consistency |
| missing indicators (6 vitals + text) | NaN flags | NaN flags | same rule | Natural missingness; MIMIC pre-marks implausible values NaN |
| text embedding (384) | CC, lowercased, MiniLM, max length 32 | chiefcomplaint, same | same function | No MIMIC fitting; embeddings are not a fitted component |
| target | Triage_acuity ESI | mimic_esi | 1 Critical, 2 High, 3 Medium, 4-5 Low | Same definition; prevalence differs |
