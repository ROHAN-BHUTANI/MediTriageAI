# Age-free feature specification (v1)
| Index | Feature | MC-MED source | MIMIC source |
|---|---|---|---|
| 0 | temperature (z, Celsius) | Triage_Temp | (temperature_F - 32) x 5/9 |
| 1-5 | HR, RR, SpO2, SBP, DBP (z) | Triage_* | heartrate, resprate, o2sat, sbp, dbp |
| 6 | male | Gender == M | gender == M |
| 7 | arrival EMS | Means_of_arrival == EMS | AMBULANCE or HELICOPTER |
| 8 | arrival Walk-in | always 0 in MC-MED data | 0 |
| 9 | arrival Private Car | always 0 in MC-MED data | 0 |
| 10 | arrival Other | not EMS (includes 'Self') | WALK IN, UNKNOWN, OTHER |
Removed: age (index 6 of 12 in the original layout [6 vitals, age, male, 4 arrival]; sex and arrival shift down by one). Indicator models additionally receive 6 vital missing flags (structured encoder width 17) and the text encoder receives 1 text-missing flag; the gate (gated models with indicators) receives the 7-element mask. Text: 384-d MiniLM embedding. Original models used width 12 (+6); the age-free encoders use 11 (+6).
