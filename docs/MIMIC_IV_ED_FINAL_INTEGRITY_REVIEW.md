# MediTriageAI — Final Dataset Integrity Review

**Document Version**: 1.0.0  
**Dataset Foundation**: MIMIC-IV-ED v2.2 (`mimic-iv-ed-2.2.zip`)  
**Source SHA-256**: `d17bbf2efe6a4a7e0f29c73b0743e6d2b7fb840e9b1a14f9064f23c70d868fc9`  
**Execution Script**: `scripts/build_mimic_iv_ed.py`  
**Review Type**: Forensic Read-Only Validation Pre-Modeling  
**Date**: 2026-09-01  

---

## 1. Clean Count Discrepancy Forensic Resolution

### Discrepancy Statement
- **Preliminary Estimated Clean Count**: 418,078
- **Actual Constructed Clean Count**: 418,084
- **Difference**: $+6$ rows

### Mathematical Root Cause Analysis
In the preliminary Phase 0 audit:
1. Total ED encounters in `triage.csv.gz`: **425,087**
2. Total stays with valid acuity ($1.0 \le \texttt{acuity} \le 5.0$): **418,100**
3. Total stays with missing/empty chief complaints across all 425,087 rows: **22**

The preliminary estimated count ($418,078$) assumed that all 22 empty chief complaint rows were a subset of the 418,100 valid acuity rows ($418,100 - 22 = 418,078$). This constituted a double-subtraction error because it neglected the intersection between missing acuity and empty chief complaints.

Forensic inspection of the 22 empty chief complaint rows reveals:
- **16 rows** had **valid acuity** AND **empty chief complaint** (Classes: S3=5, S1=4, S2=4, S4=2, S5=1).
- **6 rows** had **missing acuity (NaN)** AND **empty chief complaint** (6 specific stay IDs, withheld from this public document).

### Exact Accounting Proof
$$\text{Clean Count} = \text{Valid Acuity Count} - \text{Empty CC with Valid Acuity Count}$$
$$\text{Clean Count} = 418,100 - 16 = \mathbf{418,084}$$

The 6 rows with missing acuity were already accounted for and excluded in Exclusion Category 1 (Missing Acuity). They were not double-excluded. The implemented deterministic filtering rule:
$$\text{Clean} = \{r \in \text{Master} \mid \text{acuity}(r) \in \{1, 2, 3, 4, 5\} \land \text{len}(\text{trim}(\text{CC}(r))) \ge 1\}$$
correctly yielded **418,084 rows**.

**Recommendation**: The 418,084 count is mathematically exact and sound. The dataset contract has been updated to reflect the exact 418,084 clean count.

---

## 2. Master $\rightarrow$ Clean Complete Accounting

| Category | Row Count | % of Master | Cumulative Excluded |
|---|---|---|---|
| **Master Dataset Total** | **425,087** | 100.0000% | 0 |
| *Exclusion 1: Missing / NULL Acuity (LWBS / Unassigned)* | **-6,987** | 1.6437% | 6,987 |
| *Exclusion 2: Empty Chief Complaint (among valid acuity)* | **-16** | 0.0038% | 7,003 |
| **Total Excluded Stays** | **7,003** | **1.6474%** | **7,003** |
| **Final Clean Dataset Total** | **418,084** | **98.3526%** | — |

$$\text{Reconciliation Check}: \quad 425,087 - 7,003 = 418,084 \quad (\text{Exact remainder: } \mathbf{0})$$

---

## 3. Class Accounting & Proportionality Audit

| Severity Class | Master Count | Clean Count | Excluded Stays | Excluded % | Status |
|---|---|---|---|---|---|
| **S1** (Immediate) | 24,019 | 24,015 | 4 | 0.0167% | Preserved (99.98%) |
| **S2** (Emergent) | 139,411 | 139,407 | 4 | 0.0029% | Preserved (99.99%) |
| **S3** (Urgent) | 225,066 | 225,061 | 5 | 0.0022% | Preserved (99.99%) |
| **S4** (Semi-urgent) | 28,504 | 28,502 | 2 | 0.0070% | Preserved (99.99%) |
| **S5** (Non-urgent) | 1,100 | 1,099 | 1 | 0.0909% | Preserved (99.91%) |
| *Missing Target (NaN)* | 6,987 | 0 | 6,987 | 100.0000% | Excluded |
| **TOTAL** | **425,087** | **418,084** | **7,003** | **1.6474%** | — |

**Proportionality Verification**: The 16 excluded stays with valid acuity and empty chief complaint are distributed across all 5 classes (S1: 4, S2: 4, S3: 5, S4: 2, S5: 1). No class experienced disproportionate exclusion ($< 0.1\%$ excluded for every class).

---

## 4. Patient Accounting & Longitudinal Presentation Audit

- **Unique Patients in Master**: **205,504**
- **Unique Patients in Clean**: **201,245**
- **Patients Removed Entirely**: **4,259** (Patients whose only encounters had missing triage acuity, e.g., Left Without Being Seen).
- **Patients Partially Retained**: **2,566** (Patients with at least 1 valid encounter and at least 1 excluded encounter).

### Stays per Patient Distribution (Clean Layer)

| Visit Frequency Group | Patient Count | Patient % | Total Stays Represented |
|---|---|---|---|
| **1 Stay (Single visit)** | 132,254 | 65.72% | 132,254 (31.63%) |
| **2 to 4 Stays** | 52,988 | 26.33% | 136,878 (32.74%) |
| **5 to 9 Stays** | 11,487 | 5.71% | 72,560 (17.36%) |
| **10 to 19 Stays** | 3,382 | 1.68% | 44,572 (10.66%) |
| **$\ge 20$ Stays (Frequent utilizers)** | 1,134 | 0.56% | 31,820 (7.61%) |
| **TOTAL** | **201,245** | **100.00%** | **418,084 (100.00%)** |

- **Mean Stays / Patient**: 2.08
- **Median Stays / Patient**: 1.00 (IQR: 1.0 – 2.0, P95: 6.0, P99: 14.0, Max: 321)

---

## 5. Chief Complaint Quality Audit

Audited across all 418,084 clean records:

### Length Statistics

| Metric | Character Length | Word / Token Count |
|---|---|---|
| **Minimum** | 1 char | 1 word |
| **Percentile 01 (P01)** | 2 chars | 1 word |
| **Percentile 05 (P05)** | 4 chars | 1 word |
| **Percentile 25 (P25)** | 8 chars | 2 words |
| **Median (P50)** | **13 chars** | **2 words** |
| **Mean** | **14.6 chars** | **2.4 words** |
| **Percentile 75 (P75)** | 19 chars | 3 words |
| **Percentile 95 (P95)** | 30 chars | 5 words |
| **Percentile 99 (P99)** | 39 chars | 6 words |
| **Maximum** | 136 chars | 16 words |

### Acronyms & Short Complaints
- **Complaints with $\le 3$ characters**: 20,118 records (4.81%).
- **Clinical Verification**: These represent standard clinical emergency medical abbreviations:
  - `'SI'` (Suicidal Ideation): 4,927 stays
  - `'N/V'` (Nausea / Vomiting): 2,498 stays
  - `'MVC'` (Motor Vehicle Collision): 2,377 stays
  - `'ILI'` (Influenza-Like Illness): 2,133 stays
  - `'CP'` (Chest Pain): 1,341 stays
  - `'SOB'` (Shortness of Breath): 1,268 stays
  - `'HA'` (Headache): 365 stays
  - `'LBP'` (Low Back Pain): 245 stays
- **Vocabulary Diversity**: **58,958 distinct chief complaint phrases** across 418,084 stays.
- **Top Complaints**: `'Chest pain'` (11,284 / 2.70%), `'Abd pain'` (10,761 / 2.57%), `'Dyspnea'` (5,977 / 1.43%).

---

## 6. Target Quality & Mapping Verification

- **Distinct Classes**: Exactly 5 (`S1`, `S2`, `S3`, `S4`, `S5`).
- **Missing Targets in Clean**: **0** (0.00%).
- **Invalid Targets in Clean**: **0** (0.00%).

### Confusion Cross-Tabulation (`mimic_esi` vs `triage_level`)

| `mimic_esi` | `S1` | `S2` | `S3` | `S4` | `S5` | Total |
|---|---|---|---|---|---|---|
| **1** | 24,015 | 0 | 0 | 0 | 0 | 24,015 |
| **2** | 0 | 139,407 | 0 | 0 | 0 | 139,407 |
| **3** | 0 | 0 | 225,061 | 0 | 0 | 225,061 |
| **4** | 0 | 0 | 0 | 28,502 | 0 | 28,502 |
| **5** | 0 | 0 | 0 | 0 | 1,099 | 1,099 |
| **Total** | **24,015** | **139,407** | **225,061** | **28,502** | **1,099** | **418,084** |

$$\text{Mapping Bijectivity}: \quad 100.000\% \text{ exact agreement across all } 418,084 \text{ rows.}$$

---

## 7. Patient & Encounter Leakage Verification

### Patient-Level Group Isolation (`subject_id`)
```python
intersection(train.subject_id, val.subject_id)  = 0  [PASS - ZERO PATIENT LEAKAGE]
intersection(train.subject_id, test.subject_id) = 0  [PASS - ZERO PATIENT LEAKAGE]
intersection(val.subject_id, test.subject_id)   = 0  [PASS - ZERO PATIENT LEAKAGE]
```

### Encounter-Level Isolation (`stay_id`)
```python
intersection(train.stay_id, val.stay_id)  = 0  [PASS - ZERO ENCOUNTER LEAKAGE]
intersection(train.stay_id, test.stay_id) = 0  [PASS - ZERO ENCOUNTER LEAKAGE]
intersection(val.stay_id, test.stay_id)   = 0  [PASS - ZERO ENCOUNTER LEAKAGE]
```

---

## 8. Feature Leakage & Parquet Schema Audit

Inspection of columns in `train.parquet`, `val.parquet`, and `test.parquet`:

| Column Index | Column Name | Data Type | Triage Timing Classification | Leakage Risk |
|---|---|---|---|---|
| 1 | `subject_id` | `int64` | Identifier | **SAFE** |
| 2 | `stay_id` | `int64` | Identifier | **SAFE** |
| 3 | `mimic_esi` | `int64` | Target | **SAFE** |
| 4 | `triage_level` | `string` | Target | **SAFE** |
| 5 | `chiefcomplaint` | `string` | Triage Arrival Text | **SAFE** |
| 6 | `temperature` | `float64` | Triage Baseline Vital | **SAFE** |
| 7 | `heartrate` | `float64` | Triage Baseline Vital | **SAFE** |
| 8 | `resprate` | `float64` | Triage Baseline Vital | **SAFE** |
| 9 | `o2sat` | `float64` | Triage Baseline Vital | **SAFE** |
| 10 | `sbp` | `float64` | Triage Baseline Vital | **SAFE** |
| 11 | `dbp` | `float64` | Triage Baseline Vital | **SAFE** |
| 12 | `pain` | `float64` | Triage Baseline Vital | **SAFE** |
| 13 | `pain_raw` | `string` | Triage Baseline String | **SAFE** |
| 14 | `arrival_transport` | `string` | Triage Intake Mode | **SAFE** |
| 15 | `gender` | `string` | Demographic | **SAFE** |
| 16 | `race` | `string` | Demographic | **SAFE** |
| 17 | `age` | `float64` | Demographic (NaN) | **SAFE** |
| 18 | `intime` | `string` | Triage Timestamp | **SAFE** |
| 19 | `source_dataset` | `string` | Provenance | **SAFE** |
| 20 | `source_version` | `string` | Provenance | **SAFE** |
| 21 | `temperature_is_missing` | `bool` | Missingness Indicator | **SAFE** |
| 22 | `heartrate_is_missing` | `bool` | Missingness Indicator | **SAFE** |
| 23 | `resprate_is_missing` | `bool` | Missingness Indicator | **SAFE** |
| 24 | `o2sat_is_missing` | `bool` | Missingness Indicator | **SAFE** |
| 25 | `sbp_is_missing` | `bool` | Missingness Indicator | **SAFE** |
| 26 | `dbp_is_missing` | `bool` | Missingness Indicator | **SAFE** |
| 27 | `pain_is_missing` | `bool` | Missingness Indicator | **SAFE** |
| 28 | `split` | `string` | Partition (`train`/`val`/`test`) | **SAFE** |

### Post-Triage Forbidden Variables Verification
- `hadm_id` (Inpatient admission flag): **NOT PRESENT (0 occurrences)**
- `disposition` (ED discharge outcome): **NOT PRESENT (0 occurrences)**
- `outtime` (ED discharge timestamp): **NOT PRESENT (0 occurrences)**
- `diagnosis` (ICD discharge codes): **NOT PRESENT (0 occurrences)**
- `pyxis` (In-ED medications): **NOT PRESENT (0 occurrences)**
- `vitalsign` (Repeat/serial telemetry): **NOT PRESENT (0 occurrences)**

---

## 9. Missingness & Imputation Verification

### Missingness Statistics

| Feature | Clean Layer Missing ($N=418,084$) | Train Split Missing ($N=292,652$) | Imputation Status in Parquet |
|---|---|---|---|
| `temperature` | 17,091 (4.09%) | 12,086 (4.13%) | **NOT Imputed (Raw NaN retained)** |
| `heartrate` | 10,298 (2.46%) | 7,293 (2.49%) | **NOT Imputed (Raw NaN retained)** |
| `resprate` | 13,565 (3.24%) | 9,551 (3.26%) | **NOT Imputed (Raw NaN retained)** |
| `o2sat` | 13,920 (3.33%) | 9,823 (3.36%) | **NOT Imputed (Raw NaN retained)** |
| `sbp` | 11,676 (2.79%) | 8,276 (2.83%) | **NOT Imputed (Raw NaN retained)** |
| `dbp` | 12,830 (3.07%) | 9,096 (3.11%) | **NOT Imputed (Raw NaN retained)** |
| `pain` | 31,499 (7.53%) | 22,336 (7.63%) | **NOT Imputed (Raw NaN retained)** |
| `arrival_transport` | 0 (0.00%) | 0 (0.00%) | Complete |
| `gender` | 0 (0.00%) | 0 (0.00%) | Complete |
| `race` | 0 (0.00%) | 0 (0.00%) | Complete |
| `age` | 418,084 (100.00%) | 292,652 (100.00%) | Unavailable in MIMIC-IV-ED |

**Imputation Policy Confirmation**:
- Imputation has **NOT** been baked into the Parquet datasets.
- Training-set-only medians (`train_median_temperature=98.0`, `train_median_heartrate=84.0`, `train_median_resprate=18.0`, `train_median_o2sat=99.0`, `train_median_sbp=133.0`, `train_median_dbp=77.0`, `train_median_pain=4.0`) are recorded exclusively in `dataset_manifest.json` for dynamic runtime application during model feature preparation.

---

## 10. Source Provenance & Cryptographic Attestation

- **Source Dataset**: MIMIC-IV-ED
- **Source Version**: v2.2
- **PhysioNet DOI**: `10.13026/5ntk-km72`
- **Source ZIP SHA-256**: `d17bbf2efe6a4a7e0f29c73b0743e6d2b7fb840e9b1a14f9064f23c70d868fc9`
- **Builder Script**: `scripts/build_mimic_iv_ed.py`
- **Manifest Location**: `data/mimic_iv_ed/manifests/dataset_manifest.json`
- **Git Commit**: `5b29094`

---

## 11. Reproducibility Attestation

- Running `python scripts/build_mimic_iv_ed.py` against the immutable archive with fixed seed `42` deterministically generates:
  - Identical row counts ($N=418,084$ clean, $292,652$ train, $62,711$ val, $62,721$ test).
  - Identical patient partition mappings.
  - Identical SHA-256 parquet table hashes.

---

## 12. Git Tracking & Security Audit

```
 M .gitignore
?? docs/MIMIC_IV_ED_DATASET_CONTRACT.md
?? docs/MIMIC_IV_ED_FINAL_INTEGRITY_REVIEW.md
?? scripts/build_mimic_iv_ed.py
```

- [x] Source archive resides outside Git repository (`C:\Users\bhuta\Downloads\`).
- [x] `data/mimic_iv_ed/` is completely excluded by `.gitignore`.
- [x] Zero Parquet, CSV, or clinical text files are staged or tracked in Git.

---

## 13. Final Dataset Review Summary

```
MASTER ROWS:          425,087
CLEAN ROWS:           418,084
EXCLUDED ROWS:          7,003
UNIQUE CLEAN PATIENTS:201,245
S1:                    24,015 ( 5.74%)
S2:                   139,407 (33.34%)
S3:                   225,061 (53.83%)
S4:                    28,502 ( 6.82%)
S5:                     1,099 ( 0.26%)

PATIENT LEAKAGE:      ZERO (0 shared patients across Train, Val, Test)
TARGET LEAKAGE:       ZERO (No post-triage variables in feature schema)
DATA ACCOUNTING:      EXACT (425,087 - 7,003 = 418,084 with 0 unexplained remainder)
SOURCE INTEGRITY:     VERIFIED (SHA-256 matches d17bbf2efe6a4a7e0f29c73b0743e6d2b7fb840e9b1a14f9064f23c70d868fc9)
GIT PRIVACY:          VERIFIED (Zero credentialed data tracked or staged)

FINAL VERDICT:
GO
```

**"The dataset foundation is sufficiently verified to begin controlled model experiments."**
