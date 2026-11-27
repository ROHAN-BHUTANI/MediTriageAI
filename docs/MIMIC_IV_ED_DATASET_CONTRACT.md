# MediTriageAI Dataset Contract & Specification

**Document Version**: 1.0.0-FROZEN  
**Status**: APPROVED & FROZEN — NO TRAINING PIPELINE MODIFIED  
**Primary Dataset Foundation**: MIMIC-IV-ED v2.2  
**Primary Target**: Emergency Severity Index (ESI) Triage Acuity (Ordinal Classes S1–S5)  
**Effective Date**: 2026-09-01  

---

## 1. Dataset Identity & Provenance

| Parameter | Specification |
|---|---|
| **Dataset Name** | MIMIC-IV-ED (Medical Information Mart for Intensive Care IV — Emergency Department) |
| **Version** | v2.2 |
| **Source Institution** | Beth Israel Deaconess Medical Center (Boston, MA, USA) |
| **Publishing Organization** | PhysioNet (MIT Laboratory for Computational Physiology) |
| **PhysioNet DOI** | `10.13026/5ntk-km72` |
| **Data License** | PhysioNet Credentialed Health Data License 1.5.0 |
| **Immutable Archive Path** | `C:\Users\bhuta\Downloads\mimic-iv-ed-2.2.zip` |
| **Archive SHA-256** | `d17bbf2efe6a4a7e0f29c73b0743e6d2b7fb840e9b1a14f9064f23c70d868fc9` |
| **Archive File Size** | 79,936,750 bytes (76.23 MB) |
| **Core Archive Members** | `ed/triage.csv.gz` (425,087 rows), `ed/edstays.csv.gz` (425,087 rows) |

---

## 2. Unit of Analysis

- **Atomic Unit**: **ONE ROW = ONE EMERGENCY DEPARTMENT STAY / TRIAGE EVENT**
- **Primary Identifier**: `stay_id` (Unique 8-digit integer identifying each distinct ED presentation)
- **Patient Identifier**: `subject_id` (Unique 8-digit integer identifying the patient)
- **Mathematical Invariant**:
  $$\text{Row Count} = |\text{Stays}| = 425,087 \quad (\text{Exact } 1:1 \text{ relationship between } \texttt{triage} \text{ and } \texttt{edstays})$$
- **Patient Overlap Policy**:
  A single patient (`subject_id`) may present to the ED multiple times (1 to 321 visits). Multiple stays per patient are legitimate, distinct acute presentations. However:
  $$\forall \text{ split } k \in \{\text{Train}, \text{Val}, \text{Test}\}, \quad \text{stays}(\text{subject\_id}_i) \subseteq \text{split}_k$$
  **All stays for a given `subject_id` MUST be allocated to the exact same partition fold**. Cross-split patient leakage is strictly prohibited.

---

## 3. Primary Target Definition

The primary target is the real, clinical nurse-assigned triage acuity score recorded during patient intake.

| MIMIC Acuity | MediTriage Label | Clinical Category | Clinical Meaning | Resource Requirement |
|---|---|---|---|---|
| `1.0` | **`S1`** | Resuscitation / Immediate | Immediate life-saving intervention required | Critical airway / hemodynamic support |
| `2.0` | **`S2`** | Emergent / High Risk | High risk, confused/lethargic, or severe pain/distress | Immediate nursing/physician care |
| `3.0` | **`S3`** | Urgent | Clinically stable but requires multiple resources | $\ge 2$ ED diagnostic/therapeutic resources |
| `4.0` | **`S4`** | Semi-urgent | Clinically stable, requires simple intervention | Exactly 1 ED resource |
| `5.0` | **`S5`** | Non-urgent | Clinically stable, requires no diagnostic resources | 0 ED resources (exam/prescription only) |

### Schema Columns for Target
- `mimic_esi`: Original raw integer value (`1, 2, 3, 4, 5`)
- `triage_level`: Standard MediTriage string label (`"S1", "S2", "S3", "S4", "S5"`)
- **Clinical Integrity Rule**: These are **authentic ground-truth ESI labels** from credentialed triage nurses—NOT proxy heuristics, synthetic predictions, or retrospective rules.

---

## 4. Input Contract & Feature Taxonomy

The input representation is divided into two distinct components: (1) Primary Chief Complaint Text and (2) Structured Triage Arrival Features.

```
[PATIENT ARRIVAL AT ED]
         │
         ├───> (1) TEXT INPUT: triage.chiefcomplaint (Raw clinical phrase)
         │
         └───> (2) TABULAR INPUTS: Triage Vitals (HR, RR, BP, SpO2, Temp, Pain) + Arrival Mode + Demographics
```

### Feature Classification Table

| Feature Name | Source Column | Modality | Availability at Triage | Classification | Clinical Rationale / Handling |
|---|---|---|---|---|---|
| **`chiefcomplaint`** | `triage.chiefcomplaint` | Text | **100% at Arrival** | **CORE** | Primary unstructured text input for XLM-RoBERTa encoder (99.99% complete in raw data). |
| **`heartrate`** | `triage.heartrate` | Numerical | **100% at Arrival** | **CORE** | Triage baseline heart rate (bpm). 95.98% complete. |
| **`sbp`** | `triage.sbp` | Numerical | **100% at Arrival** | **CORE** | Triage baseline systolic blood pressure (mmHg). 95.70% complete. |
| **`dbp`** | `triage.dbp` | Numerical | **100% at Arrival** | **CORE** | Triage baseline diastolic blood pressure (mmHg). 95.51% complete. |
| **`resprate`** | `triage.resprate` | Numerical | **100% at Arrival** | **CORE** | Triage baseline respiratory rate (breaths/min). 95.21% complete. |
| **`o2sat`** | `triage.o2sat` | Numerical | **100% at Arrival** | **CORE** | Triage baseline peripheral oxygen saturation (%). 95.15% complete. |
| **`temperature`** | `triage.temperature` | Numerical | **100% at Arrival** | **CORE** | Triage baseline body temperature (°F). 94.49% complete. |
| **`pain`** | `triage.pain` | Ordinal/Categorical | **100% at Arrival** | **CORE** | Triage subjective pain scale (0–10). Cleaned and parsed; 96.97% complete. |
| **`arrival_transport`** | `edstays.arrival_transport` | Categorical | **100% at Arrival** | **OPTIONAL** | High-signal triage arrival mode (`AMBULANCE`, `WALK IN`, `HELICOPTER`, `OTHER`). |
| **`gender`** | `edstays.gender` | Categorical | **100% at Arrival** | **OPTIONAL** | Demographic covariate (`M`, `F`). |
| **`race`** | `edstays.race` | Categorical | **100% at Arrival** | **OPTIONAL** | Demographic covariate for algorithmic fairness and bias auditing. |
| **`age`** | `edstays.intime` - `anchor` | Numerical | **100% at Arrival** | **OPTIONAL** | Computed patient age at ED arrival. |
| **`disposition`** | `edstays.disposition` | Categorical | *Post-Triage* | **EXCLUDED** | **STRICT TARGET LEAKAGE** (`HOME`, `ADMITTED`, `EXPIRED`). |
| **`hadm_id`** | `edstays.hadm_id` | Identifier | *Post-Triage* | **EXCLUDED** | **STRICT TARGET LEAKAGE** (Indicates in-hospital inpatient admission). |
| **`outtime`** | `edstays.outtime` | Timestamp | *Post-Triage* | **EXCLUDED** | **STRICT TARGET LEAKAGE** (Encodes ED length of stay). |
| **`vitalsign`** | `ed/vitalsign.csv.gz` | Time-series | *Post-Triage* | **EXCLUDED** | Serial vital signs recorded during downstream ED treatment. |
| **`diagnosis`** | `ed/diagnosis.csv.gz` | ICD Codes | *Post-Triage* | **EXCLUDED** | Final discharge ICD diagnoses assigned by physicians after evaluation. |
| **`pyxis`** | `ed/pyxis.csv.gz` | Medications | *Post-Triage* | **EXCLUDED** | ED medications administered from automated dispensing cabinets. |
| **`medrecon`** | `ed/medrecon.csv.gz` | Medications | *Post-Triage* | **EXCLUDED** | Medication reconciliation performed later during stay. |

---

## 5. Critical Target-Leakage Policy

> [!CRITICAL]
> **The Triage Decision Horizon Barrier**:  
> No intentionally included post-triage variables; leakage controlled by the dataset contract. All model inputs must represent information that is physically recorded and available to the triage nurse at the exact moment of initial triage assessment ($T_{\text{triage}}$).

### Forbidden Variables Checklist
The dataset pipeline must enforce automated assertions verifying that zero records contain:
- [x] Inpatient admission flags (`hadm_id`)
- [x] ED disposition outcome (`disposition`)
- [x] ED departure timestamp or duration (`outtime`, $\Delta t_{\text{stay}}$)
- [x] ICD-9/10 discharge diagnostic codes (`diagnosis`)
- [x] In-ED medication administration events (`pyxis`)
- [x] In-ED repeat/serial vital sign telemetry (`vitalsign`)
- [x] Inpatient hospital stay procedures, ICU transfers, or mortality outcomes

---

## 6. Missing-Data Policy & Filtering Rules

Data filtering must be mathematically defined and minimal to avoid introducing selection bias.

### 6.1 Inclusion Criteria (Master $\rightarrow$ Clean Layer)
A record is retained in the `CLEAN` layer if and only if it satisfies:
1. `acuity` is not NULL and $\texttt{acuity} \in \{1.0, 2.0, 3.0, 4.0, 5.0\}$ (Discards 6,987 unassigned/LWBS rows; 98.36% retained).
2. `chiefcomplaint` is not NULL and $\text{len}(\text{str}(\texttt{chiefcomplaint}).\text{strip}()) \ge 1$ (Discards 22 rows; 99.99% retained).
3. **Yield**: Exactly **418,078 clean, fully labeled clinical records**.

### 6.2 Numerical Vital Signs Missingness Handling
- **No Row Dropping for Missing Vitals**: Missing vital signs occur naturally in clinical practice (e.g., patient in acute arrest where temperature is deferred, or ambulatory sprain where full vitals are truncated).
- **Dual Representation Strategy**:
  1. **Binary Missingness Indicator**: For each vital $v$, create a boolean flag $I_v \in \{0, 1\}$ indicating whether $v$ was missing.
  2. **Median Imputation**: Impute missing values using the median value calculated strictly from the **training split** (to prevent data snooping).
  3. **Plausibility Clipping**: Clip physiological extremes to clinically plausible ranges:
     - `heartrate`: $[20, 260]$ bpm
     - `sbp`: $[40, 300]$ mmHg
     - `dbp`: $[20, 200]$ mmHg
     - `resprate`: $[4, 70]$ breaths/min
     - `o2sat`: $[50, 100]$ %
     - `temperature`: $[85.0, 110.0]$ °F

---

## 7. Natural Class Distribution (Clean Master Dataset)

The natural, unweighted ESI distribution across all 418,078 clean records is frozen as follows:

| Class | Count | Natural % | Cumulative % | Imbalance Ratio vs Majority (S3) |
|---|---|---|---|---|
| **S1** (Immediate) | 24,019 | 5.74% | 5.74% | $9.37 : 1$ |
| **S2** (Emergent) | 139,403 | 33.34% | 39.09% | $1.61 : 1$ |
| **S3** (Urgent) | 225,056 | 53.83% | 92.92% | $1.00 : 1$ (Majority) |
| **S4** (Semi-urgent) | 28,500 | 6.82% | 99.74% | $7.90 : 1$ |
| **S5** (Non-urgent) | 1,100 | 0.26% | 100.00% | $204.60 : 1$ |
| **TOTAL** | **418,078** | **100.00%** | — | — |

```
ESI Class Proportions in Real ED Population:
S3 (Urgent)      [##################################################] 53.83%
S2 (Emergent)    [###############################                   ] 33.34%
S4 (Semi-urgent) [######                                            ]  6.82%
S1 (Immediate)   [#####                                             ]  5.74%
S5 (Non-urgent)  [.                                                 ]  0.26%
```

---

## 8. Dataset Layer Architecture

```
+-------------------------------------------------------------------------+
|                              MASTER LAYER                               |
|                  Raw streaming ingest from MIMIC-IV-ED                  |
|                        N = 425,087 triage events                        |
+-------------------------------------------------------------------------+
                                    │
                                    ▼ (Filter missing ESI / empty CC)
+-------------------------------------------------------------------------+
|                              CLEAN LAYER                                |
|        418,078 verified stays with authentic nurse ESI & clean text     |
|          Physiological bounds checked, missingness flags created        |
+-------------------------------------------------------------------------+
                                    │
                                    ▼ (Subject-grouped Stratified Split)
+-------------------------------------------------------------------------+
|                              SPLIT LAYER                                |
|       Grouped strictly by subject_id (Zero patient leakage across folds)|
|                 Deterministic seed = 42 (70% / 15% / 15%)               |
+-------------------------------------------------------------------------+
        │                                 │                               │
        ▼                                 ▼                               ▼
+───────────────+                 +───────────────+               +───────────────+
|  TRAIN SPLIT  |                 |   VAL SPLIT   |               |  TEST SPLIT   |
| ~292,654 stays|                 | ~62,712 stays |               | ~62,712 stays |
| (Natural Dist)|                 | (Natural Dist)|               | (Natural Dist)|
+───────────────+                 +───────────────+               +───────────────+
        │                                 │                               │
        ▼ (Runtime only)                  │                               │
+───────────────────────+                 │                               │
|   TRAINING SAMPLER    |                 │                               │
| Dynamic batch balance |                 │                               │
| Focal / Class weights |                 │                               │
+───────────────────────+                 │                               │
        │                                 │                               │
        ▼                                 ▼                               ▼
 [Model Optimization]          [Hyperparameter Tuning]         [Final Benchmark Eval]
```

- **Invariant**: The `CLEAN`, `VAL`, and `TEST` datasets stored on disk **ALWAYS preserve the natural unweighted distribution**. No oversampling, undersampling, or synthetic injection is ever baked into the parquet files.

---

## 9. Split Contract & Leakage Prevention

### 9.1 Partition Parameters
- **Splitting Algorithm**: Stratified Group Split (grouped by `subject_id`, stratified on patient primary `triage_level`).
- **Deterministic Seed**: `42`
- **Target Proportions**:
  - **Train**: $\approx 70.0\%$ ($\approx 292,654$ stays, $\approx 143,852$ unique patients)
  - **Validation**: $\approx 15.0\%$ ($\approx 62,712$ stays, $\approx 30,826$ unique patients)
  - **Test**: $\approx 15.0\%$ ($\approx 62,712$ stays, $\approx 30,826$ unique patients)

### 9.2 Strict Partition Invariants
1. **Zero Subject Leakage**:
   $$\text{Subjects}(\text{Train}) \cap \text{Subjects}(\text{Val}) = \emptyset$$
   $$\text{Subjects}(\text{Train}) \cap \text{Subjects}(\text{Test}) = \emptyset$$
   $$\text{Subjects}(\text{Val}) \cap \text{Subjects}(\text{Test}) = \emptyset$$
2. **Deterministic Partition Assignment**: Partition assignment is computed once, hashed, and stored as an explicit categorical column: `split` $\in \{\texttt{"train"}, \texttt{"val"}, \texttt{"test"}\}$.

---

## 10. Extreme Minority Class (S5) Strategy

### 10.1 Statistical Adequacy Analysis
The natural S5 count in MIMIC-IV-ED is **1,100 encounters**.
Under the 70/15/15 subject-grouped split:
- **Train S5**: $\approx 770$ stays
- **Validation S5**: $\approx 165$ stays
- **Test S5**: $\approx 165$ stays

### 10.2 Statistical Representation Assessment
Approximately 165 S5 cases are expected in a 15% test partition. This supports reporting S5 performance, but uncertainty intervals must be reported because S5 remains a rare class.

### 10.3 Policy on S5
- [x] **DO NOT** delete S5 from the taxonomy.
- [x] **DO NOT** invent synthetic S5 cases with generative LLMs.
- [x] **DO NOT** duplicate S5 rows in the master dataset.
- [x] **PRESERVE** authentic S5 clinical examples across all folds.

---

## 11. Balancing Experimentation Plan (Training Runtime Only)

Balancing strategies will be evaluated experimentally during model training. The candidate methods are:

| Strategy | Mechanism | Primary Benefit | Primary Risk | Effect on Calibration |
|---|---|---|---|---|
| **A. Class-Weighted Cross-Entropy** | $w_c = \frac{N}{C \cdot N_c}$ applied in loss function | Simple, penalizes minority errors proportionally | May produce over-confident minority predictions | Shifts output logit intercepts; requires temperature scaling |
| **B. Effective Number of Samples Loss** | $w_c = \frac{1 - \beta}{1 - \beta^{N_c}}$ (Cui et al., $\beta=0.999$) | Smoother penalty curve for massive class disparity | Requires tuning hyperparameter $\beta$ | Better calibration than raw inverse-frequency |
| **C. Focal Loss** | $\text{FL}(p_t) = -\alpha_t (1 - p_t)^\gamma \log(p_t)$ ($\gamma=2.0$) | Focuses gradient on hard clinical examples | May down-weight clean majority examples | Moderate calibration distortion |
| **D. Cost-Sensitive Ordinal Loss** | Penalty matrix $C_{ij} = |i - j|^p$ | Strongly penalizes dangerous errors (e.g. S1 $\rightarrow$ S5) | Complex loss formulation | Aligns model with clinical risk hierarchy |
| **E. Class-Aware Batch Sampler** | Balanced mini-batch sampling during SGD | Ensures every gradient step sees minority examples | Increases training epoch variance | Over-estimates minority prior; requires post-hoc logit adjustment |

---

## 12. Multilingual Strategy

1. **Pure English Supervised Training**: The supervised training foundation is built on genuine English MIMIC-IV-ED data.
2. **Cross-Lingual Zero-Shot Evaluation**: The multilingual encoder (XLM-RoBERTa-large) maps multilingual representations into a shared semantic latent space.
3. **Dedicated OOD Multilingual Test Bench**: Multilingual clinical test benchmarks (e.g. Spanish, Hindi, French translated triage sets) will be maintained as **Out-of-Domain (OOD) evaluation suites** to test zero-shot cross-lingual generalization without altering training ground-truth.

---

## 13. Department Routing Head Decision

### Forensic Finding
- `triage.csv.gz` contains pure emergency intake data (chief complaint and vitals) and **does not contain a primary specialist department routing code**.
- Secondary discharge ICD diagnoses (`diagnosis.csv.gz`) and inpatient service codes (`edstays.hadm_id` $\rightarrow$ `SERVICES`) represent downstream retrospective conclusions, not initial triage routing decisions.

### Frozen Decision
> **The primary supervised task for the MIMIC-IV-ED foundation is 5-class ESI Triage Severity Classification (`S1`–`S5`).**  
> Department routing is decoupled as an auxiliary multi-task head evaluated on datasets with authentic specialist department annotations (e.g. MTSamples, specialty clinic registries). We **DO NOT** manufacture artificial department labels for MIMIC-IV-ED.

---

## 14. Final Dataset Schema Specification

```json
{
  "subject_id": "int64 (Unique patient identifier)",
  "stay_id": "int64 (Unique ED encounter identifier, PRIMARY KEY)",
  "mimic_esi": "int64 (Original MIMIC ESI score: 1, 2, 3, 4, 5)",
  "triage_level": "string (Ordinal triage label: 'S1', 'S2', 'S3', 'S4', 'S5')",
  "chiefcomplaint": "string (Cleaned clinical chief complaint text)",
  "temperature": "float64 (Baseline body temperature in deg F)",
  "heartrate": "float64 (Baseline heart rate in bpm)",
  "resprate": "float64 (Baseline respiratory rate in breaths/min)",
  "o2sat": "float64 (Baseline peripheral SpO2 percentage)",
  "sbp": "float64 (Baseline systolic blood pressure in mmHg)",
  "dbp": "float64 (Baseline diastolic blood pressure in mmHg)",
  "pain": "float64 (Parsed subjective pain score 0-10)",
  "pain_raw": "string (Original raw pain string from triage form)",
  "arrival_transport": "string (Arrival mode: 'WALK IN', 'AMBULANCE', 'HELICOPTER', 'OTHER', 'UNKNOWN')",
  "gender": "string (Patient biological sex: 'M', 'F')",
  "race": "string (Patient reported race/ethnicity)",
  "age": "float64 (Patient age in years at ED presentation)",
  "intime": "string (ISO-8601 ED arrival timestamp)",
  "temperature_is_missing": "bool (Missingness indicator flag)",
  "heartrate_is_missing": "bool (Missingness indicator flag)",
  "resprate_is_missing": "bool (Missingness indicator flag)",
  "o2sat_is_missing": "bool (Missingness indicator flag)",
  "sbp_is_missing": "bool (Missingness indicator flag)",
  "dbp_is_missing": "bool (Missingness indicator flag)",
  "pain_is_missing": "bool (Missingness indicator flag)",
  "split": "string (Partition assignment: 'train', 'val', 'test')",
  "source_dataset": "string ('mimic_iv_ed')",
  "source_version": "string ('2.2')",
  "source_doi": "string ('10.13026/5ntk-km72')"
}
```

---

## 15. Automated Data-Quality Gates

The dataset build engine must execute the following 12 automated validation assertions and **FAIL IMMEDIATELY** if any gate is violated:

1. **Gate 1 (Stay ID Uniqueness)**: $\text{count}(\text{distinct } \texttt{stay\_id}) == \text{total\_rows}$.
2. **Gate 2 (Subject-Stay Integrity)**: Zero duplicate `(subject_id, stay_id)` tuples.
3. **Gate 3 (Valid Target Domain)**: $\forall \text{ rows}, \texttt{triage\_level} \in \{\texttt{"S1"}, \texttt{"S2"}, \texttt{"S3"}, \texttt{"S4"}, \texttt{"S5"}\}$.
4. **Gate 4 (Zero Missing Targets)**: $\text{count}(\texttt{triage\_level} \text{ is NULL}) == 0$.
5. **Gate 5 (Zero Empty Chief Complaints)**: $\text{count}(\text{len}(\text{trim}(\texttt{chiefcomplaint})) < 1) == 0$.
6. **Gate 6 (Physiological Value Range)**: All non-null vitals strictly within clinical bounds ($\text{HR} \in [20, 260]$, $\text{SBP} \in [40, 300]$, $\text{SpO2} \in [50, 100]$).
7. **Gate 7 (Strict Patient Split Isolation)**: $\text{len}(\text{Subjects}(\text{Train}) \cap \text{Subjects}(\text{Test})) == 0$.
8. **Gate 8 (Target Leakage Immunity)**: Verification that `disposition`, `hadm_id`, `outtime`, `diagnosis` are absent from model input features.
9. **Gate 9 (All Classes Represented in All Splits)**: $\forall k \in \{\text{Train}, \text{Val}, \text{Test}\}, \forall c \in \{\text{S1}, \text{S2}, \text{S3}, \text{S4}, \text{S5}\}, \text{Count}(c \text{ in } k) > 0$.
10. **Gate 10 (Exact Row Count Consistency)**: Total processed clean rows must equal $418,078 \pm 50$.
11. **Gate 11 (Cryptographic Hash Verification)**: Source ZIP SHA-256 matches `d17bbf2efe6a4a7e0f29c73b0743e6d2b7fb840e9b1a14f9064f23c70d868fc9`.
12. **Gate 12 (Git Privacy Protection)**: All derived output paths covered by `.gitignore`.

---

## 16. Reproducibility Contract

- **Source Archive**: `C:\Users\bhuta\Downloads\mimic-iv-ed-2.2.zip`
- **Source SHA-256**: `d17bbf2efe6a4a7e0f29c73b0743e6d2b7fb840e9b1a14f9064f23c70d868fc9`
- **Extractor Script**: `scripts/build_mimic_iv_ed.py`
- **Random Seed**: `42`
- **Output Directory**: `data/mimic_iv_ed/` (Gitignored)

---

## 17. Open Decisions & Model Architecture Boundaries

1. **Neural Fusion Architecture Remains Open**:
   - The data input contract is frozen (chief complaint text + structured vitals/demographics).
   - However, the neural architecture is **NOT** frozen by this contract. Whether the final model is (A) text-only XLM-RoBERTa, (B) XLM-RoBERTa + MLP tabular fusion, or (C) cross-attention multimodal fusion will be evaluated through explicit comparative experiments in the modeling phase.
2. **Department-Routing Task Decoupled**:
   - The primary MIMIC-IV-ED experiment is strictly: $\text{INPUT} \rightarrow \text{ESI } 1\text{–}5$.
   - The specialist-routing task remains a separate future dataset/task and is not coupled to this dataset.

---

```
========================================================================
DATASET FOUNDATION:
MIMIC-IV-ED v2.2

PRIMARY TARGET:
MIMIC ESI ACUITY 1–5

STATUS:
DATASET CONTRACT DESIGN — NO TRAINING DATA MODIFIED
========================================================================
```
