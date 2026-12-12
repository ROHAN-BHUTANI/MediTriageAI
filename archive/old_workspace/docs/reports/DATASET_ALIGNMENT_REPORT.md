# MediTriageAI Dataset Alignment & Integration Blueprint

This document outlines the unified data strategy and ingestion blueprint for integrating the newly acquired datasets into the MediTriageAI pipeline without disrupting the existing architecture. 

## 1. Field Analysis & Unified Schema Design

Based on the forensic audit, the datasets contain varied formats (Parquet, TXT, JSONL) and domains (Q&A, ED Tabular, raw conversations). To standardize them for training and evaluation without rewriting the downstream execution engine, we will implement the following **Common Schema**:

### Proposed Common Schema (`UnifiedPatientRecord`)

| Field | Type | Requirement | Description |
|---|---|---|---|
| `patient_id` | `str` | Optional | Unique identifier (e.g., NHAMCS RESID or synthetic hash) |
| `complaint_text` | `str` | **Mandatory** | The core patient narrative, symptom description, or dialogue |
| `demographics` | `dict` | Optional | Nested fields: `age`, `sex`, `race` (used heavily by NHAMCS) |
| `specialist_label` | `str` | Optional | Mapped to MediTriageAI Department Code (e.g., `ORTHO`, `CARDIO_PULM`) |
| `severity_label` | `int` | Optional | Mapped to Acuity/Severity (e.g., ESI 1-5) |
| `diagnosis` | `str` | Optional | Final clinical diagnosis |
| `source_dataset`| `str` | **Mandatory** | Provenance tracking (e.g., `nhamcs_ed`, `pmc_patients`) |
| `language` | `str` | **Mandatory** | `en` or `en-hi` (for L3Cube) |
| `metadata` | `dict` | Optional | Original unmapped fields, QA instructions, etc. |

---

## 2. Taxonomy Mappings

The existing `specialty_mapping.py` defines 13 core departments. We will map incoming datasets to this taxonomy. 

### NHAMCS-ED
* **Specialist Label:** Hardcoded to `ED` (Emergency Medicine).
* **Severity Label:** Mapped directly from the NHAMCS `IMMED` (Immediacy/ESI) field (1: Resuscitation to 5: Non-Urgent).

### ChatDoctor (HealthCareMagic & iCliniq)
* **Specialist Label:** These datasets lack explicit taxonomy headers. We will assign `GEN_MED` as a base fallback, and during the enrichment phase (if applicable), we can use a zero-shot classifier to route them.
* **Complaint Text:** Mapped from `input`.

### PMC-Patients
* **Specialist Label:** None (Unsupervised).
* **Complaint Text:** Mapped from the patient summary/notes.

### Medical Meadow MedQA
* **Specialist Label:** Mapped dynamically based on the medical subject heading (if parsable), otherwise `GEN_MED`.

> **Taxonomy Uncertainty:** ChatDoctor and MedDialog do not have clean department labels. They will be mapped to `GEN_MED` by default unless we implement an LLM-based automatic annotator in a later stage.

---

## 3. Modular Ingestion Strategy (Adapters)

We will adhere strictly to the rule: *Reuse the existing dataset loader architecture wherever possible. Prefer lightweight adapters over rewriting loaders.*

We will introduce a **Dataset Adapter Pattern**. A single base `DatasetAdapter` class will yield `UnifiedPatientRecord` objects.

**Minimum New Adapters Required (4):**
1. `NHAMCSAdapter`: Pandas-based loader for tabular `.csv` files, extracting specific acuity columns.
2. `ChatDoctorAdapter`: JSON/Parquet loader merging `instruction`, `input`, and `output` into a conversational block or just extracting `input` as the complaint.
3. `PMCPatientsAdapter`: Batch loader for massive `.csv` texts, streaming records to avoid OOM errors.
4. `L3CubeAdapter`: Plain text `.txt` line-by-line reader for Hinglish data.

*MedDialog and MedQA can reuse the `ChatDoctorAdapter` or `L3CubeAdapter` logic with minor parametrization.*

---

## 4. Dataset Roles & Integration Order

Every dataset serves a specific, non-overlapping purpose in the model lifecycle.

| Dataset | Assigned Role | Justification |
|---|---|---|
| **NHAMCS ED** | **Primary Training** (Severity) | The absolute ground truth for ESI acuity triage. |
| **ChatDoctor HealthCareMagic** | **Primary Training** (Routing) | Massive conversational data for specialist routing tuning. |
| **ChatDoctor iCliniq** | **Secondary Training** | Higher quality, doctor-verified conversations for fine-tuning. |
| **L3Cube Code Mixed** | **Auxiliary** (Hinglish) | Essential for robustness against colloquial and code-mixed inputs. |
| **PMC-Patients** | **Continued Pretraining** | Massive scale; ideal for domain adaptation of the base LLM, not instruction tuning. |
| **MedDialog-EN** | **Pretraining / Auxiliary** | Unstructured dialogues. Too noisy for primary instruction tuning without heavy filtering. |
| **Medical Meadow MedQA** | **Evaluation Only** | Standardized USMLE questions. Strictly reserved for benchmarking to prevent data leakage. |

### Integration Order
1. **NHAMCS ED** (Highest clinical value, tabular, easiest to validate).
2. **ChatDoctor / iCliniq** (Core NLP training).
3. **L3Cube** (Robustness testing).
4. **PMC-Patients / MedDialog** (Deferred to pretraining infrastructure phase).

---

## 5. Engineering Effort & Risks

* **Expected Engineering Effort:** Low to Medium. Developing the 4 lightweight adapters will require minimal code and no changes to the existing `DatasetEnrichmentEngine` or `Trainer` classes, provided the adapters correctly yield the `UnifiedPatientRecord`.
* **Risks:** 
  * *Data Leakage:* MedQA must be strictly isolated to the evaluation split.
  * *Missing Labels:* Conversational datasets lack explicit triage severities and departments.
* **Recommendations:** Implement the `UnifiedPatientRecord` schema in `src/data_pipeline.py` first, then build the `NHAMCSAdapter` to validate the pipeline before touching the conversational datasets.
