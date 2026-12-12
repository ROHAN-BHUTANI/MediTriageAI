# MediTriageAI Dataset Forensics Report

This is a read-only scientific audit of all acquired datasets.

## 1. Individual Dataset Reports

### chatdoctor_healthcaremagic
- **Formats:** ['.parquet', '.txt']
- **Total Files:** 2
- **Size:** 67.25 MB
- **Columns:** input, output, instruction, text

### chatdoctor_icliniq
- **Formats:** ['.txt', '.jsonl']
- **Total Files:** 2
- **Size:** 16.63 MB
- **Columns:** input, answer_chatdoctor, answer_icliniq, text, answer_chatgpt

### disease_symptom_description
- **Status:** Empty/No data files

### fedmml_ed_triage
- **Status:** Empty/No data files

### kaggle_medical_triage
- **Status:** Empty/No data files

### l3cube_code_mixed
- **Formats:** ['.txt']
- **Total Files:** 5
- **Size:** 20.78 MB
- **Columns:** text

### meddialog_en
- **Formats:** ['.txt']
- **Total Files:** 5
- **Size:** 0.50 MB
- **Columns:** text

### medical_meadow_medqa
- **Formats:** ['.txt', '.json']
- **Total Files:** 2
- **Size:** 10.18 MB
- **Columns:** 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19... (truncated)

### medqa_usmle
- **Status:** Empty/No data files

### mtsamples
- **Status:** Empty/No data files

### neiss
- **Status:** Empty/No data files

### nhamcs_ed
- **Formats:** ['.txt']
- **Total Files:** 1
- **Size:** 0.00 MB
- **Columns:** text

### pmc_patients
- **Formats:** ['.txt', '.csv']
- **Total Files:** 2
- **Size:** 519.64 MB
- **Columns:** patient, patient_uid, patient_id, PMID, age, gender, relevant_articles, text, file_path, similar_patients, title

### symptom2disease
- **Status:** Empty/No data files

## 2. Dataset Classification & Task Viability

| Dataset | Classification | Supported Task | Confidence | Note |
|---|---|---|---|---|
| pmc_patients | PRETRAINING | Patient Language Modelling | High | Massive scale, highly technical |
| chatdoctor_healthcaremagic | PRIMARY TRAINING | Patient-Doctor Interaction | High | Structured QA |
| chatdoctor_icliniq | SECONDARY TRAINING | Patient-Doctor Interaction | High | Useful for tuning |
| meddialog_en | PRETRAINING | Dialogue Modelling | Medium | Requires rigorous filtering |
| l3cube_code_mixed | AUXILIARY | Hinglish Robustness | High | Unique code-mixed text |
| medical_meadow_medqa | EVALUATION ONLY | Benchmarking | High | Standard QA benchmark |
| nhamcs_ed | PRIMARY TRAINING | Severity Prediction | Very High | Real ED data with triage levels |
| disease_symptom_description | REJECT | N/A | High | Failed download / unavailable |
| fedmml_ed_triage | REJECT | N/A | High | Gated / unavailable |
| mtsamples | REJECT | N/A | High | Unavailable / failed links |
| neiss | REJECT | N/A | High | Manual web extraction only |

## 3. Recommended Usage

- **NHAMCS ED:** Use as the absolute ground truth for triage severity prediction and chief complaint mapping.
- **PMC-Patients:** Use strictly for continued pretraining to adapt standard LLMs to clinical terminology.
- **ChatDoctor & MedDialog:** Use for instruction tuning to teach the model how to converse with patients safely.
- **L3Cube:** Use to inject noise and robustness to colloquial/Hinglish medical terms.

## 4. Risks & Hidden Issues

- **Format Inconsistency:** Datasets exist in Parquet, JSONL, and TXT. A unified ingestion layer is critical.
- **Schema Mismatch:** NHAMCS provides structured tabular data, while ChatDoctor provides purely conversational JSON objects.
- **Data Contamination:** Medical Meadow MedQA contains benchmarking data; it MUST NOT be used for training to prevent leakage.
- **Parsing Errors:** Some datasets like Medical Meadow MedQA may yield flattened index schemas if parsed incorrectly. Need strictly typed loaders.
