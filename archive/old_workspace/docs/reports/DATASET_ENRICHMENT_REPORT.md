# DATASET ENRICHMENT REPORT
**Phase: Scientific Read-Only Analysis**

## Phase 1: Dataset Audit
An extensive forensic audit was performed across the integrated datasets. The following datasets inherently **lack** specific clinical supervision signals:

| Dataset | Specialist Labels | Severity Labels | Diagnosis Labels | Structured Metadata |
| :--- | :---: | :---: | :---: | :--- |
| **ChatDoctor (HealthCareMagic)** | ❌ Missing | ❌ Missing | ❌ Missing | `instruction`, `input`, `output` |
| **ChatDoctor (iCliniq)** | ❌ Missing | ❌ Missing | ❌ Missing | `input`, `answer_icliniq`, etc. |
| **L3Cube Code Mixed** | ❌ Missing | ❌ Missing | ❌ Missing | None (Unstructured TXT) |
| **PMC-Patients** | ❌ Missing | ❌ Missing | ❌ Missing | `age`, `gender`, `PMID` |
| **Medical Meadow MedQA** | ❌ Missing | ❌ Missing | ❌ Missing | `instruction`, `input`, `output` |
| **NHAMCS ED** | Implicit (`ED`) | ✅ Present | ✅ Present | `AGE`, `SEX`, `IMMED`, ICD Codes |

---

## Phase 2 & 3: Metadata to Supervision Mapping
*Rule: Do NOT invent labels. Use only information present in the datasets.*

1. **ChatDoctor / iCliniq / MedQA / L3Cube**:
   - **Analysis**: These datasets consist entirely of text inputs and outputs (or conversational turns). There is absolutely no metadata indicating clinical specialty, urgency, or ICD mappings within the downloaded files.
   - **Mapping Rule**: None possible. The current fallback of `GEN_MED` and `Severity 2 (Moderate)` is a technical necessity for batching, not a clinically meaningful label.

2. **PMC-Patients**:
   - **Analysis**: Contains rich demographic data (`age`, `gender`) and PubMed IDs (`PMID`).
   - **Mapping Rule**: None possible without external network queries. Demographics alone cannot deterministically predict specialist routing or severity without severe bias.

3. **NHAMCS ED**:
   - **Analysis**: Contains extensive categorical metadata.
   - **Mapping Rule (Existing)**: 
     - *Severity*: The `IMMED` field (Acuity 1-5) maps deterministically to `severity_label`. **Confidence: HIGH**.
     - *Specialist*: Implicitly deterministic to Emergency Department (`ED`). **Confidence: HIGH**.

---

## Phase 4: Role Determination for Unlabeled Datasets
Datasets lacking explicit clinical labels (ChatDoctor, iCliniq, PMC-Patients, MedQA, L3Cube) **MUST NOT** be used to train the primary classification heads (Specialist and Severity). Doing so would artificially inflate the `GEN_MED` and moderate-severity class priors, destroying the model's calibration for triage.

**Recommended Roles:**
- **Pretraining Only (Masked Language Modeling)**: Excellent for domain adaptation and clinical vocabulary acquisition.
- **Auxiliary Only (Contrastive Learning / Generative)**: Useful for representation learning where explicit labels are not required.

---

## Phase 5: Enrichment Summary & Expected Impact

### Label Coverage
- **Before Enrichment Phase**: NHAMCS & MTSamples provide 100% of the clinically valid triage supervision. The remaining conversational datasets provide 0%.
- **After Enrichment Phase**: Coverage remains unchanged. Since we are strictly prohibited from fabricating supervision or guessing labels via LLMs, zero new valid labels were synthesized.

### Taxonomy Mapping Quality
- `NHAMCS -> ED/Acuity`: 100% Deterministic and high quality.
- `Conversational Datasets -> GEN_MED`: 0% Deterministic. This is a structural placeholder, not a clinical truth.

### Crucial Directives for Training Phase
1. **Never supervise specialist prediction** using: ChatDoctor, iCliniq, MedQA, L3Cube, PMC-Patients.
2. **Never supervise severity prediction** using: ChatDoctor, iCliniq, MedQA, L3Cube, PMC-Patients.
3. The loss functions in `EmergentPathTriageModel` MUST be updated to mask or ignore the loss for these datasets during supervised classification, OR the datasets must be strictly diverted to an unsupervised learning pipeline.
