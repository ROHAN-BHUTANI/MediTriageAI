# TRAINING STRATEGY REPORT
**Phase: Machine Learning Architecture Audit & Design Review**

## Phase 1: Current Pipeline Inspection
An audit of `scripts/train.py`, `src/dataset.py`, and `src/model.py` reveals the following current state:
- **Loaders**: Data is ingested via `load_split_rows` and wrapped in `MediTriageDataset`. Batched by PyTorch `DataLoader`.
- **Samplers**: `WeightedRandomSampler` is applied to the `train` split. Crucially, it calculates weights based strictly on the inverse frequency of **Severity Labels**, leaving Specialist Labels completely unstratified.
- **Batching**: Fixed mini-batch size (`32`), with multiprocessing workers and pinned memory for GPU efficiency.
- **Losses**: Uses a `JointLoss` which computes a weighted sum of CrossEntropy for `specialist` and `severity`.
- **Objectives**: Pure supervised multi-task classification.

---

## Phase 2: Dataset Role Assignments
*Based on the Dataset Enrichment Report.*

| Dataset | Role | Justification |
| :--- | :--- | :--- |
| **MTSamples** | Supervised Specialist & Severity | Contains validated ground-truth labels. |
| **NHAMCS ED** | Supervised Specialist & Severity | Contains explicit severity (`IMMED`) and implicit specialist (`ED`). |
| **ChatDoctor / iCliniq** | Masked Language Modeling (MLM) | Patient colloquialisms & doctor reasoning. Lacks triage labels. |
| **PMC-Patients** | Masked Language Modeling (MLM) | Complex clinical terminology. Lacks triage labels. |
| **L3Cube** | MLM / Continued Pretraining | Essential for Hindi-English code-mixed linguistic representations. Lacks triage labels. |

**Critical Finding**: Datasets assigned to MLM *must not* participate in supervised specialist or severity prediction. Doing so forces the model to learn the artificial fallback label (`GEN_MED`), completely destroying calibration.

---

## Phase 3: Required Pipeline Modifications
The current pipeline explicitly requires ground-truth specialist and severity targets for every record and does not support MLM. To safely utilize the integrated datasets, the following **minimal modifications** are required:

1. **Dataset Masks**: Introduce a `has_triage_labels` boolean flag to `UnifiedPatientRecord` and `MediTriageDataset`.
2. **Loss Masking**: Update `apply_loss_hook` and `JointLoss` in `src/model.py` to zero out CrossEntropy classification loss for records where `has_triage_labels == False`.
3. **Auxiliary Objective Integration**: Add a standard Masked Language Modeling (MLM) objective to the training step to compute loss strictly over the unlabeled text records.
4. **Sampler Update**: Modify the `WeightedRandomSampler` to weight by a composite of `(Specialty, Severity)` rather than Severity alone, to prevent majority classes from starving minority specialists.

---

## Phase 4: Class & Domain Balance Evaluation
- **Class Imbalance**: Currently, the sampler completely ignores Specialist imbalance. If unchecked, the model will collapse toward `GEN_MED` and `ED`.
- **Dataset Imbalance**: PMC-Patients and ChatDoctor total >300k rows. NHAMCS and MTSamples total ~25k rows. If mixed natively, the supervised signal will be diluted by a factor of 10x by the unsupervised records.
- **Domain Imbalance**: Colloquial syntax (ChatDoctor) vs. dense clinical shorthand (NHAMCS).

**Recommended Sampling Strategy**:
Implement **Domain-Separated Batching**. Do not mix labeled triage data and unlabeled MLM data in the same mini-batch. Alternate batches (e.g., 1 batch Supervised Triage -> 1 batch MLM) to keep gradient updates stable and prevent catastrophic forgetting of clinical syntax.

---

## Phase 5: Curriculum Design
To maximize clinical triage performance while leveraging the massive scale of the new datasets without catastrophic forgetting, training must be staged sequentially:

### Stage 1: Domain Adaptation (Continued Pretraining)
- **Data**: ChatDoctor, iCliniq, PMC-Patients, L3Cube.
- **Objective**: Masked Language Modeling (MLM) only.
- **Goal**: Teach the base encoder medical terminology, colloquial patient complaints, and code-mixing syntax. 

### Stage 2: Supervised Triage Head Initialization
- **Data**: NHAMCS ED, MTSamples.
- **Objective**: Supervised `JointLoss` (Specialist + Severity).
- **Goal**: Freeze the language encoder (learned in Stage 1). Train *only* the classification heads to align them to the clinical ontology without distorting the encoder representations.

### Stage 3: End-to-End Fine Tuning
- **Data**: NHAMCS ED, MTSamples.
- **Objective**: Supervised `JointLoss` (Specialist + Severity).
- **Goal**: Unfreeze the entire network. Train end-to-end with a minimal learning rate (e.g., `1e-5`) to finalize the routing logic.

### Stage 4: Rigorous Evaluation
- **Data**: Held-out split of MTSamples & NHAMCS.
- **Objective**: Accuracy, Macro-F1, and Adjacent Error Rate.
- **Goal**: Validate clinical safety before deployment.
