# MediTriageAI — Phase 2: Model / Dataset Compatibility Audit

**Specification Baseline**: `v1.0.0-FROZEN`  
**Dataset Foundation**: MIMIC-IV-ED v2.2 (`data/mimic_iv_ed/splits/`)  
**Clean Population**: 418,084 Emergency Department encounters  
**Audit Purpose**: Read-only technical verification of model, pipeline, loss, metric, and data compatibility pre-training.  
**Audit Status**: COMPLETE  
**Dataset Status**: FROZEN  
**Training Status**: NOT STARTED  
**Model Code Status**: UNMODIFIED  

---

## Executive Summary & Core Verdict

| Audit Dimension | Core Finding | Action Required Prior to Baseline Run |
|---|---|---|
| **Can Current Model Train Text-Only on MIMIC-IV-ED?** | **YES (Without Architectural Modification)** | None to model architecture (`MediTriageTransformer`) |
| **Model Classification Head** | 5-class Severity Head (`S1`–`S5`) is mathematically identical to MIMIC ESI 1–5 | None |
| **Department Routing Head** | MIMIC-IV-ED has no valid triage-time department label | Mask department head loss via `labels_specialist = -1` (`ignore_index=-1`) |
| **Input Data Interface** | Current model is strictly **TEXT-ONLY** (`chiefcomplaint` $\rightarrow$ XLM-R) | None to model; schema alias (`chiefcomplaint` $\rightarrow$ `raw_text`) in data loader |
| **Structured Clinical Features** | Vitals/demographics present in dataset but ignored by text model | Propose multimodal MLP fusion extension for future Phase 3 |
| **Class Imbalance Handling** | Focal Loss, Class Weights, and Samplers exist in codebase but are unconfigured | Keep dormant for Baseline Experiment A (Natural Distribution) |
| **Evaluation & Metrics** | Per-class $F_1$, Macro $F_1$, Balanced Accuracy, and Confusion Matrix are supported | Retain Macro $F_1$ and Balanced Accuracy as primary metrics |

---

## 1. Current Model Inspection

Forensic inspection of [src/model.py](file:///c:/Users/bhuta/Desktop/MediTriageAI_Data_Engine/src/model.py), [meditriage/training/trainer.py](file:///c:/Users/bhuta/Desktop/MediTriageAI_Data_Engine/meditriage/training/trainer.py), and [models/base_model.py](file:///c:/Users/bhuta/Desktop/MediTriageAI_Data_Engine/models/base_model.py):

```
                        ┌──────────────────────────────────────────────┐
                        │   XLM-RoBERTa Backbone (xlm-roberta-base)   │
                        │        Input: [input_ids, attention_mask]    │
                        └──────────────────────┬───────────────────────┘
                                               │
                                     [CLS] Hidden State
                                       (Shape: [B, 768])
                                               │
                                    Dropout (p = 0.1)
                                               │
                        ┌──────────────────────┴───────────────────────┐
                        │                                              │
                        ▼                                              ▼
          ┌───────────────────────────┐                  ┌───────────────────────────┐
          │     Specialist Head       │                  │       Severity Head       │
          │  Linear(768 -> 13 classes)│                  │  Linear(768 -> 5 classes) │
          └─────────────┬─────────────┘                  └─────────────┬─────────────┘
                        │                                              │
                        ▼                                              ▼
           Specialist Logits [B, 13]                       Severity Logits [B, 5]
```

### Architectural Specifications

- **Encoder Backbone**: HuggingFace `XLMRobertaModel` / `AutoModel.from_pretrained("xlm-roberta-base")` (768 hidden dimensions, 12 layers, 12 attention heads, ~125M parameters).
- **Tokenizer**: SentencePiece BPE tokenizer (`AutoTokenizer.from_pretrained("xlm-roberta-base")`, vocabulary size: 250,002).
- **Classification Heads**:
  1. `classifier_specialist`: `nn.Linear(768, 13)` across 13 clinical departments defined in [src/model.py:9-23](file:///c:/Users/bhuta/Desktop/MediTriageAI_Data_Engine/src/model.py#L9-L23) (`SPECIALIST_CLASSES`).
  2. `classifier_severity`: `nn.Linear(768, 5)` across 5 triage acuity levels defined in [src/model.py:24](file:///c:/Users/bhuta/Desktop/MediTriageAI_Data_Engine/src/model.py#L24) (`SEVERITY_LABELS = ["S1", "S2", "S3", "S4", "S5"]`).
- **Number of Output Classes**: 13 (specialist) and 5 (severity).
- **Expected Input Fields**:
  - `input_ids`: `torch.Tensor` of shape `[batch_size, max_length]`, dtype `torch.long`.
  - `attention_mask`: `torch.Tensor` of shape `[batch_size, max_length]`, dtype `torch.long`.
  - `labels_specialist`: `torch.Tensor` of shape `[batch_size]`, dtype `torch.long`.
  - `labels_severity`: `torch.Tensor` of shape `[batch_size]`, dtype `torch.long`.
- **Loss Function**:
  - [src/model.py:114-150](file:///c:/Users/bhuta/Desktop/MediTriageAI_Data_Engine/src/model.py#L114-L150) (`JointLoss`):
    $$\mathcal{L}_{\text{joint}} = \alpha \cdot \mathcal{L}_{\text{specialist}} + \beta \cdot \mathcal{L}_{\text{severity}}$$
    where $\mathcal{L}$ utilizes `FocalLoss(gamma=2.0, ignore_index=-1)` with default $\alpha=1.0, \beta=1.2$.
  - [meditriage/training/losses.py:110-167](file:///c:/Users/bhuta/Desktop/MediTriageAI_Data_Engine/meditriage/training/losses.py#L110-L167) (`MultiTaskLoss`): supports `cross_entropy`, `weighted_cross_entropy`, `focal`, and `focal_ordinal`.
- **Class Weighting Mechanism**: `JointLoss` accepts `specialist_class_weights` and `severity_class_weights` `torch.Tensor` tensors.
- **Sampler & Batch Construction**: PyTorch standard `DataLoader(shuffle=True)` or `DistributedSampler` (`train_ddp.py:75`). Batch size defaults to 32, with fixed-length padding (`padding="max_length"`).

---

## 2. Actual Current Input Trace

Exact trace of data flow through the existing repository codebase:

```
[1] DATASET PARQUET / CSV
    │  File: data/mimic_iv_ed/splits/train.parquet
    │  Raw Columns: chiefcomplaint, temperature, heartrate, resprate, o2sat, sbp, dbp, pain, arrival_transport, gender, race, age, triage_level, mimic_esi
    ▼
[2] DATASET LOADER (src/dataset.py:load_split_rows)
    │  - pd.read_parquet(dataset_path)
    │  - Calls src/schema.py:validate_and_translate_schema(df)
    │  - Drops rows where raw_text is null (dropna)
    │  - Maps 'triage_level' via sev_map: {"S1": 0, "S2": 1, "S3": 2, "S4": 3, "S5": 4}
    │  - Maps 'department' via spec_map: NaN / None -> -1 (ignore_index)
    │  - Emits List[Dict] with key "text": df_split["raw_text"]
    ▼
[3] DATASET CLASS (src/dataset.py:MediTriageDataset.__getitem__)
    │  - Reads row["text"]
    │  - Calls tokenizer(row["text"], truncation=True, padding="max_length", max_length=128, return_tensors="pt")
    │  - Returns: {"input_ids", "attention_mask", "labels_specialist": -1, "labels_severity": y_sev, "id", "split", "dataset_source", "language"}
    ▼
[4] COLLATOR / DATALOADER (torch.utils.data.DataLoader)
    │  - Batches tensors to input_ids: [32, 128], attention_mask: [32, 128], labels_severity: [32], labels_specialist: [32]
    ▼
[5] MODEL FORWARD (src/model.py:MediTriageTransformer.forward)
    │  - encoder_output = encoder(input_ids, attention_mask)
    │  - cls_rep = dropout(encoder_output.last_hidden_state[:, 0, :])
    │  - specialist_logits = classifier_specialist(cls_rep)  # [32, 13]
    │  - severity_logits = classifier_severity(cls_rep)      # [32, 5]
    ▼
[6] LOSS COMPUTATION (src/model.py:JointLoss.forward)
    │  - specialist_loss = FocalLoss(specialist_logits, labels_specialist)  # Evaluates to 0.0 because all labels are -1 (ignore_index)
    │  - severity_loss = FocalLoss(severity_logits, labels_severity)        # Active supervised loss
    │  - joint_loss = 1.0 * 0.0 + 1.2 * severity_loss = 1.2 * severity_loss
```

### Input Categorization Verdict
**Option A: Chief Complaint Text Only.**  
The current model processes **only** textual input (`chiefcomplaint`). All structured vitals, triage measurements, transport indicators, and demographic features are completely bypassed.

---

## 3. Text Input & Tokenizer Interface

| Attribute | Specification | Repository Verification | Compatibility Status |
|---|---|---|---|
| **Text Column Source** | `chiefcomplaint` in MIMIC-IV-ED | [docs/MIMIC_IV_ED_FINAL_INTEGRITY_REVIEW.md:179](file:///c:/Users/bhuta/Desktop/MediTriageAI_Data_Engine/docs/MIMIC_IV_ED_FINAL_INTEGRITY_REVIEW.md#L179) | Compatible (requires column name alias) |
| **Tokenizer Architecture** | SentencePiece / BPE | `AutoTokenizer.from_pretrained("xlm-roberta-base")` ([models/base_model.py:88](file:///c:/Users/bhuta/Desktop/MediTriageAI_Data_Engine/models/base_model.py#L88)) | Fully Compatible |
| **Max Sequence Length** | 128 tokens (config) / 64 tokens (script) | [configs/production_xlm_roberta.yaml:39](file:///c:/Users/bhuta/Desktop/MediTriageAI_Data_Engine/configs/production_xlm_roberta.yaml#L39), [scripts/train.py:79](file:///c:/Users/bhuta/Desktop/MediTriageAI_Data_Engine/scripts/train.py#L79) | 100% text coverage (MIMIC P99 is 39 chars / ~6 words) |
| **Truncation Policy** | `truncation=True` | [src/dataset.py:28](file:///c:/Users/bhuta/Desktop/MediTriageAI_Data_Engine/src/dataset.py#L28) | Active & Safe |
| **Padding Policy** | `padding="max_length"` | [src/dataset.py:29](file:///c:/Users/bhuta/Desktop/MediTriageAI_Data_Engine/src/dataset.py#L29) | Active & Safe |
| **Empty Text Handling** | Drop empty / whitespace strings | Clean dataset excluded all 16 empty complaints; [src/schema.py:71](file:///c:/Users/bhuta/Desktop/MediTriageAI_Data_Engine/src/schema.py#L71) masks `notna()` | 0 empty rows in clean split |

---

## 4. Structured Clinical Features & Multimodal Extension

### Explicit Status
$$\mathbf{CURRENT\ MODEL\ =\ TEXT-ONLY}$$

The existing transformer architecture cannot consume numerical vitals or tabular categorical fields.

### Available Structured Features in MIMIC-IV-ED

| Feature Category | Columns in Clean Parquet | Missingness Rate ($N=418,084$) | Training Split Median Value |
|---|---|---|---|
| **Continuous Vitals** | `temperature`, `heartrate`, `resprate`, `o2sat`, `sbp`, `dbp`, `pain` | 2.46% – 7.53% | `temp=98.0, hr=84.0, rr=18.0, o2=99.0, sbp=133.0, dbp=77.0, pain=4.0` |
| **Missingness Flags** | `temperature_is_missing` .. `pain_is_missing` | 0.00% (Boolean) | 7 binary indicators |
| **Categorical Intake** | `arrival_transport` (AMBULANCE, WALK IN, etc.) | 0.00% | Discrete categorical |
| **Demographics** | `gender`, `race` | 0.00% | Discrete categorical |
| **Age** | `age` | 100.00% missing | N/A (unlinked in MIMIC-IV-ED) |

### Minimum Architectural Extension for Multimodal Experiment (Design Proposal Only — Not Implemented)

```
                            ┌──────────────────────────────────────────────┐
                            │            Chief Complaint Text              │
                            └──────────────────────┬───────────────────────┘
                                                   │
                                            XLM-RoBERTa [CLS]
                                            (Shape: [B, 768])
                                                   │
   ┌─────────────────────────────────────────┐     │
   │ Normalized Vitals (7)                   │     │
   │ Missingness Flags (7)                   │     │
   │ Categorical Embeddings (Transport, Dem) │     │
   └────────────────────┬────────────────────┘     │
                        │                          │
                 Tabular MLP (128)                 │
                 (Shape: [B, 128])                 │
                        │                          │
                        └─────────────┬────────────┘
                                      │
                         Concatenation / Fusion Layer
                              (Shape: [B, 896])
                                      │
                         Multimodal Classification Head
                           Linear(896 -> 5 classes)
                                      │
                                      ▼
                           Severity Logits [B, 5]
```

1. **Tabular Feature Encoder**:
   - Numerical vector: 7 standardized vitals (imputed with training medians).
   - Missingness vector: 7 binary indicators.
   - Categorical embeddings: `nn.Embedding` for `arrival_transport` (dim 16), `gender` (dim 4), `race` (dim 16).
   - Tabular MLP: `Linear(43, 128) -> LayerNorm -> GELU -> Dropout(0.1) -> Linear(128, 128)`.
2. **Multimodal Fusion**:
   - Concatenate text CLS representation ($768$) and tabular representation ($128$) to yield an $896$-dimensional multimodal patient representation.
   - Multimodal Triage Head: `Linear(896, 5)` mapping to `S1`–`S5`.

---

## 5. Target Verification & Label Bijectivity

Verification of 5-class target mapping across the training and evaluation pipeline:

| Triage Class | Clinical Acuity Definition | MIMIC-IV-ED `mimic_esi` | Canonical `triage_level` | Model Integer Target Index | Loss & Metric Label |
|---|---|---|---|---|---|
| **S1** | Resuscitation / Immediate | `1` | `'S1'` | `0` | Class 0 |
| **S2** | Emergent | `2` | `'S2'` | `1` | Class 1 |
| **S3** | Urgent | `3` | `'S3'` | `2` | Class 2 |
| **S4** | Semi-urgent | `4` | `'S4'` | `3` | Class 3 |
| **S5** | Non-urgent | `5` | `'S5'` | `4` | Class 4 |

- **Label Encoding**: Exact zero-indexed contiguous integer array $\in \{0, 1, 2, 3, 4\}$ produced by `src/dataset.py:79-85` (`sev_map`).
- **Class Ordering**: Strictly natural ordinal sequence $[S1, S2, S3, S4, S5]$.
- **Loss Compatibility**: Fully compatible with PyTorch `nn.CrossEntropyLoss`, `FocalLoss`, and `FocalOrdinalLoss`.
- **Confusion Matrix Ordering**: Row $i$ = Ground Truth $S_{i+1}$, Column $j$ = Model Prediction $S_{j+1}$.

---

## 6. Imbalance Handling Audit

Audit of existing imbalance mitigation mechanisms in the codebase:

| Mechanism | Codebase Location | Current Status | Description |
|---|---|---|---|
| **Class Weights in Loss** | [src/model.py:119](file:///c:/Users/bhuta/Desktop/MediTriageAI_Data_Engine/src/model.py#L119), [meditriage/training/losses.py:51-70](file:///c:/Users/bhuta/Desktop/MediTriageAI_Data_Engine/meditriage/training/losses.py#L51-L70) | **Implemented / Inactive** | `WeightedCrossEntropyLoss` and `JointLoss(severity_class_weights=...)` accept inverse-frequency weights. |
| **Focal Loss** | [src/model.py:75-112](file:///c:/Users/bhuta/Desktop/MediTriageAI_Data_Engine/src/model.py#L75-L112), [meditriage/training/losses.py:10-49](file:///c:/Users/bhuta/Desktop/MediTriageAI_Data_Engine/meditriage/training/losses.py#L10-L49) | **Implemented / Active in JointLoss** | $(1 - p_t)^\gamma \cdot \text{CE}(p_t, y)$ downweights easy well-classified samples ($\gamma=2.0$). |
| **Focal Ordinal Loss** | [meditriage/training/losses.py:71-108](file:///c:/Users/bhuta/Desktop/MediTriageAI_Data_Engine/meditriage/training/losses.py#L71-L108) | **Implemented / Configurable** | Combines focal loss with quadratic ordinal penalty $|\hat{y} - y|^2$ for clinical distance. |
| **Weighted Sampler** | `torch.utils.data.WeightedRandomSampler` | **Available via PyTorch** | Not currently active in default DDP script (`train_ddp.py`). |
| **Stratified Subsampling** | [src/sampling.py:7-121](file:///c:/Users/bhuta/Desktop/MediTriageAI_Data_Engine/src/sampling.py#L7-L121) | **Implemented / Available** | `create_stratified_subset` with minority guarantee for pilot subsets. |
| **Effective-Number Weighting** | Mathematical formulation ($\frac{1 - \beta}{1 - \beta^{N_c}}$) | **Formulated** | Configurable via loss class weights. |

---

## 7. Critical S5 Minority Class Audit

### Population Statistics in MIMIC-IV-ED

$$\text{Total S5 Stays} = 1,099 \quad (0.2629\% \text{ of Clean Dataset})$$
$$\text{Train S5} = 769 \quad \mid \quad \text{Val S5} = 165 \quad \mid \quad \text{Test S5} = 165$$

### Evaluation Reporting Capability

| Metric | Repository Support | Implementation Source |
|---|---|---|
| **S5 Precision** | **YES** | [meditriage/training/metrics.py:148](file:///c:/Users/bhuta/Desktop/MediTriageAI_Data_Engine/meditriage/training/metrics.py#L148), [src/metrics.py:188](file:///c:/Users/bhuta/Desktop/MediTriageAI_Data_Engine/src/metrics.py#L188) |
| **S5 Recall** | **YES** | [meditriage/training/metrics.py:149](file:///c:/Users/bhuta/Desktop/MediTriageAI_Data_Engine/meditriage/training/metrics.py#L149), [src/metrics.py:188](file:///c:/Users/bhuta/Desktop/MediTriageAI_Data_Engine/src/metrics.py#L188) |
| **S5 $F_1$ Score** | **YES** | [meditriage/training/metrics.py:150](file:///c:/Users/bhuta/Desktop/MediTriageAI_Data_Engine/meditriage/training/metrics.py#L150), [src/metrics.py:188](file:///c:/Users/bhuta/Desktop/MediTriageAI_Data_Engine/src/metrics.py#L188) |
| **Macro $F_1$** | **YES** (Gives equal 20% weight to S5) | [meditriage/training/metrics.py:114](file:///c:/Users/bhuta/Desktop/MediTriageAI_Data_Engine/meditriage/training/metrics.py#L114), [src/metrics.py:175](file:///c:/Users/bhuta/Desktop/MediTriageAI_Data_Engine/src/metrics.py#L175) |
| **Balanced Accuracy** | **YES** (Arithmetic mean of per-class recalls) | [meditriage/training/metrics.py:110](file:///c:/Users/bhuta/Desktop/MediTriageAI_Data_Engine/meditriage/training/metrics.py#L110) |
| **5x5 Confusion Matrix** | **YES** | [meditriage/training/metrics.py:131](file:///c:/Users/bhuta/Desktop/MediTriageAI_Data_Engine/meditriage/training/metrics.py#L131), [src/metrics.py:198](file:///c:/Users/bhuta/Desktop/MediTriageAI_Data_Engine/src/metrics.py#L198) |
| **Bootstrap Confidence Intervals** | **NOT YET IMPLEMENTED** | Requires future evaluation harness extension (e.g. 1000 bootstrap iterations). |

---

## 8. Baseline Experiment Design (Do NOT Launch)

### Purpose
Establish the **Natural-Distribution Empirical Baseline** on MIMIC-IV-ED to anchor all subsequent comparative research.

| Configuration Item | Baseline Specification |
|---|---|
| **Model** | Text-Only XLM-RoBERTa (`xlm-roberta-base`) + Linear Triage Head |
| **Training Split** | MIMIC-IV-ED Clean Train ($N=292,652$ encounters) |
| **Validation Split** | MIMIC-IV-ED Clean Val ($N=62,711$ encounters) |
| **Test Split** | MIMIC-IV-ED Clean Test ($N=62,721$ encounters) — **FROZEN & UNTOUCHED** |
| **Data Balancing** | **NONE** (Natural class distribution, no oversampling, no synthetic data) |
| **Loss Function** | Standard Multi-Class Cross-Entropy Loss (unweighted) |
| **Epochs** | 1 Epoch (Initial baseline benchmark) |
| **Batch Size** | 32 per GPU (Effective batch size 64 with gradient accumulation = 2) |
| **Learning Rate** | Encoder: $2 \times 10^{-5}$, Head: $1 \times 10^{-4}$ (AdamW, linear warmup + cosine decay) |
| **Random Seed** | `42` (Deterministic seeding across PyTorch, NumPy, Python) |
| **Specialist Head Policy** | Masked out via `labels_specialist = -1` (loss contribution = 0.0) |

---

## 9. Controlled Experiment Matrix

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                               EXPERIMENT TAXONOMY MATRIX                               │
├──────────────┬────────────────────────┬──────────────────────┬─────────────────────────┤
│ Experiment   │ Model Architecture     │ Imbalance Strategy   │ Data Stream             │
├──────────────┼────────────────────────┼──────────────────────┼─────────────────────────┤
│ Exp A (Base) │ Text-Only XLM-R Base   │ None (Natural Dist.) │ Chief Complaint Only    │
│ Exp B        │ Text-Only XLM-R Base   │ Class-Weighted Loss  │ Chief Complaint Only    │
│ Exp C        │ Text-Only XLM-R Base   │ Focal Loss (gamma=2) │ Chief Complaint Only    │
│ Exp D        │ Text-Only XLM-R Base   │ Class-Aware Sampler  │ Chief Complaint Only    │
│ Exp E        │ Multimodal XLM-R + MLP │ None (Natural Dist.) │ Text + Vitals + Demog.  │
│ Exp F        │ Multimodal XLM-R + MLP │ Best Strategy (B-D)  │ Text + Vitals + Demog.  │
└──────────────┴────────────────────────┴──────────────────────┴─────────────────────────┘
```

### Detailed Protocol for Experiments A through F

#### Experiment A: Text-Only XLM-R + Natural Distribution (Baseline)
- **Independent Variable**: Baseline text-only architecture with unweighted cross-entropy.
- **Fixed Variables**: Seed 42, learning rates ($2\times 10^{-5}$ / $1\times 10^{-4}$), batch size 32, max seq length 128.
- **Training Data**: MIMIC-IV-ED Clean Train ($N=292,652$).
- **Validation Data**: MIMIC-IV-ED Clean Val ($N=62,711$).
- **Primary Metric**: Validation Macro $F_1$ and Balanced Accuracy.
- **Success Criterion**: Establish non-trivial convergence (Macro $F_1 > 0.45$, Balanced Accuracy $> 0.50$).

#### Experiment B: Text-Only XLM-R + Class-Weighted Loss
- **Independent Variable**: Inverse class frequency loss weights $w_c = \frac{N}{5 \cdot N_c}$.
- **Fixed Variables**: Identical to Exp A except loss weighting tensor applied in Cross-Entropy.
- **Training / Val Data**: Identical to Exp A.
- **Success Criterion**: Statistically significant increase in S5 Recall ($+>15\%$) without degrading S2/S3 Macro $F_1$ by $>3\%$.

#### Experiment C: Text-Only XLM-R + Focal Loss
- **Independent Variable**: Focal Loss modulating factor $(1 - p_t)^\gamma$ with $\gamma \in \{1.5, 2.0, 2.5\}$.
- **Fixed Variables**: Identical to Exp A except Focal Loss criterion.
- **Training / Val Data**: Identical to Exp A.
- **Success Criterion**: Improved hard-example discrimination and higher overall Macro $F_1$ compared to Exp A.

#### Experiment D: Text-Only XLM-R + Class-Aware Weighted Sampler
- **Independent Variable**: `WeightedRandomSampler` applied to training DataLoader (balanced batch sampling).
- **Fixed Variables**: Standard Cross-Entropy loss, identical model architecture.
- **Training / Val Data**: Identical to Exp A.
- **Success Criterion**: Balanced per-class representation during training batches yielding higher S4/S5 sensitivity.

#### Experiment E: Multimodal XLM-R + Structured Features + Natural Distribution
- **Independent Variable**: Multimodal architecture (XLM-R CLS + Tabular Vitals MLP $\rightarrow 896$-dim fusion).
- **Fixed Variables**: Natural distribution, unweighted loss, identical training splits.
- **Training / Val Data**: MIMIC-IV-ED Clean Train/Val with full 7 vitals + missingness flags + transport mode.
- **Success Criterion**: Multimodal representation outperforms text-only Exp A across Macro $F_1$, Balanced Accuracy, and ECE.

#### Experiment F: Best Balancing Strategy + Multimodal Architecture
- **Independent Variable**: Combination of best-performing balancing technique from Exp B–D with Multimodal Architecture from Exp E.
- **Fixed Variables**: Identical optimizer, scheduler, splits, and seeds.
- **Success Criterion**: Highest overall triage performance across all 5 classes and optimal under-triage safety profile.

---

## 10. Metric Hierarchy & Clinical Evaluation Suite

$$\mathbf{CRITICAL\ PRINCIPLE:\ ACCURACY\ IS\ NOT\ THE\ PRIMARY\ METRIC}$$

In severe class imbalance ($S3=53.83\%$ vs $S5=0.26\%$), a naive majority-class classifier achieves $>53\%$ accuracy while failing 100% of minority patients.

### Formal Metric Hierarchy

```
                                  PRIMARY METRIC
                          ┌────────────────────────────┐
                          │    Validation Macro F1     │
                          │   & Balanced Accuracy      │
                          └─────────────┬──────────────┘
                                        │
                         SECONDARY CLINICAL METRICS
          ┌─────────────────────────────┼─────────────────────────────┐
          │                             │                             │
          ▼                             ▼                             ▼
┌──────────────────┐          ┌──────────────────┐          ┌──────────────────┐
│ S1/S2 Recall     │          │ S4/S5 Recall     │          │ Calibration ECE  │
│ (Under-triage    │          │ (Over-triage     │          │ & Brier Score    │
│  Safety Gate)    │          │  Resource Gate)  │          │ (Confidence)     │
└──────────────────┘          └──────────────────┘          └──────────────────┘
```

1. **Primary Research Metric**:
   - **Macro $F_1$**: $\frac{1}{5} \sum_{c=1}^{5} F_{1, c}$ (gives equal priority to all acuity levels).
   - **Balanced Accuracy**: $\frac{1}{5} \sum_{c=1}^{5} \text{Recall}_c$.
2. **Clinical Safety Metrics**:
   - **S1 Recall (Immediate Sensitivity)**: Ensures critical, life-threatening patients are never missed.
   - **S2 Recall (Emergent Sensitivity)**: Detects high-risk presentations.
   - **Under-Triage Rate**: Rate at which true $S_i$ is predicted as $S_j$ where $j > i$ (e.g. true S1 predicted as S3).
   - **Severe Under-Triage Rate**: Rate of 2-step dangerous misclassifications ($|y - \hat{y}| \ge 2$ where $\hat{y} > y$).
3. **Resource Efficiency Metrics**:
   - **S4/S5 Precision & Recall**: Prevents low-acuity patients from overburdening resuscitation bays.
4. **Statistical & Calibration Reporting**:
   - **Expected Calibration Error (ECE)**: 10-bin confidence vs accuracy discrepancy.
   - **Multi-Class Brier Score**: Mean squared probability error.
   - **One-vs-Rest AUROC**: Area under ROC curve for each acuity tier.
   - **Full 5x5 Normalized Confusion Matrix**.

---

## 11. Calibration Strategy

As doctor-assistance software, predicted class probabilities must correspond to true clinical event likelihoods:

- **Validation-Only Calibration Fitting**:
  - Logits $\mathbf{z} \in \mathbb{R}^5$ from the frozen validation set are passed to [src/calibration.py:43-159](file:///c:/Users/bhuta/Desktop/MediTriageAI_Data_Engine/src/calibration.py#L43-L159) (`Calibrator`).
  - **Temperature Scaling**: Single learned parameter $T > 0$ optimized via L-BFGS to minimize negative log-likelihood on validation logits:
    $$\hat{p}_i = \frac{e^{z_i / T}}{\sum_{j=1}^5 e^{z_j / T}}$$
  - **Isotonic Regression**: Non-parametric piecewise-constant calibration fitted per class on validation predictions.
- **Test Set Governance**: Calibration scalers fitted on validation data are applied to test predictions at final inference. **Zero calibration fitting occurs on test data.**

---

## 12. Department Head Decision

- **MIMIC-IV-ED Clinical Reality**: In emergency triage intake, patients are assigned an ESI acuity score (1–5). Hospital service disposition (e.g. Cardiology, Orthopedics) occurs post-evaluation, post-diagnostic testing, or at hospital admission, representing severe **target leakage**.
- **Architectural Policy**:
  - The existing 13-class specialist head `classifier_specialist` is **NOT** trained on MIMIC-IV-ED.
  - In [src/dataset.py:82](file:///c:/Users/bhuta/Desktop/MediTriageAI_Data_Engine/src/dataset.py#L82), all department labels for MIMIC stays are mapped to `-1`.
  - In `JointLoss` / `FocalLoss`, `ignore_index=-1` ensures specialist loss is exactly $0.0$.
  - **No artificial department targets will be manufactured.**

---

## 13. Multilingual Evaluation Plan

- **Current Backbone**: `xlm-roberta-base` possesses pre-trained cross-lingual representations across 100+ languages.
- **MIMIC-IV-ED Nature**: 100% English real-world clinical records.
- **Evaluation Protocol**:
  - Model is trained exclusively on English MIMIC-IV-ED training split.
  - Future zero-shot cross-lingual transfer will be evaluated against separate, held-out multilingual clinical benchmarks (e.g., Hindi, Spanish, code-mixed Hinglish) without injecting synthetic text into the frozen MIMIC-IV-ED training partition.

---

## 14. Compute & Infrastructure Plan

Inspection of DGX cluster configuration ([docs/DGX_TRAINING_AUDIT.md](file:///c:/Users/bhuta/Desktop/MediTriageAI_Data_Engine/docs/DGX_TRAINING_AUDIT.md)):

| Environment Parameter | DGX Multi-GPU Cluster | Single-GPU / Colab Workstation |
|---|---|---|
| **GPU Hardware** | 8x NVIDIA A100 (80GB) / H100 (80GB) | 1x NVIDIA A100 / V100 / T4 |
| **Precision Mode** | FP16 / BF16 PyTorch AMP (`torch.cuda.amp.autocast`) | FP16 PyTorch AMP |
| **Batch Size per GPU** | 32 (Total effective batch size: 256) | 32 (Gradient accumulation: 2 $\rightarrow$ 64) |
| **DataLoader Workers** | 4–8 persistent workers per rank (`pin_memory=True`) | 4 workers |
| **Estimated Throughput** | ~1,200–1,600 samples / sec | ~250–350 samples / sec |
| **Runtime per Epoch ($N=292,652$)** | **~3.5 to 5.0 minutes** | **~15 to 20 minutes** |
| **10-Epoch Full Run** | **~40 to 50 minutes** | **~3.0 to 3.5 hours** |

---

## 15. Risk Assessment

| Risk Item | Severity | Mitigation Strategy |
|---|---|---|
| **Severe S5 Minority Collapse** | High | Evaluate Macro $F_1$ and Balanced Accuracy; deploy Focal Loss (Exp C) and Class Weights (Exp B). |
| **Schema Ingestion Mismatch** | Medium | Ensure schema alias (`chiefcomplaint` $\rightarrow$ `raw_text`) is added to dataset loader before training. |
| **Vitals Missingness Distortion** | Medium | Use training-set medians ($N=292,652$) recorded in manifest; retain explicit missingness boolean indicators. |
| **Test Set Peeking / Overfitting** | Critical | Test partition ($N=62,721$) remains sealed in cold storage; only validation partition ($N=62,711$) used for early stopping and model selection. |

---

## 16. Summary & Exact Next Action

```
================================================================================
AUDIT SUMMARY:
- DATASET:           MIMIC-IV-ED v2.2 (418,084 Clean Records)
- DATASET STATUS:    FROZEN
- ARCHITECTURE:      XLM-RoBERTa Text-Only Transformer + 5-Class Severity Head
- MODEL MODIFIED:    NO (Zero Code Changes)
- BALANCING STATUS:  NOT STARTED (Natural Distribution Baseline Preserved)
- TRAINING STATUS:   NOT STARTED
================================================================================
```

### FINAL RECOMMENDATION — EXACT NEXT ACTION (ONE ACTION ONLY):

**Implement the minimal schema translation alias (`chiefcomplaint` $\rightarrow$ `raw_text`) in `src/schema.py` and run a 1-epoch dry-run test on a 100-sample slice to verify DataLoader $\rightarrow$ Tokenizer $\rightarrow$ Model forward-pass tensor alignment before executing Baseline Experiment A.**

---
**STOP.**
