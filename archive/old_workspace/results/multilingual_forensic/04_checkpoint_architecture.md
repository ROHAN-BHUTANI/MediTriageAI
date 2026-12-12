# 04 — Checkpoint Architecture Report

## Checkpoint Identity

### File: `results/xlm_roberta_large/checkpoint.pt`

| Property | Value |
|---|---|
| **Exists on Windows clone** | YES |
| **Committed to git** | NO (never committed) |
| **File size** | 1,112,416,777 bytes (~1.04 GB) |
| **SHA256 from .sha256 file** | `4479b86db7eb946209e19a5cedb30adeb3863f694dc5b19a51840479d0ddf7fc` |
| **Checkpoint version** | 3.0 |
| **Timestamp** | 2026-08-05T15:28:12.042125+00:00 |

### File: `results/xlm_roberta_large/best_model.pt`

| Property | Value |
|---|---|
| **Exists on Windows clone** | **NO** |
| **Audit prompt referenced SHA** | `9b4a15e1467747aa53ac6bc37fd5ae766f70de50ef79af81f44fad5d569fa687` |

> [!CAUTION]
> The audit prompt SHA (`9b4a15e1...`) does NOT match the `.sha256` file for `checkpoint.pt` (`4479b86d...`). `best_model.pt` is absent from this clone. These may be different files from different training runs or different checkpoint save events.

### CHECKPOINT_IDENTITY: **UNKNOWN**

Without the actual `best_model.pt` artifact, the relationship between the two cannot be proven.

---

## Checkpoint Architecture Analysis

### Top-Level Keys
```
backbone_name: xlm-roberta-base
config: {model_cls: XLMRobertaLargeModel}
config_hash: unknown
dataset_manifest_hash: unknown
epoch: 0
experiment_id: unknown
global_step: 0
model_short_name: xlm_roberta_large
model_state_dict: dict with 203 keys
state_dict: dict with 203 keys
timestamp: 2026-08-05T15:28:12.042125+00:00
version: 3.0
```

### Backbone Evidence

| Property | Value |
|---|---|
| `backbone_name` | `xlm-roberta-base` (NOT large) |
| `config.model_cls` | `XLMRobertaLargeModel` |
| `model_short_name` | `xlm_roberta_large` |
| Vocab size | 250,041 (matches XLM-R) |
| Hidden size | 768 (matches **base**, NOT large which is 1024) |
| Num layers | 12 (matches **base**, NOT large which is 24) |
| Total parameters | 278,087,442 |

> [!WARNING]
> **Architecture naming mismatch**: The config says `XLMRobertaLargeModel` and the folder is `xlm_roberta_large`, but the actual weights are `xlm-roberta-base` dimensions (768 hidden, 12 layers). This is a **labeling discrepancy**, not an architecture error — the `XLMRobertaLargeModel` class in the code actually wraps `xlm-roberta-base`.

### Classifier Heads

| Head | Shape | Classes |
|---|---|---|
| `classifier_specialist.weight` | [13, 768] | 13 department classes |
| `classifier_specialist.bias` | [13] | |
| `classifier_severity.weight` | [5, 768] | 5 severity levels |
| `classifier_severity.bias` | [5] | |

### E-PATH-CO-REASON Components

| Component | Present in state_dict? |
|---|---|
| DCES (Evidence Synthesizer) | **NO** |
| DCRR (Reasoning Router) | **NO** |
| CTB (Clinical Thought Blocks) | **NO** |
| DCP (Dynamic Consistency Projection) | **NO** |
| AMCO (Loss Balancer) | **NO** |
| DCCF (Confidence Estimators) | **NO** |
| Routing gates/logits | **NO** |

> [!IMPORTANT]
> **The frozen checkpoint contains ZERO E-PATH-CO-REASON components.** It is a standard `MediTriageTransformer` architecture: `encoder → dropout → classifier_specialist + classifier_severity`. The E-PATH architecture exists in source code but was never trained to produce this checkpoint.

### Training State

| Property | Value |
|---|---|
| epoch | 0 |
| global_step | 0 |
| optimizer_state | NOT PRESENT |
| scheduler_state | NOT PRESENT |
| dataset_manifest_hash | "unknown" |
| config_hash | "unknown" |
| experiment_id | "unknown" |

> [!WARNING]
> `epoch=0` and `global_step=0` suggest this checkpoint was saved at initialization or after a single epoch but before step counting was properly instrumented.
