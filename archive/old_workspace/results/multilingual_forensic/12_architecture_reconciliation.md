# 12 — Architecture Reconciliation Report

## Executive Overview

This report provides a strict comparative audit between:
1. **Source Code Implementation** across `src/model.py`, `models/emergent_path_triage/`, `models/xlm_roberta.py`, and `scripts/run_experiment.py`.
2. **Local Frozen Checkpoint** (`results/xlm_roberta_large/checkpoint.pt`).
3. **Local E-PATH Smoke Checkpoint** (`results/emergent_path_triage/checkpoint.pt`).
4. **Historical Remote DGX Artifact** (`results/xlm_roberta_large/best_model.pt`).

---

## Architectural Comparison Matrix

| Architectural Component | Source Code Implementation | `results/xlm_roberta_large/checkpoint.pt` | `results/emergent_path_triage/checkpoint.pt` | `results/xlm_roberta_large/best_model.pt` (DGX) | Proven Status |
|---|---|---|---|---|---|
| **Base Model Class** | `XLMRobertaLargeModel` / `EmergentPathTriageModel` / `MediTriageTransformer` | `XLMRobertaLargeModel` (wrapper) | `EmergentPathTriageModel` | `XLMRobertaLargeModel` (claimed in eval) | **PROVEN DISTINCT IMPLEMENTATIONS** |
| **Encoder Backbone Name** | `xlm-roberta-base` (in source `model_name = "xlm-roberta-base"`) | `xlm-roberta-base` | `xlm-roberta-base` | Claimed "large" in prompt / unverified on disk | **PROVEN BASE BACKBONE (768-dim)** on disk |
| **Encoder Hidden Dimension** | 768 (`hidden_size`) | 768 | 768 | ~1024 if true Large, or 768 if mislabeled | **PROVEN 768 (BASE)** locally |
| **Encoder Layers** | 12 transformer layers | 12 layers (`layer.0` to `layer.11`) | 12 layers (`layer.0` to `layer.11`) | 24 if Large, 12 if Base | **PROVEN 12 (BASE)** locally |
| **Vocabulary Size** | 250,041 (SentencePiece XLM-R) | 250,041 | 250,041 | ~250,041 | **PROVEN MATCH** |
| **Total Model Parameters** | 278,087,442 (Standard) / 278,456,380 (E-PATH) | 278,087,442 | 278,456,380 | ~560M if true Large | **PROVEN BASE PARAM COUNT** |
| **Specialist Classification Head** | `Linear(768, 13)` (Standard) / `PredictionHead(64, 13)` (E-PATH) | `Linear(768, 13)` (`classifier_specialist.weight`: [13, 768]) | `PredictionHead` (`fc1`: [64, 64], `fc2`: [13, 64]) | 13-class Head | **PROVEN 13 CLASSES** |
| **Severity Classification Head** | `Linear(768, 5)` (Standard) / `PredictionHead(64, 5)` (E-PATH) | `Linear(768, 5)` (`classifier_severity.weight`: [5, 768]) | `PredictionHead` (`fc1`: [64, 64], `fc2`: [5, 64]) | 5-class Head | **PROVEN 5 CLASSES** |
| **Dynamic Evidence Synthesizer (DCES)** | Implemented in `models/emergent_path_triage/dces.py` (4 projection heads: symptom, anatomical, temporal, systemic) | **ABSENT (0 keys)** | **PRESENT (24 keys)** (`dces.symptom_proj.*`, `dces.anatomical_proj.*`, etc.) | **UNPROVEN** | **PROVEN IN E-PATH SMOKE ONLY** |
| **Dynamic Reasoning Router (DCRR)** | Implemented in `models/emergent_path_triage/dcrr.py` (multi-step Gumbel-Softmax routing) | **ABSENT (0 keys)** | **PRESENT (6 keys)** (`router.routing_steps.*`) | **UNPROVEN** | **PROVEN IN E-PATH SMOKE ONLY** |
| **Clinical Thought Blocks (CTBs)** | Implemented in `models/emergent_path_triage/ctb.py` (4 residual thought blocks) | **ABSENT (0 keys)** | **PRESENT (16 keys)** (`blocks.0` to `blocks.3`) | **UNPROVEN** | **PROVEN IN E-PATH SMOKE ONLY** |
| **Dynamic Consistency Projection (DCP)** | Implemented in `models/emergent_path_triage/dcp.py` (reasoning & logits projections) | **ABSENT (0 keys)** | **PRESENT (2 keys)** (`dcp.reasoning_proj.weight`, `dcp.logits_proj.weight`) | **UNPROVEN** | **PROVEN IN E-PATH SMOKE ONLY** |
| **AMCO Loss Balancer** | Implemented in `models/emergent_path_triage/amco.py` (Homoscedastic / Static) | **ABSENT** | **RUNTIME ONLY** (Loss function wrapper) | **UNPROVEN** | **PROVEN IN SOURCE** |
| **DCCF Confidence Calibrators** | Implemented in `models/emergent_path_triage/dccf.py` (Temperature/Vector/Dirichlet) | **ABSENT** | **RUNTIME ONLY** | **UNPROVEN** | **PROVEN IN SOURCE** |
| **Multimodal Fusion / Vision** | No vision or audio modules in codebase | **ABSENT** | **ABSENT** | **ABSENT** | **PROVEN ABSENT (Text-Only)** |

---

## Detailed Findings

### 1. Backbone Discrepancy: Base vs Large Labeling
In `models/xlm_roberta.py`, the class is named `XLMRobertaLargeModel`, but its definition sets:
```python
class XLMRobertaLargeModel(BaseMediTriageModel):
    model_name = "xlm-roberta-base"
    display_name = "XLM-RoBERTa-large"
    short_name = "xlm_roberta_large"
```
The encoder is instantiated from `AutoModel.from_pretrained("xlm-roberta-base")` with:
- Hidden size: 768
- Layers: 12
- Parameters: 278,087,442

The checkpoint in `results/xlm_roberta_large/checkpoint.pt` has exactly 768 hidden units and 12 layers. The directory name `xlm_roberta_large` is a naming artifact; the model is an **XLM-RoBERTa-Base** model.

### 2. Checkpoint.pt vs E-PATH-CO-REASON
The checkpoint at `results/xlm_roberta_large/checkpoint.pt` is a standard `MediTriageTransformer` (encoder + 2 simple linear heads). It contains **zero** E-PATH routing, evidence synthesis, or thought blocks.

Conversely, `results/emergent_path_triage/checkpoint.pt` **does** contain all 38 E-PATH-CO-REASON weight tensors, but it was trained for only 25 steps in a smoke run on CPU (evaluated on 800 samples with near-zero F1).

### 3. DGX `best_model.pt` Unknown State
Because `best_model.pt` is not present on the Windows clone, we cannot directly inspect whether it was built as `XLMRobertaLargeModel` (base encoder + linear heads) or `EmergentPathTriageModel` (base encoder + E-PATH reasoning blocks). The high accuracy reported on 778K rows proves it was trained, but its exact internal state_dict remains unverified locally.

---

## Conclusion

1. The authoritative model architecture implemented in `models/emergent_path_triage/` is **E-PATH-CO-REASON on an XLM-RoBERTa-Base backbone**.
2. `results/xlm_roberta_large/checkpoint.pt` contains **only standard linear dual-head classification**.
3. `results/emergent_path_triage/checkpoint.pt` proves that **E-PATH-CO-REASON weights can be instantiated and saved**, but no production-trained checkpoint exists locally.
