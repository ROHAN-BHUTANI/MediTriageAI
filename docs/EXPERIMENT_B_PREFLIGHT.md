# MediTriageAI — Experiment B Pre-Flight: Class-Weighted Loss Audit

**Specification Baseline**: `v1.0.0-FROZEN`  
**Phase**: `PHASE 2 / EXPERIMENT B PRE-FLIGHT`  
**Dataset Foundation**: MIMIC-IV-ED v2.2 Clean Train Partition (`data/mimic_iv_ed/splits/train.parquet`, $N=292,652$)  
**Target Variable**: MIMIC-IV-ED ESI Acuity 1–5 $\rightarrow$ `S1`–`S5`  
**Experimental Variable**: Class-Weighted Cross-Entropy Loss ($w_i = \frac{N}{K \cdot n_i}$)  
**Execution Script**: `scratch/test_experiment_b_preflight.py`  
**Pre-Flight Status**: **PASS**  
**Final Status**: **EXPERIMENT B READY**  

---

## 1. Baseline Experiment A Summary

In Baseline Experiment A (Unweighted Natural Distribution), the model exhibited complete **majority-class collapse**:
- **Macro $F_1$**: `0.1416`
- **Balanced Accuracy**: `0.2000` (20.00%)
- **Accuracy**: `0.5480` (54.80%)
- **S1 / S2 / S4 / S5 Recall**: `0.0000` (100% of all validation samples were predicted as majority class `S3`).
- **Conclusion**: Unweighted cross-entropy on natural emergency triage distributions fails to provide any gradient incentive for minority class discrimination. Cost-sensitive class weighting (Experiment B) is strictly required.

---

## 2. Training Set Class Distribution ($N=292,652$)

All class counts and candidate weights are derived exclusively from the **TRAINING SET** (`data/mimic_iv_ed/splits/train.parquet`). Validation and test partitions remain completely uninspected for weight computation.

| Triage Tier | Acuity Level | Training Count ($n_i$) | Training Frequency ($P_i$) | Natural Prevalence |
|---|---|---|---|---|
| **S1** | Resuscitation / Immediate | 16,808 | 0.057433 | 5.74% |
| **S2** | Emergent | 97,583 | 0.333444 | 33.34% |
| **S3** | Urgent (Majority) | 157,540 | 0.538319 | 53.83% |
| **S4** | Semi-urgent | 19,952 | 0.068177 | 6.82% |
| **S5** | Non-urgent (Minority) | 769 | 0.002628 | 0.26% |
| **Total** | — | **292,652** | **1.000000** | **100.00%** |

---

## 3. Candidate Weight Calculations

With $N = 292,652$ and $K = 5$ classes:

### Mathematical Formulations Evaluated

1. **Strategy A: Standard Inverse-Frequency Weighting**:
   $$w_i = \frac{N}{K \cdot n_i}$$
2. **Strategy B: Normalized Inverse-Frequency Weighting** ($\sum w_i = K = 5$):
   $$\tilde{w}_i = \frac{w_i}{\sum_{j=1}^K w_j} \cdot K$$
3. **Strategy C: Effective Number of Samples Weighting** (Cui et al., CVPR 2019, $\beta = 0.9999$):
   $$E_i = \frac{1 - \beta}{1 - \beta^{n_i}}, \quad \tilde{E}_i = \frac{E_i}{\sum_{j=1}^K E_j} \cdot K$$

### Exact Numerical Weight Table

| Class | Index | Count ($n_i$) | Strategy A: Raw Inverse-Freq | Strategy B: Normalized Inv-Freq | Strategy C: Effective-Num ($\beta=0.9999$) |
|---|---|---|---|---|---|
| **S1** | `0` | 16,808 | **3.482294** | 0.208522 | 0.343324 |
| **S2** | `1` | 97,583 | **0.599801** | 0.035916 | 0.279410 |
| **S3** | `2` | 157,540 | **0.371527** | 0.022247 | 0.279394 |
| **S4** | `3` | 19,952 | **2.933561** | 0.175663 | 0.323362 |
| **S5** | `4` | 769 | **76.112358** | 4.557651 | 3.774511 |

---

## 4. Weighting Strategy Recommendation & Rationale

### Recommendation: **Strategy A / Standard Inverse-Frequency Weighting**
$$\mathbf{w} = [3.482294,\ 0.599801,\ 0.371527,\ 2.933561,\ 76.112358]$$

### Rationale:
1. **Mathematical Equivalence to Macro-Averaging**:
   Under expected risk minimization, weighting each loss term by $w_i = \frac{1}{K \cdot P(y=c)}$ cancels out the empirical data distribution:
   $$\mathbb{E}_{(x,y) \sim \mathcal{D}}[w_y \cdot \ell(f(x), y)] = \sum_{c=1}^K P(y=c) \cdot \frac{1}{K \cdot P(y=c)} \cdot \mathbb{E}[\ell \mid y=c] = \frac{1}{K} \sum_{c=1}^K \mathbb{E}[\ell \mid y=c]$$
   This directly aligns the optimization objective with the primary research evaluation metric (**Macro $F_1$** and **Balanced Accuracy**).
2. **PyTorch Mean-Reduction Invariance**:
   In PyTorch `nn.CrossEntropyLoss(weight=w, reduction="mean")`, the loss is normalized by the sum of batch weights:
   $$\ell(x, y) = \frac{\sum_{b=1}^B w_{y_b} \cdot \ell_b}{\sum_{b=1}^B w_{y_b}}$$
   Multiplying $\mathbf{w}$ by any scalar constant produces identical loss values and gradients. Thus, Strategy A and Strategy B produce mathematically identical updates.

---

## 5. S5 Weight Safety Audit

- **Raw S5 Weight**: `76.112358`
- **S5 / S3 Weight Ratio**: $\frac{76.112358}{0.371527} = \mathbf{204.86\times}$
- **Safety Assessment**:
  - In a standard batch ($B=32$) containing 1 minority S5 sample and 31 majority samples, the S5 sample represents $\frac{76.11}{76.11 + 31 \times 0.5} \approx 83.1\%$ of the batch weight.
  - Because gradient clipping (`max_norm = 1.0`) is enforced in the optimizer loop, individual large gradients cannot destabilize the transformer backbone.
  - **Verdict**: The S5 weight of `76.11` is numerically safe, mathematically sound, and should **NOT** be artificially clipped or damped for the primary Experiment B baseline.

---

## 6. Implementation & Invariant Trace

```
Training Labels: [0, 1, 2, 3, 4]
        │
        ▼
Class Weight Tensor:
torch.tensor([3.482294, 0.599801, 0.371527, 2.933561, 76.112358], dtype=torch.float32, device=device)
        │
        ▼
nn.CrossEntropyLoss(weight=class_weights, ignore_index=-1)
        │
        ▼
Severity Logits: [B, 5]  --> Active Class-Weighted Severity Loss
Specialist Logits: [B, 13] --> Masked Loss (labels_specialist = -1 --> 0.0 Loss, 0.0 Gradients)
```

- **Class Index Alignment**:
  - `0` $\leftrightarrow$ `S1` ($w_0 = 3.482294$)
  - `1` $\leftrightarrow$ `S2` ($w_1 = 0.599801$)
  - `2` $\leftrightarrow$ `S3` ($w_2 = 0.371527$)
  - `3` $\leftrightarrow$ `S4` ($w_3 = 2.933561$)
  - `4` $\leftrightarrow$ `S5` ($w_4 = 76.112358$)
- **Specialist Head**: Masked out via `ignore_index = -1`, producing exactly $0.000000$ loss and $0.000000$ gradient norm.

---

## 7. Small Controlled Test Results (1,000 Train / 1,000 Val)

Direct controlled comparison between Unweighted Baseline and Class-Weighted Loss under identical seed (`42`), epochs (`1`), batch size (`32`), and sequence length (`32`):

| Diagnostic Metric | Unweighted Control | Class-Weighted (Exp B) | Delta / Behavioral Shift |
|---|---|---|---|
| **Class Weights Applied** | `None` | `[3.482, 0.600, 0.372, 2.934, 76.112]` | Active |
| **Initial Step Train Loss** | `1.372846` | `1.534924` | $+0.162078$ (Penalizes minority errors) |
| **Final Step Train Loss** | `1.193993` | `1.720622` | $+0.526629$ (Loss reflects class imbalance) |
| **Epoch 1 Train Loss** | `1.216965` | `1.551147` | $+0.334182$ |
| **Validation Loss** | `1.123739` | `1.639611` | $+0.515872$ |
| **Severity Head Step 0 Grad Norm** | `6.769575` | `3.593184` | Finite, non-NaN, non-Inf |
| **Encoder Step 0 Grad Norm** | `0.152171` | `0.109249` | Finite, non-NaN, non-Inf |
| **Specialist Head Grad Norm** | `0.000000` | `0.000000` | **Zero Leakage (PASS)** |
| **Final Step Severity Head Grad Norm** | `0.741386` | `0.890946` | Healthy gradient flow |

---

## 8. Numerical Stability & Safety Verification

- **NaN Occurrence**: ZERO (0.00%)
- **Inf Occurrence**: ZERO (0.00%)
- **Gradient Exploding / Vanishing**: Gradient clipping at $1.0$ prevented exploding gradients; backbone gradient norms remained stable in range $[0.10, 0.90]$.
- **Memory Footprint**: Identical to Experiment A.

---

## 9. Exact Configuration for Real Experiment B

```yaml
experiment_name: "BASELINE_EXPERIMENT_B_CLASS_WEIGHTED"
model_architecture: "XLMRobertaModel (xlm-roberta-base) + 5-Class Severity Head"
dataset_train: "data/mimic_iv_ed/splits/train.parquet"
dataset_val: "data/mimic_iv_ed/splits/val.parquet"
dataset_test: "SEALED (Untouched)"
modality: "text-only (chiefcomplaint -> raw_text)"

class_weights:
  S1: 3.482294
  S2: 0.599801
  S3: 0.371527
  S4: 2.933561
  S5: 76.112358

training:
  epochs: 1
  seed: 42
  batch_size: 32
  gradient_accumulation_steps: 2
  effective_batch_size: 64
  encoder_lr: 2.0e-5
  classifier_lr: 1.0e-4
  weight_decay: 0.01
  max_seq_length: 32
  optimizer: "AdamW"
  scheduler: "cosine_with_warmup"
  warmup_ratio: 0.1
  gradient_clipping: 1.0
  loss_function: "WeightedCrossEntropyLoss"
```

---

## 10. Risk Assessment

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| **S5 Overfitting on Rare Tokens** | Medium | Low | Fixed 1-epoch baseline; evaluation on 62,711 frozen validation stays. |
| **Gradient Spikes on S5 Batches** | Low | Medium | Gradient norm clipping (`max_norm = 1.0`) active in optimizer loop. |
| **Validation Loss Scale Mismatch** | High | Low | Expected: Weighted loss is numerically higher than unweighted cross-entropy because minority penalties are amplified. Model comparison relies on Macro $F_1$ and Balanced Accuracy, not raw CE loss. |

---

## 11. Final Verdict

```
================================================================================
EXPERIMENT B PRE-FLIGHT AUDIT:
- Training Class Counts:     EXACT & VERIFIED FROM TRAIN PARQUET ONLY
- Weight Calculation:        VERIFIED (Strategy A: Standard Inverse-Frequency)
- Loss Implementation:       VERIFIED (WeightedCrossEntropyLoss)
- Numerical Stability:       PASS (Zero NaNs, Zero Infs, Finite Gradients)
- Specialist Head Isolation: PASS (Loss=0.0, Grad=0.0)
- Dataset Integrity:         PASS (Zero Modification to Parquet Splits)
================================================================================
FINAL VERDICT:
PASS
================================================================================
```

---

## 12. Stop Condition

```
================================================================================
FINAL STATUS:
EXPERIMENT B READY
================================================================================
```

---
**STOP.**
