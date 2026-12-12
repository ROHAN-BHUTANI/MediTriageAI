# 11 — Checkpoint Inventory & Forensic Identity

## Executive Summary

A comprehensive recursive search across the repository, `results/`, `experiments/`, and local filesystems discovered **two local model checkpoints** and cataloged **one historical remote DGX evaluation artifact**.

No checkpoint on the local Windows filesystem matches the cryptographic SHA256 of the DGX `best_model.pt` evaluated at 778,991 rows.

---

## Complete Checkpoint Inventory

### 1. Checkpoint CHK-LOCAL-01: `results/xlm_roberta_large/checkpoint.pt`

| Field | Value |
|---|---|
| **Relative Path** | `results/xlm_roberta_large/checkpoint.pt` |
| **Absolute Path** | `C:\Users\bhuta\Desktop\MediTriageAI_Data_Engine\results\xlm_roberta_large\checkpoint.pt` |
| **Exists on Disk** | **YES** |
| **File Size** | 1,112,416,777 bytes (1.04 GB) |
| **SHA256** | `4479b86db7eb946209e19a5cedb30adeb3863f694dc5b19a51840479d0ddf7fc` |
| **Sidecar SHA256 Match** | **YES** (`checkpoint.pt.sha256` matches byte-for-byte) |
| **Modification Timestamp** | `2026-08-05T20:58:18.688648` |
| **Model Short Name** | `xlm_roberta_large` |
| **Model Class Config** | `XLMRobertaLargeModel` |
| **True Backbone Weights** | `xlm-roberta-base` (Hidden: 768, Layers: 12, Vocab: 250,041) |
| **Total Parameters** | 278,087,442 |
| **State Dict Keys** | 203 keys |
| **Classifier Heads** | Specialist Head (`classifier_specialist`: [13, 768]), Severity Head (`classifier_severity`: [5, 768]) |
| **E-PATH-CO-REASON Modules** | **ZERO** (No DCES, DCRR, CTB, DCP, AMCO, DCCF) |
| **Optimizer / Scheduler State** | **ABSENT** |
| **Training Epoch / Step** | Epoch 0, Step 0 |
| **Dataset Manifest Hash** | `"unknown"` |
| **Config Hash** | `"unknown"` |
| **Git Commit Reference** | `3760b26e57599c4faadb9728f7470b19c1cc74e5` |
| **Evaluation Scope** | 800 test rows (Smoke test mode) |
| **Evaluation Performance** | Specialist Macro F1: 0.0066, Severity Macro F1: 0.0190 |
| **Artifact Role** | **Local Smoke Test / Initialization Baseline** |

---

### 2. Checkpoint CHK-LOCAL-02: `results/emergent_path_triage/checkpoint.pt`

| Field | Value |
|---|---|
| **Relative Path** | `results/emergent_path_triage/checkpoint.pt` |
| **Absolute Path** | `C:\Users\bhuta\Desktop\MediTriageAI_Data_Engine\results\emergent_path_triage\checkpoint.pt` |
| **Exists on Disk** | **YES** |
| **File Size** | 1,116,635,881 bytes (1.04 GB) |
| **SHA256** | `b9cb29469b606c4c9a2a092042ff1004bbe8498cc33e282cfbff02277a6890ae` |
| **Modification Timestamp** | `2026-07-31T13:50:01.173465` |
| **Model Short Name** | `emergent_path_triage` |
| **Model Class Config** | `EmergentPathTriageModel` |
| **True Backbone Weights** | `xlm-roberta-base` (Hidden: 768, Layers: 12, Vocab: 250,041) |
| **Total Parameters** | 278,456,380 |
| **State Dict Keys** | 281 keys |
| **Classifier Heads** | Specialist Head (`classifier_specialist`: PredictionHead [64, 13]), Severity Head (`classifier_severity`: PredictionHead [64, 5]) |
| **E-PATH-CO-REASON Modules** | **PRESENT (38 keys)**: DCES (24 projection weights/biases), DCRR (6 router step weights/biases), CTB (16 thought block weights/biases across 4 blocks), DCP (2 projection weights) |
| **Optimizer / Scheduler State** | **PRESENT** (`optimizer_state_dict`, `scheduler_state_dict`) |
| **Training Epoch / Step** | Epoch 0, Step 25 |
| **Dataset Manifest Hash** | `"unknown"` |
| **Config Hash** | `"unknown"` |
| **Git Commit Reference** | `3760b26e57599c4faadb9728f7470b19c1cc74e5` |
| **Evaluation Scope** | 800 test rows (Smoke test mode) |
| **Evaluation Performance** | Specialist Macro F1: 0.0454, Severity Macro F1: 0.0031 |
| **Artifact Role** | **Local E-PATH Smoke Test Artifact (Step 25)** |

---

### 3. Checkpoint CHK-DGX-01: `results/xlm_roberta_large/best_model.pt` (Remote Historical Artifact)

| Field | Value |
|---|---|
| **Relative Path** | `results/xlm_roberta_large/best_model.pt` |
| **Absolute Path** | `UNAVAILABLE ON WINDOWS CLONE` |
| **Exists on Disk** | **NO** |
| **Expected SHA256** | `9b4a15e1467747aa53ac6bc37fd5ae766f70de50ef79af81f44fad5d569fa687` |
| **Approximate File Size** | ~3.2 GB (Consistent with full XLM-R Large [1024 hidden, 24 layers] + PyTorch checkpoint state) |
| **Model Short Name** | `xlm_roberta_large` |
| **Evaluation Scope** | 778,991 test rows (Publication mode) |
| **Evaluation Performance** | Department Accuracy: 0.921912, Department Macro F1: 0.803810, Severity Accuracy: 0.894732, Severity Macro F1: 0.875881 |
| **Associated Dataset SHA** | `bc9160fcb8e6e4413e7a4e06d2dcab5e0e1c84b17f801f9eb364acb82192f9fb` |
| **Artifact Role** | **Production DGX Trained Baseline (Evaluated Artifact)** |

---

## Cryptographic Comparison & Identity Status

```
CHK-LOCAL-01 (checkpoint.pt): 4479b86db7eb946209e19a5cedb30adeb3863f694dc5b19a51840479d0ddf7fc
CHK-LOCAL-02 (e-path.pt):     b9cb29469b606c4c9a2a092042ff1004bbe8498cc33e282cfbff02277a6890ae
CHK-DGX-01   (best_model.pt): 9b4a15e1467747aa53ac6bc37fd5ae766f70de50ef79af81f44fad5d569fa687
```

### Identity Verdict:
1. `CHK-LOCAL-01` and `CHK-DGX-01` are **CRYPTO-DISTINCT (DIFFERENT FILES)**.
2. `CHK-LOCAL-01` was trained for 0 epochs on CPU with 800 evaluation rows.
3. `CHK-DGX-01` was trained on DGX infrastructure and evaluated on 778,991 rows.
4. **CHECKPOINT IDENTITY: NOT PROVEN / INDEPENDENT ARTIFACTS**.
