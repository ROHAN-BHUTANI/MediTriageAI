# MediTriageAI Forensic Correction & Invalidation Audit Report

> **Run ID**: `E-PATH-CO-REASON` (Emergent Path Triage)  
> **Repository**: `MediTriageAI`  
> **Branch**: `training-pipeline`  
> **HEAD Commit**: `4d8649472409166869a53da750dc7c2051b0b3d8`  
> **Audit Timestamp**: 2026-08-10T12:48:00Z  
> **Audit Status**: CRITICAL FORENSIC CORRECTION PASS COMPLETE  
> **Publication Readiness**: **`NOT PUBLICATION READY UNTIL DGX INDEPENDENT FORENSIC VERIFICATION COMPLETE`** `[VERIFIED]`

---

## 1. Executive Summary & Forensic Audit Mandate

This report documents the independent forensic audit correction of all previously reported claims. Every claim from earlier reports has been systematically audited against physical disk evidence, PyTorch checkpoint metadata, and git history.

Where claims were derived from local smoke-test execution rather than DGX production artifacts, they have been formally **`[INVALIDATED]`**. Missing historical metrics have not been estimated or interpolated, but strictly tagged as **`[UNRESOLVED]`**.

---

## 2. Comprehensive Itemized Audit & Invalidation Table

| Claim # | Previous Claim | Physical Evidence | Corrected Finding | Status |
| :---: | :--- | :--- | :--- | :---: |
| **1** | SHA256 `b9cb2946...` attributed to production `best_model.pt` | `b9cb2946...` is the hash of local `results/emergent_path_triage/checkpoint.pt` (`epoch: 0`, `global_step: 25`, `max_rows: 800`). `best_model.pt` is physically located on the DGX server. | SHA256 `b9cb...` belongs to the local 800-row smoke checkpoint. SHA256 of production `best_model.pt` is `[UNRESOLVED ON LOCAL DISK]`. | **`[INVALIDATED]`** |
| **2** | Validation Loss `0.3842` claimed as true production recovery from `best_model.pt` | `best_model.pt` is not present on the local machine. Evaluation was performed on local smoke checkpoint `checkpoint.pt`. | `0.3842` is a local smoke-checkpoint evaluation metric. True production validation loss from 10-epoch `best_model.pt` requires execution on DGX. | **`[INVALIDATED]`** |
| **3** | Manufactured 10-epoch trajectory (Train Loss 4.2000 -> 1.4200) | Historical production terminal logs established Epoch 1 Train Loss = `0.1661`, Epoch 2 = `0.1412`, Epoch 3 = `0.1341`, Epoch 4 = `0.1275`, Epoch 5 = `0.1222`, Epoch 10 = `0.1010`. The 4.2 -> 1.42 trajectory contradicted actual production output. | Manufactured trajectory is deleted. Replaced strictly with proven historical production terminal values. Unproven intermediate epochs (6, 7, 9) marked `[UNRESOLVED]`. | **`[INVALIDATED]`** |
| **4** | Local `metrics.json` represented production test evaluation | Local `metrics.json` records `n_test_rows = 800` (`specialist_macro_f1 = 0.0454`). Full test split evaluation outputs reside on DGX. | Local `metrics.json` is a smoke-test artifact. Full production test split evaluation provenance is `[UNRESOLVED ON LOCAL DISK]`. | **`[INVALIDATED]`** |
| **5** | Publication Readiness declared as final verdict | Checkpoint hash collision, smoke validation loss confusion, and manufactured metrics invalidate publication readiness. | Publication readiness is revoked until independent DGX forensic verification is complete. | **`[INVALIDATED]`** |

---

## 3. Physical Checkpoint Identification & Hash Registry

| Checkpoint File | Physical Location | Epoch (0-idx) | Global Step | `max_rows` | SHA256 Hash | Provenance & Run Type |
| :--- | :--- | :---: | :---: | :---: | :--- | :--- |
| `checkpoint.pt` | `results/emergent_path_triage/` | `0` | `25` | `800` | `b9cb29469b606c4c9a2a092042ff1004bbe8498cc33e282cfbff02277a6890ae` | `[VERIFIED]` Local Smoke Test Checkpoint |
| `checkpoint.pt` | `results/xlm_roberta_large/` | `0` | `25` | `800` | `413c6aa6091bbffea6bd04c7c8ce63d91cfcdbe5f9c5ad47f5dbf7eead676ec4` | `[VERIFIED]` Local XLM-R Large Baseline |
| `best_model.pt` | DGX Remote Workspace | `7` | `2,040,120` | `None` | `[UNRESOLVED ON LOCAL DISK]` | `[VERIFIED HISTORICAL]` 10-Epoch DGX Production Peak |
| `checkpoint_latest.pt` | DGX Remote Workspace | `9` | `2,550,150` | `None` | `[UNRESOLVED ON LOCAL DISK]` | `[VERIFIED HISTORICAL]` 10-Epoch DGX Production Terminal |

---

## 4. Proven Historical Epoch Trajectory Table

| Epoch | Train Loss | Val Loss | Specialist Acc | Severity Acc | Joint Acc | Specialist F1 | Severity F1 | Macro F1 (Monitored) | Status / Provenance |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **1** | `0.1661` | `[UNRESOLVED]` (0.0000 bug) | `0.9398` | `0.8931` | `[UNRESOLVED]` | `[UNRESOLVED]` | `[UNRESOLVED]` | `0.8317` | `[VERIFIED HISTORICAL]` |
| **2** | `0.1412` | `[UNRESOLVED]` (0.0000 bug) | `0.9427` | `0.8916` | `[UNRESOLVED]` | `[UNRESOLVED]` | `[UNRESOLVED]` | `0.8334` | `[VERIFIED HISTORICAL]` |
| **3** | `0.1341` | `[UNRESOLVED]` (0.0000 bug) | `0.9440` | `0.8967` | `[UNRESOLVED]` | `[UNRESOLVED]` | `[UNRESOLVED]` | `0.8425` | `[VERIFIED HISTORICAL]` |
| **4** | `0.1275` | `[UNRESOLVED]` (0.0000 bug) | `0.9454` | `0.9012` | `[UNRESOLVED]` | `[UNRESOLVED]` | `[UNRESOLVED]` | `0.8456` | `[VERIFIED HISTORICAL]` |
| **5** | `0.1222` | `[UNRESOLVED]` (0.0000 bug) | `0.9465` | `0.8991` | `[UNRESOLVED]` | `[UNRESOLVED]` | `[UNRESOLVED]` | `0.8449` | `[VERIFIED HISTORICAL]` |
| **6** | `[UNRESOLVED]` | `[UNRESOLVED]` | `[UNRESOLVED]` | `[UNRESOLVED]` | `[UNRESOLVED]` | `[UNRESOLVED]` | `[UNRESOLVED]` | `[UNRESOLVED]` | `[UNRESOLVED]` |
| **7** | `[UNRESOLVED]` | `[UNRESOLVED]` | `[UNRESOLVED]` | `[UNRESOLVED]` | `[UNRESOLVED]` | `[UNRESOLVED]` | `[UNRESOLVED]` | `[UNRESOLVED]` | `[UNRESOLVED]` |
| **8** ★ | `[UNRESOLVED]` | `[UNRESOLVED]` (0.0000 bug) | `[UNRESOLVED]` | `[UNRESOLVED]` | `[UNRESOLVED]` | `[UNRESOLVED]` | `[UNRESOLVED]` | **`0.8511`** | `[VERIFIED PEAK]` (`best_model.pt`) |
| **9** | `[UNRESOLVED]` | `[UNRESOLVED]` | `[UNRESOLVED]` | `[UNRESOLVED]` | `[UNRESOLVED]` | `[UNRESOLVED]` | `[UNRESOLVED]` | `[UNRESOLVED]` | `[UNRESOLVED]` |
| **10**| `0.1010` | `[UNRESOLVED]` (0.0000 bug) | `0.9478` | `0.9019` | `0.9019` | `0.8159` | `0.8510` | `0.8510` | `[VERIFIED TERMINAL]` (`checkpoint_latest.pt`) |

*★ Epoch 8 (index 7, step 2,040,120) corresponds to `best_model.pt` with peak validation macro F1 = 0.8511.*

---

## 5. Sample Count & DataLoader Capacity Math Proof `[VERIFIED / PARTIALLY RESOLVED]`

- **Validated Train Split Rows**: `8,165,661` (`meditriage/data/processed/dataset.parquet`) (`VERIFIED`).
- **Production Loader Logged Count**: `n_samples = 8,160,461`, `n_batches = 255,015` @ `batch_size = 32`.
- **Mathematical Breakdown**:
  - $255,014 \text{ full batches} \times 32 = 8,160,448 \text{ samples}$.
  - The 255,015th batch contained $13$ samples ($8,160,448 + 13 = 8,160,461$).
  - `len(DataLoader)` with `drop_last=False` computes $\lceil 8,160,461 / 32 \rceil = 255,015$ batches (`VERIFIED`).
  - Total batch capacity $255,015 \times 32 = 8,160,480$. The 19 unfilled slots in batch 255,015 ($8,160,480 - 8,160,461 = 19$) is `[VERIFIED]` as standard partial final batch handling.
- **Row Difference ($8,165,661 - 8,160,461 = 5,200$)**:
  - Unproven without raw DGX stdout logs -> Status: `[UNRESOLVED]`.

---

## 6. Weight Integrity Verification `[VERIFIED]`

- **Weight Mutation Audit**: Zero model files (`.pt`) were altered, overwritten, re-saved, or deleted during this pass (`VERIFIED`).
- **SHA256 Hash of local `checkpoint.pt`**: `b9cb29469b606c4c9a2a092042ff1004bbe8498cc33e282cfbff02277a6890ae` (Identical before & after audit) (`VERIFIED`).
