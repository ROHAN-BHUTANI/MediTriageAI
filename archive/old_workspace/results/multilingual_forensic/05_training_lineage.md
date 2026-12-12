# 05 — Training Lineage Report

## Available Evidence

### Primary Evidence: `results/xlm_roberta_large/metadata.json`
```json
{
  "git_commit_hash": "3760b26e57599c4faadb9728f7470b19c1cc74e5",
  "active_branch": "training-pipeline",
  "timestamp": "2026-08-05T15:35:05Z",
  "python_version": "3.12.10",
  "pytorch_version": "2.4.1+cpu",
  "cuda_version": "None",
  "transformers_version": "4.44.2",
  "gpu_model": "None",
  "random_seed": 1337,
  "experiment_configuration": {}
}
```

### Primary Evidence: `results/xlm_roberta_large/metrics.json`
- `model_display_name`: "XLM-RoBERTa-large"
- `model_short_name`: "xlm_roberta_large"
- `n_test_rows`: 800
- `train_time_seconds`: 0.0
- `evaluated_at`: "2026-08-05T15:35:04Z"
- `specialist_macro_f1`: 0.0066 (near-random)
- `severity_macro_f1`: 0.019 (near-random)

### Primary Evidence: checkpoint.pt internal metadata
- `backbone_name`: "xlm-roberta-base"
- `epoch`: 0
- `global_step`: 0
- `dataset_manifest_hash`: "unknown"

### Primary Evidence: `meditriage/data/processed/build_manifest.json`
- Build timestamp: 1785595049 (2026-08-01 ~06:47 UTC)
- 13 adapters listed with versions
- Build duration: 2616.86 seconds

---

## Reconstructed Training Lineage

| Property | Value | Source |
|---|---|---|
| Model class | `XLMRobertaLargeModel` | checkpoint config |
| Backbone | `xlm-roberta-base` | checkpoint weights |
| Git commit | `3760b26` | metadata.json |
| Branch | `training-pipeline` | metadata.json |
| Timestamp | 2026-08-05T15:28-15:35Z | checkpoint + metadata |
| Python | 3.12.10 | metadata.json |
| PyTorch | 2.4.1+cpu | metadata.json |
| CUDA | **None** | metadata.json |
| GPU | **None** | metadata.json |
| Random seed | 1337 | metadata.json |
| Dataset path | NOT PROVEN FROM AVAILABLE ARTIFACTS | `dataset_manifest_hash: "unknown"` |
| Dataset SHA | NOT PROVEN FROM AVAILABLE ARTIFACTS | |
| Epochs completed | 0 (or 1 — instrumentation gap) | checkpoint |
| Batch size | NOT PROVEN FROM AVAILABLE ARTIFACTS | |
| Learning rate | NOT PROVEN FROM AVAILABLE ARTIFACTS | |
| Test rows evaluated | 800 | metrics.json |
| Train time | 0.0 seconds (smoke mode) | metrics.json |

## Critical Analysis

### DID THE TRAINING RUN USE MULTILINGUAL DATA?

**NOT PROVEN**

Evidence for this conclusion:

1. **`dataset_manifest_hash: "unknown"`** — no dataset fingerprint recorded.
2. **`experiment_configuration: {}`** — no augmentation/multilingual config recorded.
3. **`train_time_seconds: 0.0`** — suggests a smoke test, not a full publication training run.
4. **`n_test_rows: 800`** — matches the smoke mode cap of 800, confirming this was a smoke run.
5. **Near-random F1 scores** (specialist 0.007, severity 0.019) — consistent with untrained or minimally-trained model.
6. **epoch=0, global_step=0** — no evidence of training progression.
7. **No CUDA, no GPU** — trained on CPU, confirming this is NOT the production DGX run.

### What about the DGX evaluation results?

The user's audit prompt references a **different evaluation** with:
- 778,991 test rows (vs 800 in this checkpoint's metrics)
- Department accuracy 0.922 (vs 0.035 here)
- Severity accuracy 0.895 (vs 0.269 here)
- `best_model.pt` (which does not exist on this clone)

> [!CAUTION]
> **The checkpoint.pt on this Windows clone is NOT the same artifact that produced the DGX evaluation results.** The DGX run used a `best_model.pt` with SHA `9b4a15e1...`, evaluated 778,991 test rows with high accuracy. The local `checkpoint.pt` has SHA `4479b86d...`, evaluated 800 rows at near-random accuracy. These are DIFFERENT checkpoints from DIFFERENT runs.

### Was the DGX run multilingual?

**NOT PROVEN FROM AVAILABLE ARTIFACTS**

The production dataset contains 37,725 hi-en rows (0.37%), so ANY training run on this dataset would passively consume those rows. But:
- No evidence of active multilingual augmentation.
- No evidence of translation or variation generation.
- No evidence of Devanagari, Roman Hindi, or code-switched data generation.
- The 0.37% Hinglish exposure is incidental, not a designed multilingual training strategy.
