# Checkpoint Identity Report

## Checkpoint A: `results/xlm_roberta_large/checkpoint.pt` (Windows Clone)

| Property | Value | Source |
|---|---|---|
| **Path** | `results/xlm_roberta_large/checkpoint.pt` | File system |
| **Exists** | YES | Verified |
| **File size** | 1,112,416,777 bytes (~1.04 GB) | `os.path.getsize()` |
| **SHA256 (.sha256 file)** | `4479b86db7eb946209e19a5cedb30adeb3863f694dc5b19a51840479d0ddf7fc` | `checkpoint.pt.sha256` |
| **Committed to git** | NO | `git log -- results/xlm_roberta_large/checkpoint.pt` returned empty |
| **Checkpoint version** | 3.0 | `checkpoint["version"]` |
| **Timestamp** | 2026-08-05T15:28:12.042125+00:00 | `checkpoint["timestamp"]` |
| **Backbone name** | `xlm-roberta-base` | `checkpoint["backbone_name"]` |
| **Config model_cls** | `XLMRobertaLargeModel` | `checkpoint["config"]["model_cls"]` |
| **Model short name** | `xlm_roberta_large` | `checkpoint["model_short_name"]` |
| **Epoch** | 0 | `checkpoint["epoch"]` |
| **Global step** | 0 | `checkpoint["global_step"]` |
| **Experiment ID** | "unknown" | `checkpoint["experiment_id"]` |
| **Config hash** | "unknown" | `checkpoint["config_hash"]` |
| **Dataset manifest hash** | "unknown" | `checkpoint["dataset_manifest_hash"]` |
| **Tokenizer hash** | "unknown" | `checkpoint["tokenizer_hash"]` |
| **State dict keys** | 203 | `len(checkpoint["model_state_dict"])` |
| **Total parameters** | 278,087,442 | Sum of all tensor elements |
| **Hidden size** | 768 | `word_embeddings.weight` shape[1] |
| **Vocab size** | 250,041 | `word_embeddings.weight` shape[0] |
| **Num layers** | 12 | Max layer index + 1 |
| **Specialist head** | [13, 768] weight + [13] bias | `classifier_specialist.*` |
| **Severity head** | [5, 768] weight + [5] bias | `classifier_severity.*` |
| **E-PATH components** | ZERO | No dces/dcrr/ctb/dcp/amco/dccf keys |
| **Optimizer state** | NOT PRESENT | No optimizer key |
| **Scheduler state** | NOT PRESENT | No scheduler key |
| **Duplicate state_dict** | YES — both `model_state_dict` and `state_dict` exist with identical 203 keys | Checkpoint inspection |

### Metadata.json (same directory)

| Property | Value |
|---|---|
| Git commit | `3760b26e57599c4faadb9728f7470b19c1cc74e5` |
| Branch | `training-pipeline` |
| Timestamp | 2026-08-05T15:35:05Z |
| PyTorch | 2.4.1+cpu |
| CUDA | None |
| GPU | None |
| Seed | 1337 |

### Metrics.json (same directory)

| Property | Value |
|---|---|
| n_test_rows | 800 (smoke mode) |
| train_time_seconds | 0.0 |
| specialist_macro_f1 | 0.0066 (near-random) |
| severity_macro_f1 | 0.019 (near-random) |

---

## Checkpoint B: `results/xlm_roberta_large/best_model.pt` (DGX Evidence)

> [!IMPORTANT]
> This file does **NOT exist** on the current Windows clone. The following data comes from the user's audit prompt describing a previous DGX evaluation session.

| Property | Value | Source |
|---|---|---|
| **Path** | `results/xlm_roberta_large/best_model.pt` | Audit prompt |
| **Exists on Windows** | **NO** | `os.path.exists()` returned False |
| **SHA256** | `9b4a15e1467747aa53ac6bc37fd5ae766f70de50ef79af81f44fad5d569fa687` | Audit prompt |
| **Model** | XLM-RoBERTa-large | Audit prompt |
| **Test rows evaluated** | 778,991 | Audit prompt |
| **Department accuracy** | 0.921912 | Audit prompt |
| **Department macro F1** | 0.803810 | Audit prompt |
| **Severity accuracy** | 0.894732 | Audit prompt (11,409 supervised rows) |
| **Severity macro F1** | 0.875881 | Audit prompt |
| **Dataset SHA** | `bc9160fcb8e6e4413e7a4e06d2dcab5e0e1c84b17f801f9eb364acb82192f9fb` | Audit prompt |

---

## Comparison

| Property | checkpoint.pt (Windows) | best_model.pt (DGX) |
|---|---|---|
| SHA256 | `4479b86d...` | `9b4a15e1...` |
| Exists locally | YES | **NO** |
| Test rows | 800 | 778,991 |
| Specialist F1 | 0.007 | 0.804 |
| Severity F1 | 0.019 | 0.876 |
| Train time | 0.0s | NOT REPORTED |
| GPU | None (CPU) | NOT REPORTED |

---

## Verdict

**checkpoint_identity_proven: `null`**

The two artifacts have **different SHA256 hashes** and **dramatically different evaluation metrics**. They are almost certainly different files — `checkpoint.pt` appears to be a smoke-test/initialization artifact, while `best_model.pt` appears to be a fully-trained production model. However, without the actual `best_model.pt` file, the relationship cannot be definitively established (e.g., they could be different epochs of the same run, or entirely different training runs).
