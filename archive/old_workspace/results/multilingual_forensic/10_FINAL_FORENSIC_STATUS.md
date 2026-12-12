# Final Forensic Status

**Audit Date**: 2026-08-14
**Forensic Session**: READ-ONLY. Zero production modifications.

---

## Repository State

- `git status --short`: **CLEAN** (empty output, zero tracked modifications)
- All production source files: **UNTOUCHED**
- All production configs: **UNTOUCHED**
- All forensic artifacts created under: `results/multilingual_forensic/` (untracked)
- No commits or pushes performed

## Dataset State

| Property | Value |
|---|---|
| Path | `meditriage/data/processed/dataset.parquet` |
| File size | 1,306,576,608 bytes |
| On-disk SHA256 | `f36c2ae25315c43036dd80e24557dc4852d024bddaaca82bcd4bd9bcfbc149c8` |
| Audit-prompt reference SHA | `bc9160fcb8e6e4413e7a4e06d2dcab5e0e1c84b17f801f9eb364acb82192f9fb` |
| SHA match | NO — pre-existing discrepancy (content identical, binary hash differs) |
| Total rows | 10,230,264 |
| Train rows | 8,183,157 |
| Validation rows | 1,024,105 |
| Test rows | 1,023,002 |
| Languages | `en` (10,192,539 / 99.63%), `hi-en` (37,725 / 0.37%) |
| Devanagari characters | 0 |
| Modified during forensic session | **NO** |

## Checkpoint State

| Property | Value |
|---|---|
| Path | `results/xlm_roberta_large/checkpoint.pt` |
| File size | 1,112,416,777 bytes |
| SHA256 (computed) | `4479b86db7eb946209e19a5cedb30adeb3863f694dc5b19a51840479d0ddf7fc` |
| SHA256 (.sha256 file) | `4479b86db7eb946209e19a5cedb30adeb3863f694dc5b19a51840479d0ddf7fc` |
| SHA match | **YES — cryptographically verified** |
| Last modified | 2026-08-05T20:58:18 |
| `best_model.pt` exists | **NO** — absent from Windows clone |
| DGX `best_model.pt` SHA | `9b4a15e1...` (from audit prompt, not on this clone) |
| Modified during forensic session | **NO** |

## Architecture State

| Property | Value |
|---|---|
| Checkpoint architecture | `MediTriageTransformer` (xlm-roberta-base + 2 classifiers) |
| Backbone | `xlm-roberta-base` (768 hidden, 12 layers, 250K vocab) |
| Specialist head | 13 classes, shape [13, 768] |
| Severity head | 5 classes, shape [5, 768] |
| E-PATH components in checkpoint | **ZERO** (no DCES, DCRR, CTB, DCP, AMCO, DCCF) |
| E-PATH source code | Fully implemented in `models/emergent_path_triage/` |
| Architecture modified during session | **NO** |

## Multilingual Dataset State

| Language | Designed | Actual Rows | Actual % | Status |
|---|---|---|---|---|
| English (en) | ✅ | 10,192,539 | 99.63% | Present |
| Hindi Devanagari (hi) | ✅ | 0 | 0.00% | **ABSENT** |
| Roman Hindi (hi-Latn) | ✅ | 0 | 0.00% | **ABSENT** |
| Hinglish (hi-en) | ✅ | 37,725 | 0.37% | Incidental (L3Cube only) |
| Code-switched (en-hi) | ✅ | 0 | 0.00% | **ABSENT** |

## Regex State

- English severity heuristic regex: **ACTIVE** in production dataset enrichment
- Multilingual regex (Devanagari detection, Hinglish boundaries, translation validation): **IMPLEMENTED but UNREACHABLE** — all reside in modules behind the Stage 5 no-op
- Regex-based multilingual data generation: **NOT OCCURRING**

## Augmentation State

| Engine | Implemented | Connected to Orchestrator | Executed | Rows Generated |
|---|---|---|---|---|
| MultilingualTranslator | YES | NO (Stage 5 no-op) | NO | 0 |
| OfflineMultilingualProvider | YES | NO | NO | 0 |
| ClinicalLinguisticVariationEngine | YES | NO | NO | 0 |
| ClinicalPhenotypeAugmentationEngine | YES | NO | NO | 0 |
| ClinicalHardNegativeEngine | YES | NO | NO | 0 |

**Root cause**: `orchestrator.py:171-174` copies files instead of calling `apply_augmentation()`.

## Training Lineage State

| Property | Value |
|---|---|
| Checkpoint epoch | 0 |
| Checkpoint global_step | 0 |
| Train time | 0.0 seconds |
| Test rows evaluated | 800 |
| CUDA/GPU | None/None (CPU only) |
| Dataset manifest hash | "unknown" |
| Specialist F1 | 0.007 (near-random) |
| Assessment | Smoke-test artifact, NOT a production-trained model |

## Evaluation State

| Evaluation | Evidence |
|---|---|
| Local (checkpoint.pt) | 800 test rows, near-random metrics — smoke test |
| DGX (best_model.pt) | 778,991 test rows, dept acc 0.922, sev acc 0.895 — from audit prompt |
| Per-language evaluation | **NEVER PERFORMED** |
| Multilingual evaluation | **NEVER PERFORMED** |

## Architecture Drift State

| Drift | Severity |
|---|---|
| Folder name `xlm_roberta_large` vs actual weights `xlm-roberta-base` | YELLOW |
| E-PATH source code vs no E-PATH in checkpoint | RED |
| checkpoint.pt (smoke) vs best_model.pt (production, absent) | RED |

## Critical Findings

1. **Stage 5 is a NO-OP**: The orchestrator copies files without calling augmentation. This is the root cause disconnecting the entire multilingual subsystem.
2. **Zero Devanagari text**: Independent script detection found zero Devanagari characters across 100K sampled rows.
3. **Dataset is 99.63% English**: Only L3Cube provides non-English content (37,725 Hinglish rows, 0.37%).
4. **Checkpoint is a smoke test**: epoch=0, 800 test rows, CPU-only, near-random metrics. The production DGX `best_model.pt` is absent.
5. **E-PATH architecture is orphaned**: Source code is complete but no trained E-PATH weights exist on this clone.
6. **CJK contamination**: ~2.6M meddialog_en rows contain Chinese text mislabeled as English.
7. **Dataset SHA discrepancy**: On-disk SHA differs from audit-prompt reference (pre-existing, not caused by this session).

## Proven Facts

- ✅ Dataset has 10,230,264 rows from 13 sources
- ✅ Only 2 language labels exist: `en`, `hi-en`
- ✅ Zero Devanagari characters in dataset
- ✅ Stage 5 augmentation is a file-copy no-op
- ✅ Checkpoint.pt is xlm-roberta-base with standard classifier heads
- ✅ Zero E-PATH components in checkpoint
- ✅ Checkpoint SHA matches .sha256 sidecar file
- ✅ All multilingual engines are implemented but never invoked
- ✅ Zero production files modified during forensic session

## Unproven Claims

- ❓ Whether DGX `best_model.pt` used multilingual data (artifact not available)
- ❓ Whether any multilingual evaluation was ever performed
- ❓ Whether vocab injection was ever applied during training
- ❓ The exact dataset used to produce the DGX evaluation metrics
- ❓ Whether `checkpoint.pt` and `best_model.pt` are from the same training run

## Safety / Immutability Gate

| Check | Result |
|---|---|
| Training run | **NOT RUN** |
| Evaluation run | **NOT RUN** |
| Dataset modified | **NO** |
| Checkpoint modified | **NO** |
| Production code modified | **NO** |
| Production config modified | **NO** |
| Architecture modified | **NO** |
| Forensic artifacts created | **YES** (under `results/multilingual_forensic/`) |
| Multilingual training proven | **FALSE** |
| Multilingual dataset proven | **FALSE** |
| Regex multilingual generation proven | **FALSE** |
| Architecture identity proven | **UNKNOWN** (best_model.pt absent) |
| Architecture drift detected | **TRUE** |
