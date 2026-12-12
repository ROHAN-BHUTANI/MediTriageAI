# 08 — Minimal Rescue Plan

> [!CAUTION]
> This is a DESIGN DOCUMENT ONLY. No implementation changes are authorized by this document. The frozen checkpoint, frozen dataset, production code, and configs remain untouched.

---

## Current Baseline

- **Dataset**: 10,230,264 rows. 99.63% English, 0.37% Hinglish (L3Cube). Zero Hindi Devanagari, zero Roman Hindi, zero code-switched.
- **Checkpoint**: `checkpoint.pt` on this clone is a smoke-test artifact (epoch 0, 800 test rows, near-random metrics). The DGX `best_model.pt` with high accuracy is not available on this clone.
- **Model**: `MediTriageTransformer` with `xlm-roberta-base` backbone, 13-class specialist head, 5-class severity head. No E-PATH components in trained weights.
- **Multilingual subsystem**: Fully implemented in source code but completely disconnected from the production orchestrator (Stage 5 no-op).

## What Must Be Preserved

| Component | Rationale | Action |
|---|---|---|
| E-PATH-CO-REASON source code | Novel research contribution | **DO NOT TOUCH** |
| XLM-R multilingual backbone | Already supports 100 languages natively | **REUSE** |
| Specialist head (13 classes) | Correct department taxonomy | **REUSE** |
| Severity head (5 classes) | Correct triage levels | **REUSE** |
| Current `checkpoint.pt` | Historical baseline artifact | **DO NOT TOUCH** |
| Current `dataset.parquet` | Historical baseline artifact | **DO NOT TOUCH** |
| Build manifest | Provenance record | **DO NOT TOUCH** |
| Dataset statistics | Provenance record | **DO NOT TOUCH** |
| All evaluation artifacts | Provenance record | **DO NOT TOUCH** |
| All adapter implementations | Correct and functional | **REUSE** |
| L3Cube adapter | Only current multilingual source | **REUSE** |

## What Must Be Repaired

| Component | Issue | Action |
|---|---|---|
| `orchestrator.py` Stage 5 | No-op file copy instead of calling `apply_augmentation()` | **REPAIR** — replace file copy with `apply_augmentation(df, config)` call |
| `MultilingualConfig` defaults | `enable_variations`, `enable_phenotype_augmentation`, `enable_hard_negatives` all default to `False` | **REPAIR** — enable for multilingual builds |
| MedDialog CJK contamination | ~2.6M rows contain CJK text labeled as `en` | **REPAIR** — strengthen CJK filter in `meddialog_en.py` |
| Checkpoint metadata | `dataset_manifest_hash`, `config_hash`, `experiment_id` all "unknown" | **REPAIR** — instrument checkpoint saving |

## What Must Be Rebuilt

| Component | Rationale | Action |
|---|---|---|
| Multilingual production dataset | Current dataset has zero generated multilingual content | **NEW BUILD** — run augmentation pipeline to create `dataset_multilingual.parquet` |
| Multilingual evaluation suite | No per-language evaluation exists | **NEW BUILD** |
| Language-stratified split | Current split is not language-aware | **NEW BUILD** — ensure proportional language representation |

## What Must NOT Be Touched

| Component | Rationale |
|---|---|
| `checkpoint.pt` | Frozen historical baseline |
| `best_model.pt` (if recovered from DGX) | Frozen production evaluation baseline |
| `dataset.parquet` | Frozen historical baseline |
| E-PATH-CO-REASON architecture source | Novel research contribution |
| `models/emergent_path_triage/*` | Architecture modules |
| Evaluation results (`metrics.json`, `classification_report.txt`, etc.) | Historical artifacts |

---

## Stage A — Multilingual Dataset Construction

**Action: NEW BUILD** (new dataset alongside frozen baseline)

1. Start from the current 13-adapter ingestion pipeline (**REUSE**)
2. After Stage 4 (deduplicate), invoke `apply_augmentation()` (**REPAIR** Stage 5)
3. Translation targets: `hi`, `hi-Latn`, `hi-en`, `en-hi` (**REUSE** config)
4. Use `OfflineMultilingualProvider` as deterministic baseline (**REUSE**)
5. Consider `GeminiMultilingualProvider` for higher-quality Hindi (**REUSE** — already implemented)
6. Generate unique sample IDs preserving lineage to source (`{source_id}::{target_lang}`)
7. Deduplication must be cross-lingual (same clinical meaning in different languages should NOT be deduplicated)
8. Output: `dataset_multilingual.parquet` (**NEW BUILD** — do not overwrite production dataset)

## Stage B — Regex + Language Normalization

**Action: REUSE existing + REPAIR CJK filter**

1. English severity regex (`severity_heuristic.py`): **REUSE** — proven functional
2. English medical normalization (`normalize.py`): **REUSE**
3. Devanagari detection regex (`validator.py:106`): **REUSE** — already implemented, just disconnected
4. Latin script detection regex (`validator.py:114`): **REUSE**
5. CJK filter in `meddialog_en.py:85`: **REPAIR** — strengthen to catch remaining CJK contamination
6. Hinglish perturbation (`hinglish_perturbation.py`): **REUSE** — fully implemented
7. Regex must NOT generate multilingual training records. Regex validates/normalizes only.

## Stage C — Translation / Augmentation

**Action: REPAIR orchestrator connection + REUSE engines**

1. `apply_augmentation()` in `augment.py`: **REUSE** — correctly implemented, just never called
2. `MultilingualTranslator` in `translator.py`: **REUSE** — complete orchestration logic
3. `OfflineMultilingualProvider`: **REUSE** — deterministic baseline translation
4. `ClinicalLinguisticVariationEngine`: **REUSE** — 9 variation styles implemented
5. `ClinicalPhenotypeAugmentationEngine`: **REUSE** — 8-specialty phenotype library
6. `ClinicalHardNegativeEngine`: **REUSE** — differential diagnosis library
7. Translation cache (`MultilingualCache`): **REUSE**
8. Quality validation (`ClinicalQualityValidator`): **REUSE**

## Stage D — Validation

**Action: REUSE**

1. Schema validation (`src/schema.py`): **REUSE**
2. Clinical quality validation (`multilingual/validator.py`): **REUSE** — Devanagari/Latin checks
3. Semantic preservation validation (variation/validator): **REUSE**
4. Phenotype validation: **REUSE**
5. Hard negative validation: **REUSE**
6. **NEW BUILD**: Cross-lingual leakage detection (same patient text in train and test across languages)
7. **NEW BUILD**: Language verification (independent script detection to confirm labels)

## Stage E — Split

**Action: REPAIR**

1. Current MD5-hash split logic: **REUSE** as base mechanism
2. **NEW BUILD**: Language-stratified split ensuring each language has proportional train/val/test representation
3. **NEW BUILD**: Source-language isolation — translations of test-split English records must not appear in train split

## Stage F — Multilingual Training

**Action: NEW BUILD** (new training run, not modifying frozen checkpoint)

1. Backbone: `xlm-roberta-base` (**REUSE**)
2. Architecture: Start with `MediTriageTransformer` (**REUSE**), then E-PATH-CO-REASON (**REUSE** source code)
3. Tokenizer: XLM-R tokenizer (**REUSE**) + vocab injection for Hinglish tokens (**REUSE** `vocab_injection.py`)
4. Specialist head: 13 classes (**REUSE**)
5. Severity head: 5 classes (**REUSE**)
6. Training config: Publication mode, full dataset (**REUSE** `TrainingConfig`)
7. Checkpoint: Save as NEW artifact, preserving frozen checkpoint
8. Reproducibility: Fixed seed, logged config hash, logged dataset manifest hash

## Stage G — Multilingual Evaluation

**Action: NEW BUILD**

1. Overall metrics (accuracy, macro F1, weighted F1): **REUSE** evaluation framework
2. Per-language metrics: **NEW BUILD**
3. Per-script metrics: **NEW BUILD**
4. Language × department confusion: **NEW BUILD**
5. Language × severity confusion: **NEW BUILD**
6. Calibration per language: **NEW BUILD**
7. Cross-lingual consistency: **NEW BUILD** (same clinical case in different languages should get same prediction)

## Stage H — Ablations

**Action: NEW BUILD**

| Ablation | Description | Purpose |
|---|---|---|
| English-only | Train on `en` rows only | Baseline |
| + L3Cube Hinglish | Add raw L3Cube hi-en rows | Quantify incidental multilingual benefit |
| + Translation (offline) | Add offline-translated hi, hi-Latn, hi-en, en-hi | Quantify translation augmentation |
| + Variation engine | Add linguistic variations | Quantify variation benefit |
| + Phenotype augmentation | Add phenotype variants | Quantify phenotype benefit |
| + Hard negatives | Add differential diagnosis negatives | Quantify hard negative benefit |
| Full system | All augmentation engines enabled | Full multilingual system |
| E-PATH vs MediTriageTransformer | Compare architectures with same multilingual data | Architecture contribution |
