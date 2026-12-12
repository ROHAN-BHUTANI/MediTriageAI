# 01 — Pipeline Lineage Report

## Complete Data Flow: RAW → TRAINING

### Stage 1: Ingest
**Caller:** `Builder.build()` → `orchestrator.py:79-104`
**Function:** Each adapter's `.ingest(raw_path)` yields DataFrame chunks.
**Output:** Parquet shards in `build_temp/01_ingest/`

| Adapter | Source | Language Label | Script |
|---|---|---|---|
| MTSamplesAdapter | mtsamples | `en` | Latin |
| PMCPatientsAdapter | pmc_patients | `en` | Latin |
| MedqaUsmleAdapter | medqa_usmle | `en` | Latin |
| MedicalMeadowMedqaAdapter | medical_meadow_medqa | `en` | Latin |
| Symptom2DiseaseAdapter | symptom2disease | `en` | Latin |
| ChatDoctorHealthcareMagicAdapter | chatdoctor_healthcaremagic | `en` | Latin |
| ChatDoctorIcliniqAdapter | chatdoctor_icliniq | `en` | Latin |
| NeissAdapter | neiss | `en` | Latin |
| NhamcsEdAdapter | nhamcs_ed | `en` | Latin |
| FedmmlEdTriageAdapter | fedmml_ed_triage | `en` | Latin |
| KaggleMedicalTriageAdapter | kaggle_medical_triage | `en` | Latin |
| **L3CubeCodeMixedAdapter** | **l3cube_code_mixed** | **`hi-en`** | **Latin (Hinglish)** |
| MeddialogEnAdapter | meddialog_en | `en` | Latin (+CJK contamination) |

### Stage 2: Normalize
**Caller:** `orchestrator.py:108-111`
**Behavior:** **PASS-THROUGH** — copies parquet files unchanged.
```python
for p in stg1_dir.glob("*.parquet"):
    df = pd.read_parquet(p)
    df.to_parquet(stg2_dir / p.name, index=False)
```

### Stage 3: Validate
**Caller:** `orchestrator.py:113-125`
**Behavior:** Ensures columns exist (`dataset_source`, `raw_text`, `triage_level`, `department`, `language`). Adds `None` for missing columns. No row filtering.

### Stage 4: Deduplicate
**Caller:** `orchestrator.py:127-169`
**Behavior:** Hash-based exact text deduplication with priority ordering.

### Stage 5: Augment ⚠️ CRITICAL NO-OP
**Caller:** `orchestrator.py:171-174`
**Actual behavior:**
```python
print("--- Stage 5: Augment ---")
for p in stg4_dir.glob("*.parquet"):
    df = pd.read_parquet(p)
    df.to_parquet(stg5_dir / p.name, index=False)
```
**FINDING:** Stage 5 is a **pure file copy**. The `apply_augmentation()` function in `augment.py` is **never called**. `MultilingualTranslator` is **never instantiated**. No translation, variation, phenotype, or hard-negative generation occurs.

### Stage 6: Split
**Caller:** `orchestrator.py:176-204`
**Behavior:** Deterministic MD5-hash-based split assignment (80/10/10).

### Stage 7: Export
**Caller:** `orchestrator.py:206-300+`
**Output:** `meditriage/data/processed/dataset.parquet` with 7 canonical columns.
**Schema:** `id, split, dataset_source, language, raw_text, department, triage_level`

### Training Data Loading
**Caller:** `src/dataset.py:load_split_rows()` → `scripts/train.py`
**Path:** Reads `dataset.parquet` → applies `validate_and_translate_schema()` → filters by split → maps labels → returns dicts.
**Language column:** Passed through to `MediTriageDataset.__getitem__()` but NOT used by the model. The model receives only `input_ids` and `attention_mask`.

## Conclusion

The production dataset is built from 13 adapters. Only L3Cube provides non-English (`hi-en`) data natively. **No multilingual augmentation occurs** because Stage 5 is a no-op.
