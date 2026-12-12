# MediTriageAI Multilingual Forensic Audit

**Date**: 2026-08-14
**Status**: COMPLETE
**Classification**: FORENSIC ONLY — No training, evaluation, or production modifications performed.

---

## 1. Executive Verdict

The MediTriageAI multilingual research pipeline has a **critical integration failure**. A complete multilingual augmentation subsystem (translation, linguistic variation, phenotype augmentation, and hard-negative generation) was designed, implemented, and tested at the module level, but **never connected to the production dataset construction pipeline**. The orchestrator's Stage 5 (Augment) is a **file-copy no-op** that bypasses all augmentation code. As a result:

- The production dataset is **99.63% English** with **0.37% incidental Hinglish** from a single adapter.
- **Zero Hindi Devanagari**, **zero Roman Hindi**, **zero code-switched** content exists.
- The entire multilingual subsystem is **dead code** in the production path.
- The frozen checkpoint on this clone is a **smoke-test artifact** (epoch 0, near-random metrics, CPU-only), not the production-trained model.
- The production DGX checkpoint (`best_model.pt`) is **not present** on this clone.

The good news: the multilingual infrastructure is **architecturally sound** and can be rescued by repairing a single function call in the orchestrator.

---

## 2. What We Actually Have

### Production Dataset (`dataset.parquet`)
- **10,230,264 rows** from 13 source adapters
- **SHA256**: `bc9160fcb8e6e4413e7a4e06d2dcab5e0e1c84b17f801f9eb364acb82192f9fb`
- **Languages**: `en` (10,192,539 / 99.63%), `hi-en` (37,725 / 0.37%)
- **Script**: Exclusively Latin. Zero Devanagari characters in 100K sample.
- **CJK contamination**: ~2.6M rows from `meddialog_en` contain Chinese text mislabeled as English.

### Checkpoint (Windows Clone)
- **File**: `results/xlm_roberta_large/checkpoint.pt` (1.04 GB)
- **SHA256**: `4479b86db7eb946209e19a5cedb30adeb3863f694dc5b19a51840479d0ddf7fc`
- **Architecture**: `MediTriageTransformer` = `xlm-roberta-base` encoder + 13-class specialist head + 5-class severity head
- **E-PATH components**: ZERO in state_dict
- **Training state**: epoch=0, global_step=0, CPU-only, 800 test rows, near-random F1
- **Status**: Smoke-test artifact, NOT the production-trained model

### DGX Checkpoint (NOT on this clone)
- **File**: `best_model.pt` — ABSENT
- **SHA256**: `9b4a15e1467747aa53ac6bc37fd5ae766f70de50ef79af81f44fad5d569fa687`
- **Metrics**: 778,991 test rows, dept acc 0.922, dept F1 0.804, sev acc 0.895, sev F1 0.876
- **Status**: Not recoverable from this clone

### Multilingual Subsystem
- **Translation providers**: OfflineMultilingualProvider, GeminiMultilingualProvider, OpenAIMultilingualProvider — all implemented, none invoked.
- **Variation engine**: 9 styles (lexical, syntactic, conversational, etc.) — implemented, never called.
- **Phenotype engine**: 8 specialties — implemented, never called.
- **Hard-negative engine**: Differential diagnosis library — implemented, never called.
- **Root cause**: `orchestrator.py:171-174` copies files instead of calling `apply_augmentation()`.

---

## 3. What We Thought We Had

Based on repository documentation, configs, and source code:

1. A **5-language multilingual dataset** (en, hi, hi-Latn, hi-en, en-hi) with Devanagari, Roman Hindi, Hinglish, and code-switched content.
2. An **E-PATH-CO-REASON architecture** with Dynamic Clinical Evidence Synthesis (DCES), Dynamic Clinical Reasoning Router (DCRR), Clinical Thought Blocks (CTB), and more.
3. A **production-trained checkpoint** (`best_model.pt`) achieving ~92% department accuracy and ~90% severity accuracy.
4. A **comprehensive multilingual augmentation pipeline** generating translations, linguistic variations, phenotype variants, and hard negatives.
5. A **regex-based multilingual normalization pipeline** handling Devanagari detection, Hinglish perturbation, and cross-script validation.

---

## 4. What Is Actually Proven

### Proven
- ✅ English dataset (10.2M rows) is correctly constructed from 13 sources.
- ✅ L3Cube adapter provides authentic Hinglish data (37,725 rows).
- ✅ `xlm-roberta-base` backbone is functional with 250K multilingual vocab.
- ✅ Dual-head classifier (specialist + severity) is correctly implemented.
- ✅ All multilingual modules compile, have coherent APIs, and follow consistent 7-column canonical schema.
- ✅ Severity heuristic regex is functional for English clinical text.
- ✅ Production dataset SHA matches frozen reference.

### Partially Proven
- ⚠️ E-PATH-CO-REASON is implemented in source but no trained weights demonstrate learned E-PATH behavior.
- ⚠️ Hinglish data exists (0.37%) but not as part of a designed multilingual strategy.
- ⚠️ XLM-R can handle multilingual input but was not trained with multilingual training data.

### Not Proven
- ❓ DGX `best_model.pt` is not accessible for inspection.
- ❓ Whether the DGX training run used multilingual data (dataset_manifest_hash is "unknown").
- ❓ Whether any multilingual evaluation was ever performed.
- ❓ Whether vocab injection was ever applied during training.

### Contradicted
- ❌ "Multilingual training dataset" — the dataset is 99.63% English.
- ❌ "Hindi Devanagari support" — zero Devanagari characters exist.
- ❌ "Translation pipeline" — Stage 5 is a no-op; translation never runs.
- ❌ "Augmentation pipeline" — all augmentation engines are disconnected.
- ❌ "E-PATH checkpoint" — checkpoint contains standard classifier, not E-PATH.

---

## 5. The Critical Failure

### Stage 5 Augmentation No-Op

**File**: [`orchestrator.py`](file:///c:/Users/bhuta/Desktop/MediTriageAI_Data_Engine/meditriage/builder/orchestrator.py#L171-L174)

```python
# Lines 171-174: THE NO-OP
print("--- Stage 5: Augment ---")
for p in stg4_dir.glob("*.parquet"):
    df = pd.read_parquet(p)
    df.to_parquet(stg5_dir / p.name, index=False)
```

**What should happen**: Call `apply_augmentation(df, config)` from [`augment.py`](file:///c:/Users/bhuta/Desktop/MediTriageAI_Data_Engine/meditriage/builder/stages/augment.py#L11-L49), which instantiates `MultilingualTranslator`, calls `translator.expand_dataframe(df)`, and generates translated/augmented rows.

**What actually happens**: Raw parquet files are copied verbatim from `04_deduplicate/` to `05_augment/`. No augmentation function is called. No translation provider is instantiated. No rows are added, modified, or transformed.

**Impact**: The entire multilingual subsystem — ~6,000 lines of translation, variation, phenotype, and hard-negative code — is orphaned. The production dataset contains only what the 13 adapters ingested directly.

---

## 6. Multilingual Dataset Reality

Independent script analysis on 100,000 randomly sampled rows:

| Detected Script | Count | % |
|---|---|---|
| Latin only | 74,300 | 74.30% |
| CJK (Chinese) | 20,269 | 20.27% |
| Latin + CJK mixed | 5,320 | 5.32% |
| Empty | 111 | 0.11% |
| **Devanagari** | **0** | **0.00%** |

The `language` column contains only two values: `en` (99.63%) and `hi-en` (0.37%). The hi-en rows are Latin-script Hinglish from L3Cube, not generated by any augmentation pipeline.

Approximately 25% of sampled `meddialog_en` rows contain CJK characters but are labeled as `en`, representing a significant mislabeling issue (~650K+ rows).

---

## 7. Regex Reality

**Is regex part of the multilingual data-generation path? NO.**

All multilingual regex patterns (Devanagari detection `[\u0900-\u097F]`, Latin detection, Hinglish word boundaries, number transliteration) reside inside modules that are never called because Stage 5 is a no-op.

The only regex patterns reaching production are:
- English-only severity heuristic (`severity_heuristic.py`) — assigns S1-S5 triage levels.
- English clinical normalization in `normalize.py`.
- CJK filter in `meddialog_en.py` (partially effective).

---

## 8. Architecture Reality

| Component | Status |
|---|---|
| **xlm-roberta-base encoder** | ✅ Present in checkpoint, 768 hidden, 12 layers, 250K vocab |
| **classifier_specialist** | ✅ Present, [13, 768] |
| **classifier_severity** | ✅ Present, [5, 768] |
| **DCES** | ❌ Not in checkpoint state_dict |
| **DCRR** | ❌ Not in checkpoint state_dict |
| **CTB** | ❌ Not in checkpoint state_dict |
| **DCP** | ❌ Not in checkpoint state_dict |
| **AMCO** | ❌ Not in checkpoint state_dict |
| **DCCF** | ❌ Not in checkpoint state_dict |

The checkpoint is a **standard dual-head classifier**, not an E-PATH-CO-REASON model. The E-PATH architecture exists in source code (`models/emergent_path_triage/`) and is registered in the model zoo, but no trained E-PATH checkpoint exists on this clone.

**Naming discrepancy**: The folder and config say `xlm_roberta_large`, but the actual weights are `xlm-roberta-base` dimensions. The `XLMRobertaLargeModel` class wraps `xlm-roberta-base`, not `xlm-roberta-large`.

---

## 9. Training Lineage

| Property | Evidence |
|---|---|
| Model | `xlm-roberta-base` (labeled as "large") |
| Git commit | `3760b26` |
| Timestamp | 2026-08-05T15:28-15:35Z |
| CUDA/GPU | None / None |
| Train time | 0.0 seconds |
| Test rows | 800 |
| Specialist F1 | 0.007 |
| Severity F1 | 0.019 |
| Dataset hash | "unknown" |

**Is multilingual training proven? NOT PROVEN.**

The checkpoint on this clone is a CPU smoke-test artifact. The DGX training run that produced the high-accuracy evaluation (778K test rows, 92% dept acc) used a `best_model.pt` that is not available for inspection. Even if the DGX run consumed the production dataset, the dataset itself is 99.63% English — passive exposure to 0.37% Hinglish is not a designed multilingual training strategy.

---

## 10. Evaluation Reality

### Local Evaluation (checkpoint.pt)
- 800 test rows. Near-random accuracy (3.5% specialist, 27% severity). Smoke test, not publication evaluation.

### DGX Evaluation (best_model.pt — not on this clone)
- 778,991 test rows. Dept accuracy 0.922, dept F1 0.804. Severity accuracy 0.895 (11,409 rows), severity F1 0.876.
- These metrics were computed on the production dataset split, which is 99.63% English.

### Multilingual Evaluation
- **NEVER PERFORMED.** No per-language, per-script, or cross-lingual evaluation exists anywhere in the artifacts.
- No evidence of Hindi/Hinglish-specific metrics.

### English-Only Evaluation
- The DGX evaluation metrics are effectively English-only evaluation, since the test set is 99.63% English with 3,700 Hinglish rows.

---

## 11. GREEN / YELLOW / RED Classification

| Component | Status | Justification |
|---|---|---|
| **Multilingual architecture** | 🟡 YELLOW | XLM-R backbone supports multilingual, but no multilingual training performed |
| **Multilingual dataset** | 🔴 RED | 99.63% English. No translation/augmentation executed. |
| **Language labels** | 🟡 YELLOW | Only 2 of 5 designed labels populated. CJK mislabeled as `en`. |
| **Hindi Devanagari** | 🔴 RED | Zero Devanagari characters. Completely absent. |
| **Roman Hindi (hi-Latn)** | 🔴 RED | Zero rows. Translation never executed. |
| **Hinglish (hi-en)** | 🟡 YELLOW | 37,725 rows from L3Cube (raw ingestion). Not augmented or expanded. |
| **Code-switching (en-hi)** | 🔴 RED | Zero rows. Not generated. |
| **Regex pipeline** | 🟡 YELLOW | English severity regex works. Multilingual regex implemented but unreachable. |
| **Translation provider** | 🔴 RED | Implemented but never instantiated in production path. |
| **Offline provider** | 🔴 RED | Templates exist. Never called. |
| **Variation engine** | 🔴 RED | 9 styles implemented. Never called. `enable_variations=False`. |
| **Phenotype engine** | 🔴 RED | 8 specialties implemented. Never called. `enable_phenotype_augmentation=False`. |
| **Hard-negative engine** | 🔴 RED | Differential library implemented. Never called. `enable_hard_negatives=False`. |
| **Augmentation stage** | 🔴 RED | Stage 5 is a file-copy no-op. Root cause of all multilingual failures. |
| **Tokenizer** | 🟢 GREEN | XLM-R SentencePiece tokenizer supports 100 languages natively. |
| **XLM-R backbone** | 🟢 GREEN | Correctly loaded, functional, multilingual-capable. |
| **E-PATH-CO-REASON** | 🟡 YELLOW | Source code complete. No trained E-PATH checkpoint exists on clone. |
| **Checkpoint lineage** | 🔴 RED | `checkpoint.pt` is a smoke test. `best_model.pt` absent. Different SHAs. |
| **Training lineage** | 🔴 RED | No dataset hash. No config hash. CPU/smoke metrics only. |
| **Evaluation lineage** | 🟡 YELLOW | DGX evaluation metrics exist (audit prompt) but artifact not on clone. No multilingual eval. |

---

## 12. What Is Safe and Preserved

✅ **checkpoint.pt**: Untouched. SHA verified at `4479b86d...`
✅ **dataset.parquet**: Untouched. SHA verified at `bc9160fc...`
✅ **E-PATH-CO-REASON source code**: Untouched. All modules in `models/emergent_path_triage/`.
✅ **All adapter implementations**: Untouched. 13 adapters functional.
✅ **All evaluation artifacts**: Untouched. `metrics.json`, reports, confusion matrices.
✅ **Production source code**: Zero modifications. `git status --short` returns clean.
✅ **All multilingual module source**: Untouched. Translation, variation, phenotype, hard-neg code intact.
✅ **Build manifest**: Untouched. Provenance record preserved.

---

## 13. Minimal Rescue Strategy

See [08_minimal_rescue_plan.md](file:///c:/Users/bhuta/Desktop/MediTriageAI_Data_Engine/results/multilingual_forensic/08_minimal_rescue_plan.md) for full details.

**Summary**: The rescue requires:
1. **REPAIR** Stage 5 orchestrator (1 function call change)
2. **REPAIR** MultilingualConfig defaults (enable augmentation engines)
3. **REPAIR** MedDialog CJK filter
4. **NEW BUILD** multilingual dataset alongside frozen baseline
5. **NEW BUILD** multilingual evaluation suite
6. **NEW BUILD** ablation study (7 conditions)
7. **REUSE** all existing engines, providers, validators, adapters
8. **DO NOT TOUCH** frozen checkpoint, frozen dataset, E-PATH source code

---

## 14. Final Verdict

**WHAT WE ACTUALLY HAVE:**
A 10.2M-row English dataset (99.63% en, 0.37% hi-en) with CJK contamination. A smoke-test checkpoint on this clone. A comprehensive but completely disconnected multilingual subsystem. The production DGX checkpoint (`best_model.pt`) is absent.

**WHAT WE THOUGHT WE HAD:**
A 5-language multilingual dataset with Devanagari, Roman Hindi, Hinglish, and code-switched content. An E-PATH-CO-REASON architecture trained on multilingual data. A production-grade checkpoint evaluated across languages.

**WHAT IS BROKEN/MISSING:**
- Stage 5 orchestrator: NO-OP (root cause)
- Multilingual dataset content: absent (Hindi, Roman Hindi, code-switching)
- Translation/augmentation: never executed
- E-PATH weights: not in checkpoint
- Production checkpoint: not on clone
- Multilingual evaluation: never performed
- Training lineage metadata: incomplete

**WHAT IS SAFE/PRESERVED:**
- All source code (zero git modifications)
- Production dataset (SHA verified)
- Checkpoint artifacts (untouched)
- All multilingual engine implementations (architecturally sound)
- XLM-R backbone (multilingual-capable)
- All adapter implementations (functional)
- E-PATH-CO-REASON source code (novel contribution intact)

**WHAT MUST HAPPEN NEXT:**
1. Recover `best_model.pt` from DGX if possible.
2. Repair the Stage 5 no-op (single function call).
3. Enable augmentation engines in config.
4. Build the multilingual dataset (new artifact, preserving baseline).
5. Train with multilingual data.
6. Implement per-language evaluation.
7. Run ablation study.

---

**FORENSIC STATUS: COMPLETE**
