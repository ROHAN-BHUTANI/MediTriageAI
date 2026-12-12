# 07 — Multilingual Gap Analysis

## Intended vs Actual: Evidence-Based Comparison

| Feature | Intended/Designed | Actually Proven | Status | Evidence |
|---|---|---|---|---|
| **English** | Primary language for all 12 English sources | 10,192,539 rows (99.63%) labeled `en`, Latin script confirmed | **GREEN** | Dataset forensic: all 12 English adapters produce `en` rows |
| **Hindi Devanagari** | `hi` target in `MultilingualConfig.target_languages`, Devanagari templates in `OfflineMultilingualProvider.TEMPLATES["hi"]`, Devanagari digit conversion in `offline.py:202-216` | **ZERO** Devanagari characters in 100K sample. Zero rows labeled `hi`. | **RED** | Script detection found 0 Devanagari. No `hi` label exists in dataset. Stage 5 augmentation is no-op. |
| **Roman Hindi (hi-Latn)** | `hi-Latn` target in config, `OfflineMultilingualProvider.DICTIONARY` has hi-Latn entries, `TEMPLATES["hi-Latn"]` exists | **ZERO** rows labeled `hi-Latn`. No evidence of hi-Latn generation. | **RED** | Language distribution shows only `en` and `hi-en`. Stage 5 is no-op. |
| **Hinglish (hi-en)** | `hi-en` target in config, L3Cube adapter labels as `hi-en`, offline provider has `hi-en` templates | 37,725 rows from L3Cube adapter labeled `hi-en` (0.37%). Latin script only. | **YELLOW** | L3Cube provides raw Hinglish. But no augmentation expanded it. 0.37% is incidental, not a designed multilingual strategy. |
| **Code-switching (en-hi)** | `en-hi` target in config, offline provider has `en-hi` templates | **ZERO** rows labeled `en-hi`. | **RED** | No code-switched data generated. Stage 5 no-op. |
| **Language labels** | 5 distinct labels designed: `en`, `hi`, `hi-Latn`, `hi-en`, `en-hi` | Only 2 labels exist: `en` (99.63%), `hi-en` (0.37%) | **YELLOW** | Dataset analysis. Labels exist but only 2 of 5 are populated. |
| **Script labels** | Not explicitly designed as a separate field | No script label field exists | N/A | Schema has `language` but not `script` |
| **Translation (provider-based)** | `OfflineMultilingualProvider` with deterministic template-based translation. `GeminiMultilingualProvider` and `OpenAIMultilingualProvider` as alternatives. | **NEVER EXECUTED** in production. Provider is instantiated only inside `apply_augmentation()`, which is never called. | **RED** | `orchestrator.py:171-174` copies files without calling `apply_augmentation()`. |
| **Linguistic variation** | `ClinicalLinguisticVariationEngine` with 9 styles (lexical, syntactic, conversational, ed_triage, physician_note, nurse_intake, abbreviated, formal, colloquial_indian) | **NEVER EXECUTED**. `enable_variations` defaults to `False`. Even if enabled, Stage 5 no-op prevents invocation. | **RED** | `MultilingualConfig.enable_variations = False`. Stage 5 no-op. |
| **Phenotype augmentation** | `ClinicalPhenotypeAugmentationEngine` with 8 specialties, phenotype library, quality validation | **NEVER EXECUTED**. `enable_phenotype_augmentation` defaults to `False`. Stage 5 no-op. | **RED** | `MultilingualConfig.enable_phenotype_augmentation = False`. Stage 5 no-op. |
| **Hard negatives** | `ClinicalHardNegativeEngine` with differential diagnosis library, validation | **NEVER EXECUTED**. `enable_hard_negatives` defaults to `False`. Stage 5 no-op. | **RED** | `MultilingualConfig.enable_hard_negatives = False`. Stage 5 no-op. |
| **Regex normalization** | `severity_heuristic.py` patterns for S1-S5, `normalize.py` for triage assignment, `clinical_safety_validator.py` for safety checks | Severity regex IS used in dataset enrichment. Multilingual regex (Devanagari detection, Hinglish boundaries) is NOT used. | **YELLOW** | English medical regex: production. Multilingual regex: unreachable code. |
| **Multilingual augmentation (overall)** | Complete pipeline: `augment.py` → `MultilingualTranslator` → provider → validator → cache → variation → phenotype → hard-negatives | **ENTIRE PIPELINE IS DISCONNECTED**. Stage 5 in orchestrator is a file-copy no-op. | **RED** | `orchestrator.py:171-174` |
| **Balanced multilingual sampling** | Not explicitly designed at the split level | Not implemented. L3Cube 0.37% is heavily imbalanced. | **RED** | 99.63% English vs 0.37% Hinglish |
| **XLM-R multilingual backbone** | `xlm-roberta-base` with 250K multilingual vocab supporting 100 languages | Backbone IS multilingual-capable. But trained on 99.63% English data. | **YELLOW** | Vocab size 250,041 confirmed. Backbone can handle multilingual input but was not trained on multilingual data. |
| **E-PATH-CO-REASON** | Novel architecture with DCES, DCRR, CTB, DCP, AMCO, DCCF modules | Fully implemented in source code. **ZERO** E-PATH components in checkpoint state_dict. | **YELLOW** | checkpoint.pt contains only `encoder + classifier_specialist + classifier_severity`. No routing/reasoning modules. |

## Summary

- **Designed languages**: 5 (en, hi, hi-Latn, hi-en, en-hi)
- **Actual languages**: 2 (en at 99.63%, hi-en at 0.37%)
- **Designed augmentation engines**: 4 (translation, variation, phenotype, hard-negative)
- **Actually executed engines**: 0
- **Root cause**: Stage 5 orchestrator no-op disconnects the entire multilingual subsystem
