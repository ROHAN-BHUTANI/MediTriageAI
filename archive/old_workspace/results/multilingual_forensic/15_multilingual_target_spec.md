# 15 — Multilingual Target Specification

## Executive Overview

This document defines the formal, scientifically rigorous target specification for the MediTriageAI multilingual dataset. It specifies data proportions, generation/transformation methods, validation protocols, provenance schemas, and the exact architectural boundaries of regular expressions.

---

## 1. Target Language & Script Matrix

| Language / Script Variant | Code | Target Proportion | Source Strategy | Primary Engine / Provider | Script Validation Regex |
|---|---|---|---|---|---|
| **English** | `en` | 60.0% | Clean English adapters (NEISS, PMC, ChatDoctor, MTSamples, MedQA, etc.) + Corrected MedDialog-EN | Native Ingestion | `^[a-zA-Z0-9\s\.,!\?\(\)\'\":;\-\/\%]+$` |
| **Hindi (Devanagari)** | `hi` | 15.0% | Translated from curated clinical English anchors | `MultilingualTranslator` (Offline Template + Gemini 2.0 Flash fallback) | `[\u0900-\u097F]` (Devanagari Unicode block required; CJK/Arabic forbidden) |
| **Romanized Hindi** | `hi-Latn` | 10.0% | Transliterated Hindi clinical phrasing in Latin script | `OfflineMultilingualProvider` (`hi-Latn` dictionary) + Transliteration engine | `^[a-zA-Z0-9\s\.,!\?\(\)\'\":;\-]+$` + Hindi clinical token density $\ge 15\%$ |
| **Hinglish & Code-Switched** | `hi-en` / `en-hi` | 15.0% | Native L3Cube dataset (37.7K) + Clinical Linguistic Variation Engine (`colloquial_indian`, `conversational`) + Phonetic Perturbation | `L3CubeAdapter` + `ClinicalLinguisticVariationEngine` + `HinglishPerturbation` | Latin script with mixed English-Hindi clinical tokens |

---

## 2. Specification Per Language / Script

### A. English (`en`)
- **Proportion**: ~60% of total training corpus.
- **Generation Source**: Native ingestion from 12 medical adapters.
- **Sanitization**:
  - Remove CJK contamination by applying strict CJK rejection (`[\u4e00-\u9fff]`).
  - Drop empty or uninformative snippets (`len(text) < 15` characters).
- **Label Policy**: Ground truth department and severity preserved from source adapter.

### B. Hindi — Devanagari (`hi`)
- **Proportion**: ~15% of total corpus (~1.5M - 2.0M records).
- **Generation Source**: Translation of high-confidence English clinical anchors from ED triage notes, PMC Patients, and ChatDoctor.
- **Transformation Method**:
  1. `OfflineMultilingualProvider`: Deterministic clinical symptom and department templates.
  2. `GeminiMultilingualProvider` / API: Contextual clinical translation for complex narratives with temperature 0.0.
- **Validation Criteria**:
  - Script check: $\ge 60\%$ Devanagari characters.
  - Number preservation: All vital signs, temperatures, durations, and numerals must be preserved exactly.
  - Clinical term alignment: Critical anatomical and symptom anchors must map to valid Hindi medical ontology.
- **Label Policy**: Exact label inheritance from English source.

### C. Hindi — Romanized (`hi-Latn`)
- **Proportion**: ~10% of total corpus (~1.0M records).
- **Generation Source**: Rule-based transliteration of Devanagari Hindi and clinical phonetic dictionaries.
- **Transformation Method**:
  - Phonetic dictionary mapping (e.g., "chhati mein dard", "sans lene mein dikkat", "tez bukhar").
  - Deterministic clinical syntax templates in Latin script.
- **Validation Criteria**:
  - Latin script purity (no Devanagari, no CJK).
  - Minimum Hinglish/Hindi lexical density score $\ge 0.15$.
  - Medical term preservation.

### D. Hinglish & Code-Switched (`hi-en` / `en-hi`)
- **Proportion**: ~15% of total corpus (~1.5M records).
- **Generation Source**:
  1. Native L3Cube Code-Mixed corpus (37,725 base rows).
  2. Syntactic code-switching: English clinical matrix with Hindi embedded phrases (and vice-versa).
  3. Phonetic spelling variation: Injection of common SMS/colloquial phonetic variants (e.g., `bukhar` $\leftrightarrow$ `bukhaar` $\leftrightarrow$ `bukhar hai`).
- **Validation Criteria**:
  - Bilingual token verification (both English and Roman Hindi tokens present).
  - Semantic consistency: Embedding similarity $\ge 0.75$ relative to source anchor.

---

## 3. Data Governance & Provenance Specification

Every generated row in the target dataset must strictly conform to the **7 Canonical Columns** plus embedded provenance in the `id` field:

```
Schema:
├── id              (string, unique, format: "{source_id}::{variant_type}_{index}")
├── split           (string, "train" | "val" | "test")
├── dataset_source  (string, e.g., "pmc_patients_hi", "l3cube_code_mixed", "neiss_var_lexical")
├── language        (string, "en" | "hi" | "hi-Latn" | "hi-en" | "en-hi")
├── raw_text        (string, sanitized clinical narrative)
├── department      (string, 13 canonical specialist classes or null)
└── triage_level    (string, "S1"|"S2"|"S3"|"S4"|"S5" or null)
```

### Leakage Prevention & Split Policy
- **Case-Level Isolation**: All variations, translations, and perturbations of an anchor case MUST reside in the **same split** as the original source record.
- **Hash Partitioning**: Hash the *root source ID* (before `::`) using MD5 to assign `train` (80%), `val` (10%), or `test` (10%).

---

## 4. Formal Regex Architecture & Boundary Specification

Regular expressions in MediTriageAI must operate under strict functional separation:

```
                       ┌─────────────────────────┐
                       │  INPUT RAW TEXT STREAM  │
                       └────────────┬────────────┘
                                    │
                                    ▼
       [1. NORMALIZATION REGEX] (Text Cleaning & Standardization)
       - Whitespace collapse: \s+ -> " "
       - Punctuation cleanup
       - Numeric format unification
                                    │
                                    ▼
       [2. VALIDATION REGEX] (Safety, Script & Quality Gating)
       - Script confirmation (Devanagari vs Latin)
       - Contamination rejection (CJK [\u4e00-\u9fff], Arabic [\u0600-\u06ff])
       - Clinical safety check (Negation \b(no|denies|absent)\b)
       - Vital sign & numeral preservation (\b\d+(\.\d+)?\b)
                                    │
                                    ▼
       [3. GENERATION REGEX] (Constrained Phonetic Perturbation ONLY)
       - Word-boundary token replacement: \b(sir|sar)\s+(dard|pain)\b
       - STRICT RULE: Regex NEVER invents synthetic clinical diagnosis
```

### Explicit Regex Rules:
1. **NORMALIZATION REGEX**: Formats text, strips control characters, normalizes Unicode.
2. **VALIDATION REGEX**: Acts as a hard pass/fail safety filter.
3. **GENERATION REGEX**: Constrained strictly to phonetic variant replacement via pre-approved lookup tables (`_VARIANT_TABLE`). Regex must **NEVER** be used to hallucinate medical facts or alter severity levels.
