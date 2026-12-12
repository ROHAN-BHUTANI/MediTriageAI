# 03 — Regex Forensic Report

## Methodology

Searched all `.py` files across `meditriage/`, `src/`, `scripts/`, `models/`, `tests/` for `re.compile`, `re.search`, `re.match`, `re.findall`, `re.sub`, `re.split`, and regex literal patterns.

## Complete Regex Inventory

### A. Language/Script Detection

| # | File | Function/Context | Pattern | Classification | Production Usage |
|---|---|---|---|---|---|
| 1 | `src/data_pipeline.py:25` | Module-level | `^[a-zA-Z0-9\s\.,!\?\(\)\'\":;-]+$` | A: English-only detection | YES — used in legacy data pipeline but NOT in current builder |
| 2 | `meditriage/multilingual/validator.py:106` | `validate()` | `[\u0900-\u097F]` | C: Devanagari detection | NO — validator never called (augmentation is no-op) |
| 3 | `meditriage/multilingual/validator.py:114` | `validate()` | `[a-zA-Z]` | B: Latin script detection | NO — same reason |
| 4 | `meditriage/builder/adapters/meddialog_en.py:85` | `ingest()` | `[\u4e00-\u9fff]` | B: CJK detection | YES — filters CJK during ingestion |

### B. Translation Validation (UNUSED — augmentation no-op)

| # | File | Function/Context | Pattern | Classification | Production Usage |
|---|---|---|---|---|---|
| 5 | `meditriage/multilingual/validator.py:139` | `validate()` | `\d+` | K: Number preservation check | NO |
| 6 | `meditriage/multilingual/validator.py:141` | `validate()` | `\d+` | K: Number preservation check | NO |
| 7 | `meditriage/multilingual/validator.py:163` | `validate()` | `\b\d+\b` | K: Devanagari number check | NO |

### C. Variation/Perturbation (UNUSED — engines never called)

| # | File | Function/Context | Pattern | Classification | Production Usage |
|---|---|---|---|---|---|
| 8 | `meditriage/multilingual/variation/generators.py:113` | Generator | `re.escape(key)` | D: Hinglish word boundary | NO |
| 9 | `meditriage/multilingual/variation/generators.py:340` | Generator | abbreviation patterns | G: Medical abbreviation | NO |
| 10 | `meditriage/multilingual/variation/validator.py:47-48` | Validator | `\w+` | M: Word tokenization | NO |
| 11 | `meditriage/multilingual/variation/validator.py:95` | Validator | safety patterns | K: Safety validation | NO |
| 12 | `meditriage/multilingual/variation/validator.py:116-118` | Validator | `\d+` | K: Number check | NO |
| 13 | `src/hinglish_perturbation.py:19` | `_compile_word()` | `\b{word}\b` | D: Hinglish phonetic | NO — never called by production pipeline |

### D. Medical/Severity/Normalization (USED)

| # | File | Function/Context | Pattern | Classification | Production Usage |
|---|---|---|---|---|---|
| 14 | `src/severity_heuristic.py:22-89` | `score_severity()` | 40+ clinical patterns | J: Severity classification | YES — used during dataset enrichment |
| 15 | `meditriage/builder/stages/normalize.py:31` | `assign_triage()` | `cardiac arrest\|unresponsive\|no pulse` | J: Severity S1 | YES |
| 16 | `meditriage/builder/stages/normalize.py:33` | `assign_triage()` | `chest pain\|shortness of breath\|severe bleeding` | J: Severity S2 | YES |
| 17 | `meditriage/builder/stages/normalize.py:35` | `assign_triage()` | `fracture\|laceration\|fever` | J: Severity S3 | YES |
| 18 | `src/clinical_safety_validator.py:79` | Safety check | clinical term patterns | K: Safety validation | YES |
| 19 | `src/clinical_safety_validator.py:86` | Safety check | `\b(no\|denies\|without\|absent)\b` | K: Negation detection | YES |

### E. Utility/Infrastructure

| # | File | Function/Context | Pattern | Classification | Production Usage |
|---|---|---|---|---|---|
| 20 | `src/registry.py:28-29` | `_camel_to_snake()` | CamelCase conversion | N: Utility | YES |
| 21 | `src/diversity_scorer.py:8` | Module-level | `\w+` | N: Token counting | YES |
| 22 | `src/transforms/number_formatting.py:11` | Module-level | `\b\d+\b` | H: Number normalization | Unused augmentation |
| 23 | `src/transforms/duration_variation.py:12` | Module-level | Duration pattern | H: Duration normalization | Unused augmentation |

### F. Offline Provider (UNUSED — augmentation no-op)

| # | File | Function/Context | Pattern | Classification | Production Usage |
|---|---|---|---|---|---|
| 24 | `meditriage/multilingual/providers/offline.py:199` | `translate_text()` | `\d+` | F: Number transliteration | NO |

### G. Phenotype/Hard-Negative (UNUSED)

| # | File | Function/Context | Pattern | Classification | Production Usage |
|---|---|---|---|---|---|
| 25 | `meditriage/multilingual/phenotype/clinical_rules.py:136` | Rule matching | clinical co-occurrence patterns | G: Clinical rules | NO |

## Critical Conclusion

> **Is there a genuine regex-based multilingual generation/normalization pipeline feeding the training dataset?**
>
> **ANSWER: NO**
>
> All multilingual regex (Devanagari detection, Hinglish word boundaries, translation validation, phonetic perturbation) exist in modules that are **never invoked** by the production orchestrator because Stage 5 is a no-op. The only multilingual data in the production dataset comes from the L3Cube adapter's raw ingestion, which uses no regex for generation — only keyword matching for department assignment.
>
> The regex patterns that DO reach production are exclusively English-language medical severity heuristics, safety validation, and general utilities.
