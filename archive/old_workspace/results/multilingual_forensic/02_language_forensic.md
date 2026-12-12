# 02 — Dataset Language Forensic Report

## Methodology

1. Loaded `meditriage/data/processed/dataset.parquet` (READ ONLY).
2. Inspected the `language` column labels.
3. Performed independent Unicode script detection on 100,000 randomly sampled rows.
4. Cross-tabulated language × source, language × split, language × department, language × severity.

## Summary Statistics

| Metric | Value |
|---|---|
| Total rows | 10,230,264 |
| Columns | id, split, dataset_source, language, raw_text, department, triage_level |
| Unique language labels | 2 (`en`, `hi-en`) |

## Language Distribution

| Language | Count | Percentage |
|---|---|---|
| `en` | 10,192,539 | 99.63% |
| `hi-en` | 37,725 | 0.37% |

## Independent Script Detection (100K sample)

| Script | Count | Percentage |
|---|---|---|
| latin | 74,300 | 74.30% |
| cjk | 20,269 | 20.27% |
| latin+cjk | 5,320 | 5.32% |
| empty | 111 | 0.11% |
| **devanagari** | **0** | **0.00%** |

> [!CAUTION]
> **ZERO Devanagari characters detected** in 100,000 sampled rows. Hindi script (`hi`) is completely absent from the production dataset.

> [!WARNING]
> **25,589 rows (~25.6% of sample) contain CJK characters.** These are from `meddialog_en` (2.6M rows), likely Chinese text that was not filtered during ingestion despite the adapter claiming to filter CJK. The `language` column labels these as `en`.

## Source × Language Cross-Tab

| Source | en | hi-en |
|---|---|---|
| chatdoctor_healthcaremagic | 112,002 | 0 |
| chatdoctor_icliniq | 7,321 | 0 |
| fedmml_ed_triage | 84,177 | 0 |
| kaggle_medical_triage | 1,112 | 0 |
| **l3cube_code_mixed** | **0** | **37,725** |
| meddialog_en | 2,616,894 | 0 |
| medical_meadow_medqa | 10,178 | 0 |
| medqa_usmle | 11,449 | 0 |
| mtsamples | 2,371 | 0 |
| neiss | 7,137,339 | 0 |
| nhamcs_ed | 41,509 | 0 |
| pmc_patients | 167,034 | 0 |
| symptom2disease | 1,153 | 0 |

**All hi-en rows come exclusively from l3cube_code_mixed.** No translation engine produced any additional multilingual data.

## Split × Language

| Split | en | hi-en |
|---|---|---|
| train | 8,152,870 | 30,287 |
| val | 1,020,367 | 3,738 |
| test | 1,019,302 | 3,700 |

## Language Classification Summary

| Category | Count | Evidence |
|---|---|---|
| English (labeled + verified) | ~10,192,539 | `language=en`, Latin script |
| Hindi Devanagari | **0** | Zero Devanagari characters detected |
| Roman Hindi (hi-Latn) | **0** | No rows labeled hi-Latn |
| Hinglish (hi-en) | 37,725 | L3Cube adapter, Latin script, code-mixed tokens |
| Code-switched (en-hi) | **0** | No rows labeled en-hi |
| CJK contamination | ~2,600,000 est. | meddialog_en, labeled as `en` |
| Other/unknown | 0 | No other language labels |

## Critical Findings

1. **The dataset is 99.63% English** with 0.37% Hinglish (Latin script).
2. **Zero Hindi Devanagari** text exists in the production dataset.
3. **Zero Roman Hindi** (hi-Latn) exists — no translation was performed.
4. **Zero code-switched** (en-hi) exists — no augmentation was performed.
5. The only non-English content is **raw L3Cube Hinglish** (37,725 rows), ingested by the adapter.
6. Significant **CJK contamination** exists in the meddialog_en source, mislabeled as English.
