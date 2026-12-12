# Dataset Language Forensics

## Overview

This report presents the forensic language analysis of the production dataset at `meditriage/data/processed/dataset.parquet`. The dataset was NOT modified. All analysis is read-only.

## Key Facts

| Metric | Value |
|---|---|
| Total rows | 10,230,264 |
| Unique language labels | 2 (`en`, `hi-en`) |
| English rows | 10,192,539 (99.63%) |
| Hinglish rows | 37,725 (0.37%) |
| Hindi Devanagari rows | 0 (0.00%) |
| Roman Hindi rows | 0 (0.00%) |
| Code-switched rows | 0 (0.00%) |

## Independent Script Detection (100K sample)

The `language` column was cross-checked by scanning actual `raw_text` Unicode code points.

| Detected Script | Sample Count | Sample % | Notes |
|---|---|---|---|
| Latin only | 74,300 | 74.30% | English + Hinglish (Latin) |
| CJK only | 20,269 | 20.27% | meddialog_en contamination |
| Latin + CJK | 5,320 | 5.32% | Mixed rows from meddialog_en |
| Empty | 111 | 0.11% | No text content |
| **Devanagari** | **0** | **0.00%** | **Completely absent** |

## Source × Language

All 37,725 Hinglish rows come exclusively from `l3cube_code_mixed`. All other sources produce only English.

## CJK Contamination

The `meddialog_en` source contributes approximately 2,616,894 rows. Script detection reveals ~25% of sampled rows from this source contain CJK (Chinese) characters, yet all are labeled `en`. Estimated CJK contamination: ~650,000+ rows mislabeled as English.

## Methodology

1. Loaded full parquet dataset (read-only).
2. Enumerated `language` column values.
3. Randomly sampled 100,000 rows (seed=42).
4. Applied Unicode range detection for Devanagari (`\u0900-\u097F`), Latin (`a-zA-Z`), CJK (`\u4E00-\u9FFF`), Arabic (`\u0600-\u06FF`).
5. Cross-tabulated detected script against declared language.
6. Cross-tabulated source × language, split × language, department × language.

## Conclusion

The production dataset is fundamentally English-only with incidental Hinglish (0.37%) from L3Cube raw ingestion. No multilingual augmentation, translation, variation, phenotype, or hard-negative generation occurred. The multilingual subsystem was never invoked.
