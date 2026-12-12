# 14 — CJK Contamination Forensic Report

## Executive Summary

A complete, single-pass census across all **10,230,264 rows** of `meditriage/data/processed/dataset.parquet` revealed that **2,616,897 rows (25.5800% of the entire dataset)** contain CJK (Chinese, Japanese, Korean) text.

Critically, **100.00% of the `meddialog_en` source (2,616,894 out of 2,616,894 rows)** consists of Chinese clinical dialogues, yet every single row is labeled `language: "en"`.

---

## Census Findings Across Sources

| Dataset Source | Total Rows | CJK Rows | CJK % | Nature of CJK Text |
|---|---|---|---|---|
| **`meddialog_en`** | **2,616,894** | **2,616,894** | **100.00%** | **Full Chinese patient-doctor medical dialogues** |
| `pmc_patients` | 167,034 | 3 | 0.0018% | Incidental bibliographic author citations |
| `neiss` | 7,137,339 | 0 | 0.00% | Clean English ER injury narratives |
| `chatdoctor_healthcaremagic` | 112,002 | 0 | 0.00% | Clean English consultation |
| `fedmml_ed_triage` | 84,177 | 0 | 0.00% | Clean English ED triage notes |
| `nhamcs_ed` | 41,509 | 0 | 0.00% | Clean English clinical codes |
| `l3cube_code_mixed` | 37,725 | 0 | 0.00% | Clean Latin-script Hinglish |
| `medqa_usmle` | 11,449 | 0 | 0.00% | Clean English USMLE questions |
| `medical_meadow_medqa` | 10,178 | 0 | 0.00% | Clean English medical QA |
| `chatdoctor_icliniq` | 7,321 | 0 | 0.00% | Clean English consultation |
| `mtsamples` | 2,371 | 0 | 0.00% | Clean English transcription |
| `symptom2disease` | 1,153 | 0 | 0.00% | Clean English symptom mapping |
| `kaggle_medical_triage` | 1,112 | 0 | 0.00% | Clean English clinical triage |
| **TOTAL DATASET** | **10,230,264** | **2,616,897** | **25.5800%** | **1 in every 4 rows is Chinese** |

---

## Linguistic Profile of `meddialog_en`

| Metric | Value | Percentage |
|---|---|---|
| Total `meddialog_en` Records | 2,616,894 | 100.00% |
| **Pure CJK (Zero Latin letters)** | **2,067,469** | **79.00%** |
| **Mixed CJK + Latin (Chinese with English medical terms)** | **549,428** | **21.00%** |
| Clean English Records | 0 | 0.00% |
| Records Labeled `language: "en"` | 2,616,894 | 100.00% |

### Representative Text Samples from `meddialog_en`:
1. **ID**: `meddialog_en::00484668` | **Dept**: `GEN_MED` | **Split**: `train`
   > *Text*: `神经性尿频，孩子7岁，神经性尿频已有三个月，白天尿频，最多能憋三十分钟，晚上睡觉正常。 病人：神经性尿频，孩子7岁，神经性尿频已有三个月，白天尿频，最多能憋三十分钟，晚上睡觉正常。`
2. **ID**: `meddialog_en::00720872` | **Dept**: `GEN_MED` | **Split**: `test`
   > *Text*: `宫颈管积液 盆腔积液。谢谢您！请问除了做妇科B超（彩超）外，妇科检查还包括哪些？当时大夫只让我做B超了。 病人：宫颈管积液 盆腔积液。谢谢您！请问除了做妇科B超（彩超）外，妇科检查还包括哪些？当时大夫只让我做B超了。`
3. **ID**: `meddialog_en::01949299` | **Dept**: `GEN_MED` | **Split**: `train`
   > *Text*: `甲亢。在今年5月份出现手脚发抖，心跳加速，呼吸困难，在广东省云浮市新兴县验血，报告显示肝功能受损，医生开了药...`

---

## Split Penetration Analysis

The CJK rows are uniformly distributed across all splits:
- **Train Split**: 2,093,091 rows (25.58% of the 8,183,157 training samples)
- **Validation Split**: 262,306 rows (25.61% of the 1,024,105 validation samples)
- **Test Split**: 261,500 rows (25.56% of the 1,023,002 test samples)

### Impact on Training and Evaluation:
1. **Training Phase**: More than 2.09 million Chinese samples entered the training data masked under the `en` language label. Because XLM-RoBERTa is a multilingual pre-trained model supporting Simplified and Traditional Chinese, the model silently learned Chinese representations during training.
2. **Evaluation Phase**: Over 261,500 test cases evaluated in prior benchmarks were in Chinese, distorting English evaluation metrics.

---

## Root Cause Analysis

When the raw acquisition pipeline fetched `MedDialog`, the Chinese subset was downloaded and ingested into `datasets/raw/meddialog_en/` instead of the canonical English subset (`OpenMed/MedDialog`).

Although a CJK regex filter (`len(re.findall(r"[\u4e00-\u9fff]", extracted)) > 0`) was recently added to `meddialog_en.py` (commits `8c6dbd4` and `52aa0a9`), the production parquet file on disk was built *before* those commits and retains the raw Chinese records.

---

## Core Question & Verdict

> **"Can meddialog_en currently be considered clean English?"**
>
> **AUTHORITATIVE VERDICT: NO.**
>
> `meddialog_en` in `meditriage/data/processed/dataset.parquet` is **100% Chinese clinical dialogue text**. It contains zero pure English records and constitutes a **25.58% hidden Chinese language contamination** across the entire production dataset.
