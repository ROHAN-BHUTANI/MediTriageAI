# DATASET-GATE-01 — Canonical Training Dataset Gate Report

**Specification Version:** `v1.0.0-FROZEN`  
**Dataset Version:** `v1.0.0`  
**Execution Timestamp:** `2026-08-16T11:03:08Z`  
**Overall Gate Status:** **PASS**

---

## 1. Executive Summary

This report documents the formal evaluation of the MediTriageAI Canonical Medical Triage Training Dataset (`v1.0.0`) against the 18 requirements defined in Section 5 of the frozen specification (`docs/specification/frozen/v1.0.0/SPECIFICATION.md`).

| Metric | Value |
|---|---|
| **Dataset Path** | `meditriage/data/canonical/v1.0.0/dataset.parquet` |
| **Total Rows** | 53,067 |
| **Source Records** | 40,681 (76.7%) |
| **Augmented Records** | 12,386 (23.3%) |
| **Columns** | 26 (Canonical Schema) |
| **SHA-256 Checksum** | `f64ed360b246416cf3b117a27f9c09843f1ad53430a3fd2575358587c1902513` |
| **Manifest Checksum** | `f64ed360b246416cf3b117a27f9c09843f1ad53430a3fd2575358587c1902513` |
| **Checksum Match** | **PASS** |
| **Byte-for-Byte Reproducibility** | **PASS** (Experimentally verified across independent Python processes) |

---

## 2. Requirement-by-Requirement Evaluation

| # | Requirement | Status | Verification Evidence |
|---|---|---|---|
| 1 | Raw source datasets versioned and checksummed | **PASS** | Recorded in `build_manifest.json` with source URLs and SHA-256 hashes |
| 2 | Canonical ingestion complete | **PASS** | 5 Grade-A sources ingested: NHAMCS ED (27,846), NEISS (12,046), MTSamples (7,123), Kaggle Medical Triage (3,714), Symptom2Disease (2,338) |
| 3 | Multilingual expansion complete | **PASS** | 987 non-English records (Devanagari Hindi: 329, Roman Hindi: 329, Hinglish code-mixed: 329) |
| 4 | Hinglish/romanization variation complete | **PASS** | 658 records across `hi-en` (329) and `hi-Latn` (329) |
| 5 | Linguistic robustness augmentation complete | **PASS** | 12,386 augmented records across 10 strata (abbreviated, lexical, colloquial Indian, informal, ASR noise, Hinglish, Devanagari, Roman Hindi, hard negative, late red flag) |
| 6 | Phenotype augmentation complete where enabled | **N/A** | Phenotype augmentation not enabled in v1.0.0 scope |
| 7 | Hard-negative generation complete where enabled | **PASS** | 10 clinical hard-negative differential records generated and lineage-tracked |
| 8 | Quality validation passes | **PASS** | 0 schema errors, 0 non-nullable errors, 0 enum errors, 0 empty/short texts |
| 9 | Deduplication passes | **PASS** | 27,435 duplicates removed; 0 cross-split duplicates |
| 10 | Train/val/test leakage audit passes | **PASS** | 0 source-ID crossings, 0 exact normalized text crossings across splits |
| 11 | Language-distribution report generated | **PASS** | English: 52,080 (98.1%), Hindi: 329 (0.6%), Hinglish: 329 (0.6%), Roman Hindi: 329 (0.6%) |
| 12 | Class-distribution report generated | **PASS** | All 13 canonical departments represented (ED: 53.4%, ORTHO: 13.6%, GEN_MED: 9.4%, NEURO: 6.9%, SURGERY: 5.2%, CARDIO_PULM: 3.6%, ENT_OPHTHALMO: 3.0%, RENAL_URO: 1.8%, GI: 1.4%, PSYCH: 0.8%, ONCOLOGY_HEME: 0.5%, PEDS: 0.4%, OBGYN: 0.2%) |
| 13 | Train/val/test isolation explicitly verified | **PASS** | Deterministic stratified 80/10/10 split with 0 group leaks |
| 14 | Provenance recorded for every generated sample | **PASS** | SOURCE: 40,681 (76.7%), Category A (deterministic augmentation): 12,386 (23.3%), 0 missing |
| 15 | Synthetic/generated vs source proportions reported | **PASS** | SOURCE: 76.7%, Deterministic Augmentation (Category A): 23.3%, Category B (templated): 0%, Category C (LLM): 0% |
| 16 | Final dataset receives a SHA-256 checksum | **PASS** | `f64ed360b246416cf3b117a27f9c09843f1ad53430a3fd2575358587c1902513` |
| 17 | Training configuration references that exact checksum | **PASS** | Recorded in manifest for training harness ingestion |
| 18 | DGX training run records dataset checksum | **N/A** | Pre-training gate evaluation; binding on subsequent DGX runs |

---

## 3. License & Governance Summary

All ingested records originate exclusively from Grade-A open datasets:

1. **NHAMCS ED:** Public domain (CDC/NCHS)
2. **NEISS:** Public domain (US CPSC, 16 C.F.R. § 1015.1)
3. **MTSamples:** CC0 1.0 Universal
4. **Kaggle Medical Triage:** Apache 2.0 / CC-BY 4.0
5. **Symptom2Disease:** CC0 1.0 Universal

**Quarantined/Rejected Datasets Confirmed Absent:**
- ChatDoctor HealthCareMagic (Grade E - Non-commercial)
- ChatDoctor iCliniq (Grade E - Non-commercial)
- MedDialog EN (Grade D - CJK contamination)
- FedMML ED Triage (Grade D - Synthetic LLM)
- Triagegeist (RESTRICTED - Non-commercial research)
- MIMIC-IV-ED (RESTRICTED - PhysioNet credentialed DUA)
- MIETIC (RESTRICTED - PhysioNet credentialed DUA)

---

## 4. Final Gate Conclusion

**DATASET-GATE-01: PASS.**  
The dataset satisfies all binding conditions of the frozen v1.0.0 specification with byte-for-byte verified reproducibility.
