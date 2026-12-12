# 17. Complete Repository Inventory & Baseline Classification

> **Phase 3A.1 – Phase 3A.9 Repository Hygiene & Structural Baseline**
> **Status:** INVENTORY COMPLETE | DELETION NOT EXECUTED | AWAITING CLEANUP APPROVAL

---

## 1. Authoritative Forensic Baseline (Frozen)

| Parameter | Authoritative Value / Hash | State |
|---|---|---|
| **Production Dataset** | `meditriage/data/processed/dataset.parquet` | Frozen (1.30 GB) |
| **Current Windows Dataset SHA256** | `f36c2ae25315c43036dd80e24557dc4852d024bddaaca82bcd4bd9bcfbc149c8` | Verified |
| **Historical DGX Dataset SHA256** | `bc9160fcb8e6e4413e7a4e06d2dcab5e0e1c84b17f801f9eb364acb82192f9fb` | Verified Historical Lineage |
| **Dual-Head Smoke Checkpoint** | `results/xlm_roberta_large/checkpoint.pt` | Verified (1.11 GB) |
| **Smoke Checkpoint SHA256** | `4479b86db7eb946209e19a5cedb30adeb3863f694dc5b19a51840479d0ddf7fc` | Verified |
| **E-PATH Checkpoint** | `results/emergent_path_triage/checkpoint.pt` | Verified (1.11 GB) |
| **E-PATH Checkpoint SHA256** | `b9cb29469b606c4c9a2a092042ff1004bbe8498cc33e282cfbff02277a6890ae` | Verified |
| **Historical DGX Production Checkpoint** | `results/xlm_roberta_large/best_model.pt` (`9b4a15e1...`) | Not in Windows clone |
| **Proven Backbone Architecture** | `xlm-roberta-base` (768 hidden, 12 layers, 12 heads) | Verified |
| **CJK Text Contamination** | 2,616,897 rows (25.58%) contaminated in `dataset.parquet` | Verified Frozen Fact |
| **meddialog_en Contamination** | 100.0% Chinese text (0% clean English) | Verified Frozen Fact |
| **Stage 5 Augmentation** | NO-OP in current builder | Verified Frozen Fact |
| **Multilingual Rescue Status** | Source preserved; rescue generation pending Phase 4 | Protected |

---

## 2. Repository Inventory Metrics Summary

- **Total Non-Venv Files Discovered:** `1951`
- **Tracked Git Files:** `378`
- **Untracked / Ignored Files:** `1573`
- **Exact Duplicate Content Groups:** `277` (across `703` duplicate file instances)

### Classification Distribution (Categories A – R)

| Category ID | Category Name | File Count | Primary Locations / Scope | Proposed Action |
|---|---|---|---|---|
| **A** | `CORE_SOURCE` | 114 | `src/`, `reconstruction/`, `ref/`, `analysis/`, `scripts/` | SAFE TO KEEP |
| **B** | `CONFIGURATION` | 11 | `config/`, `configs/`, root env/reqs/pytest | PROTECTED |
| **C** | `TEST` | 49 | `tests/`, `tests/builder/`, `meditriage/tests/` | PROTECTED |
| **D** | `DATA_PIPELINE` | 49 | `meditriage/builder/`, `src/transforms/`, `datasets/*.py` | PROTECTED / SAFE TO KEEP |
| **E** | `MULTILINGUAL_PIPELINE` | 31 | `meditriage/multilingual/` (hard_neg, pheno, providers, var) | PROTECTED |
| **F** | `MODEL_ARCHITECTURE` | 28 | `models/`, `models/emergent_path_triage/`, `meditriage/models/` | PROTECTED |
| **G** | `TRAINING` | 15 | `meditriage/training/` (engine, loss, optimizers, schedulers) | PROTECTED |
| **H** | `EVALUATION` | 8 | `meditriage/evaluation/` (evaluator, metrics, ood, safety) | PROTECTED |
| **I** | `REQUIRED_RESEARCH_ARTIFACT` | 156 | `paper_artifacts/`, `results/`, `experiments/`, `dashboard_web/` | PROTECTED / SAFE TO KEEP |
| **J** | `CHECKPOINT` | 2 | `results/xlm_roberta_large/checkpoint.pt`, `results/emergent_path_triage/checkpoint.pt` | PROTECTED |
| **K** | `DATASET` | 103 | `meditriage/data/processed/`, `datasets/raw/`, `data/`, `test.parquet` | PROTECTED / REVIEW |
| **L** | `DOCUMENTATION` | 32 | `docs/`, root `*.md`, `LICENSE`, `CITATION.cff`, `VERSION` | SAFE TO KEEP |
| **M** | `FORENSIC_ARTIFACT` | 33 | `results/multilingual_forensic/` (Reports 00–16, JSON/CSV summaries) | PROTECTED / REVIEW |
| **N** | `TEMPORARY` | 939 | `meditriage/data/build_temp/` (912 chunk parquets), `scratch/`, `tmp_preflight/` | REVIEW / SAFE TO DELETE |
| **O** | `CACHE` | 381 | `__pycache__`, `.pytest_cache`, `.ruff_cache`, `analysis/cache/` | SAFE TO DELETE (380) / KEEP (1) |
| **P** | `DUPLICATE` | 0 (Mapped) | Tracked in duplicate cross-reference matrix | MAPPED TO SPECIFIC ROLES |
| **Q** | `OBSOLETE` | 0 (Proven) | No unreferenced production files eligible for blind deletion | REVIEW LATER |
| **R** | `UNKNOWN` | 0 | All repository items successfully identified | N/A |

### Proposed Action Summary

| Action Category | File Count | Criteria & Safety Boundary |
|---|---|---|
| **PROTECTED** | `427` | Frozen dataset, checkpoints, model architectures, multilingual modules, builder, training, evaluation, tests, configs, forensic audit reports. STRICTLY UNTOUCHABLE. |
| **SAFE TO KEEP** | `196` | Documentation, supporting research utilities, paper artifacts, figures, tables, web dashboard, translation cache, dataset metadata/licenses. |
| **KEEP BUT REVIEW LATER** | `946` | Intermediate dataset build chunks (912 parquet files), root scratch scripts (24 files), forensic scratch helpers (8 files), 1GB datasets bundle archive (`datasets_bundle.tar.gz`), duplicated dry run change logs. |
| **SAFE TO DELETE** | `382` | Python bytecode caches (`__pycache__`, `.pyc`), `.pytest_cache`, `.ruff_cache`, `analysis/cache/`, empty 0-byte log files (`analysis.log`, `tmp_preflight/training.log`). **DELETION PENDING EXPLICIT USER APPROVAL.** |

---

## 3. Directory-by-Directory Inventory

### `root (/)` (29 files)
Root project directory containing entry points, configurations, documentation, and metadata files.

### `meditriage/` (1090 files)
Core production Python package implementing data builder, multilingual engine, training, evaluation, models, and data storage.

### `models/` (55 files)
Model architecture source code including Emergent Path Triage (E-PATH), DCES, DCRR, CTB, DCP, baseline transformers, and heads.

### `datasets/` (114 files)
Raw dataset acquisition scripts, licenses, metadata, and raw downloaded datasets.

### `data/` (25 files)
Reference and improved dataset artifacts, clinical clean/Hinglish CSVs, and OOD benchmark queries.

### `results/` (120 files)
Experiment results, evaluation outputs, model checkpoints, confusion matrices, and multilingual forensic reports.

### `tests/` (144 files)
Comprehensive automated test suite covering unit, integration, builder, multilingual, and architecture tests.

### `scripts/` (54 files)
CLI utility scripts, paper artifact generators, training runners, and audit tools.

### `paper_artifacts/` (26 files)
Publication artifacts including figures, diagrams, LaTeX tables, and manifest templates.

### `docs/` (12 files)
Architecture documentation, governance specs, data lineage reports, and research drafts.

### `config/ & configs/` (5 files)
YAML/JSON configuration files for dataset build, enrichment, training, and audits.

### `src/` (82 files)
Core legacy/reference implementation modules, safety validators, transforms, and pipeline orchestration.

### `reconstruction/` (52 files)
Dataset reconstruction pipeline stages (stages 1–10), LLM providers, augmentations, and backends.

### `ref/` (54 files)
Reference benchmarking, metrics, provenance, and visualization modules.

### `analysis/` (30 files)
Statistical analysis scripts, calibration analysis, agreement calculators, and evaluation cache.

### `scratch/` (25 files)
Root scratch scripts, investigative audit utilities, and temporary analysis helpers.

### `dashboard_web/` (4 files)
Interactive HTML/JS/CSS research dashboard for visualizing triage model results.

### `logs/ & tmp_preflight/ & experiments/` (3 files)
Execution logs and experiment tracking artifacts.

### `.pytest_cache & .ruff_cache` (26 files)
Automated tool and linter cache directories.

---

## 4. Protected Items Detailed Audit

Every protected item has been audited and verified to ensure zero risk during repository maintenance:

1. **Production Dataset (`meditriage/data/processed/dataset.parquet`):**
   - Size: 1,306,576,608 bytes (1.31 GB)
   - SHA256: `f36c2ae25315c43036dd80e24557dc4852d024bddaaca82bcd4bd9bcfbc149c8`
   - Status: **PROTECTED / FROZEN**

2. **Authoritative Dual-Head Smoke Checkpoint (`results/xlm_roberta_large/checkpoint.pt`):**
   - Size: 1,112,416,777 bytes (1.11 GB)
   - SHA256: `4479b86db7eb946209e19a5cedb30adeb3863f694dc5b19a51840479d0ddf7fc`
   - Status: **PROTECTED / FROZEN**

3. **Authoritative E-PATH Checkpoint (`results/emergent_path_triage/checkpoint.pt`):**
   - Size: 1,116,635,881 bytes (1.12 GB)
   - SHA256: `b9cb29469b606c4c9a2a092042ff1004bbe8498cc33e282cfbff02277a6890ae`
   - Status: **PROTECTED / FROZEN**

4. **Multilingual Source Implementation (`meditriage/multilingual/`):**
   - 31 source files across `hard_negative/`, `phenotype/`, `providers/`, and `variation/`.
   - Status: **PROTECTED** for future Phase 4 Multilingual Rescue.

5. **Model Architecture Implementation (`models/` & `meditriage/models/`):**
   - EmergentPathTriageTransformer, DCES, DCRR, CTB, DCP, specialist/severity heads.
   - Status: **PROTECTED** for architectural reproducibility.

6. **Forensic Audit Suite (`results/multilingual_forensic/`):**
   - Reports `00_EXECUTIVE_FORENSIC_REPORT.md` through `16_RECONCILIATION_GATE.md`, JSON/CSV summaries, manifests.
   - Status: **PROTECTED** authoritative research records.

---

## 5. Duplicate Content Cross-Reference Matrix

| File A | File B | Same SHA? | Same Content? | Role / Context | Recommendation |
|---|---|---|---|---|---|
| `datasets/raw/mtsamples/mtsamples (1).csv` | `meditriage/data/raw/mtsamples.csv` | **YES** (`a92cb785...`) | Identical (17.0 MB) | Duplicate raw MTSamples dataset download | KEEP both during Phase 3A; Review consolidation in Phase 3B |
| `data/processed/improved/change_log.csv` | `data/processed/improved/dry_run_change_log.csv` | **YES** (`6e9f7846...`) | Identical (22.1 MB) | Reconstruction improvement pipeline run vs dry-run log | KEEP both during Phase 3A; Review consolidation in Phase 3B |
| `data/processed/improved/label_review_candidates.csv` | `data/processed/improved/dry_run_label_review_candidates.csv` | **YES** (`870e9ac4...`) | Identical (193 KB) | Review candidates from improvement pipeline vs dry run | KEEP both during Phase 3A; Review consolidation in Phase 3B |
| `results/dry_run/output/stage7_synthetic.parquet` | `results/dry_run/output/stage8_merged.parquet` | **YES** (`a2c414c6...`) | Identical (39.2 KB) | Dry run intermediate stages where stage 8 added 0 rows | KEEP both (research lineage artifact) |
| `results/emergent_path_triage/correct.csv` | `results/xlm_roberta_large/correct.csv` | **YES** (`03df831c...`) | Identical (249 bytes) | Smoke evaluation test cases where both models were correct | KEEP both (per-experiment folder isolation) |
| `datasets/raw/*/.cache/huggingface/.gitignore` (11 files) | Multiple dataset cache directories | **YES** (`684888c0...`) | Identical (15 bytes) | HuggingFace dataset cache gitignore marker | KEEP (cache directory hygiene) |
| `meditriage/data/build_temp/01_ingest/*.parquet` | `meditriage/data/build_temp/02_normalize/*.parquet` | **YES** (271 chunk pairs) | Identical chunks | Chunks where stage 2 applied no row modifications | KEEP in Phase 3A; Review `build_temp` cleanup in Phase 3B |

---

## 6. Scratch Directory Forensic Evaluation

### A. Forensic Scratch (`results/multilingual_forensic/scratch/`) - 8 Files

| File | Size | Purpose | Output Preserved in Reports? | Contains Reusable Logic? | Proposed Action |
|---|---|---|---|---|---|
| `build_inventory.py` | 16.2 KB | Repository inventory & dependency analysis engine | YES (`17_repository_inventory.json/md`) | YES (Inventory scanner) | KEEP BUT REVIEW LATER |
| `complete_forensics.py` | 5.6 KB | Multilingual and tokenization forensic audit runner | YES (Reports 00–10) | YES (Tokenization forensics) | KEEP BUT REVIEW LATER |
| `gen_manifest.py` | 1.0 KB | Final manifest generation helper | YES (`FINAL_MANIFEST.txt`) | NO (One-off script) | KEEP BUT REVIEW LATER |
| `inspect_checkpoint.py` | 3.3 KB | Checkpoint weight and architecture inspector | YES (Report 04, 11) | YES (Torch weight inspector) | KEEP BUT REVIEW LATER |
| `inspect_dataset.py` | 5.3 KB | Dataset column & row language inspector | YES (Reports 02, 13, 14) | YES (Dataset analyzer) | KEEP BUT REVIEW LATER |
| `inventory_checkpoints.py` | 6.7 KB | Checkpoint tensor comparison and inventory tool | YES (Report 11) | YES (Tensor diff tool) | KEEP BUT REVIEW LATER |
| `investigate_dataset_cjk.py` | 5.1 KB | CJK character scanning & MedDialog forensic tool | YES (Report 14) | YES (Regex CJK scanner) | KEEP BUT REVIEW LATER |
| `verify_forensic.py` | 6.3 KB | Multi-report consistency and verification gate | YES (Report 09, 16) | YES (Audit verifier) | KEEP BUT REVIEW LATER |

### B. Root Scratch (`scratch/`) - 24 Files

| File | Size | Purpose | Output Preserved? | Contains Reusable Logic? | Proposed Action |
|---|---|---|---|---|---|
| `adapter_audit_results.json` | 43.5 KB | Builder adapter audit results JSON | YES (in reports) | NO (Data artifact) | KEEP BUT REVIEW LATER |
| `analyze_train_batches.py` | 1.1 KB | Batch size and gradient accumulation calculator | YES | NO | KEEP BUT REVIEW LATER |
| `audit_adapters.py` | 12.3 KB | Adapter schema and row extraction audit tool | YES | YES (Adapter validator) | KEEP BUT REVIEW LATER |
| `calc_cross_dups.py` | 2.2 KB | Cross-dataset duplicate calculation script | YES | YES | KEEP BUT REVIEW LATER |
| `compare_checkpoint_metrics.py` | 5.7 KB | Checkpoint evaluation metrics comparison | YES | YES | KEEP BUT REVIEW LATER |
| `cross_dataset_check.py` | 2.1 KB | Overlap check across raw source datasets | YES | YES | KEEP BUT REVIEW LATER |
| `cross_dataset_dups.json` | 121 B | Cross dataset duplicate counts summary | YES | NO | KEEP BUT REVIEW LATER |
| `dataset_forensics.py` | 4.5 KB | Dataset distribution analysis script | YES | YES | KEEP BUT REVIEW LATER |
| `fast_batch_calc.py` | 2.2 KB | Fast batch calculation helper | YES | NO | KEEP BUT REVIEW LATER |
| `forensic_label_audit.py` | 3.8 KB | Specialist and severity label audit script | YES | YES | KEEP BUT REVIEW LATER |
| `forensic_pipeline_trace.py` | 4.8 KB | Pipeline stage execution trace tool | YES | YES | KEEP BUT REVIEW LATER |
| `forensic_test_split_reconciliation.md` | 4.4 KB | Test split reconciliation markdown summary | YES | NO | KEEP BUT REVIEW LATER |
| `generate_manifest.py` | 6.3 KB | Forensic manifest builder script | YES | YES | KEEP BUT REVIEW LATER |
| `inspect_checkpoint.py` | 2.0 KB | Early checkpoint inspector script | YES | YES | KEEP BUT REVIEW LATER |
| `inspect_local_checkpoint.py` | 782 B | Local checkpoint quick verification tool | YES | NO | KEEP BUT REVIEW LATER |
| `investigate_ckpt.py` | 4.4 KB | Deep tensor inspection helper | YES | YES | KEEP BUT REVIEW LATER |
| `investigate_discrepancy.py` | 1.2 KB | Row discrepancy investigation tool | YES | NO | KEEP BUT REVIEW LATER |
| `reconcile_row_accounting.py` | 6.2 KB | Row count reconciliation tool | YES | YES | KEEP BUT REVIEW LATER |
| `reconciliation_results.json` | 2.1 KB | Row count reconciliation JSON data | YES | NO | KEEP BUT REVIEW LATER |
| `test_report.py` | 685 B | Pytest runner helper script | YES | NO | KEEP BUT REVIEW LATER |
| `trace_eval.py` | 1.3 KB | Evaluation pipeline tracer | YES | NO | KEEP BUT REVIEW LATER |
| `trace_fast.py` | 2.7 KB | Fast evaluation tracer | YES | NO | KEEP BUT REVIEW LATER |
| `update_forensic_docs.py` | 9.7 KB | Forensic documentation updater tool | YES | YES | KEEP BUT REVIEW LATER |
| `verify_untrained.py` | 1.9 KB | Untrained weight check script | YES | YES | KEEP BUT REVIEW LATER |

---

## 7. Results Directory Lineage Preservation Audit

| Subdirectory | Files | Artifact Types Present | Lineage Value | Proposed Action |
|---|---|---|---|---|
| `results/xlm_roberta_large/` | 13 | Checkpoint, SHA256, metrics.json, confusion_matrix, predictions, misclassified | Authoritative dual-head smoke training lineage | **PROTECTED** |
| `results/emergent_path_triage/` | 17 | Checkpoint, SHA256, metrics.json, confusion_matrix, predictions, misclassified, forensic reports | Authoritative E-PATH smoke training lineage | **PROTECTED** |
| `results/multilingual_forensic/` | 25 | Forensic audit reports (00–16), JSON/CSV summaries, final manifest | Authoritative baseline forensic audit suite | **PROTECTED** |
| `results/dry_run/` | 23 | Stage 1–10 JSON reports, intermediate dry run parquets, diversity reports | Dataset reconstruction dry run verification | **SAFE TO KEEP** |
| `results/dataset_audit/` | 2 | audit_results.json, audit_summary.md | Dataset quality audit results | **SAFE TO KEEP** |
| `results/builder_audit/` | 3 | audit_report.md, audit_results.json, builder_audit.log | Production builder validation audit | **SAFE TO KEEP** |
| `results/production_reconstruction/` | 3 | reconstruction_config.json, stage1/stage2 reports | Production reconstruction profile | **SAFE TO KEEP** |
| `results/multilingual/` | 3 | Clinical variation, semantic similarity, and statistics reports | Multilingual variation experiment results | **SAFE TO KEEP** |
| `results/multilingual_cache/` | 1 | translation_cache.json (648 KB) | Reusable translation provider cache | **SAFE TO KEEP** |

---

## 8. Safe Deletion Candidates Breakdown (382 Files)

The 382 files identified as safe to delete consist strictly of ephemeral compiler bytecode, linter caches, test session caches, and 0-byte log files:

- **Python Bytecode Caches (`__pycache__/*.pyc`):** 354 files across 34 directories
- **Pytest Cache (`.pytest_cache/`):** 5 files
- **Ruff Linter Cache (`.ruff_cache/`):** 21 files
- **Empty Analysis Cache (`analysis/cache/`):** 5 files
- **Empty / 0-byte Log Files:**
  - `analysis.log` (0 bytes, root)
  - `tmp_preflight/training.log` (0 bytes)

---

## 9. Modern Repository Target Layout

The target modern layout preserves scientific reproducibility while organizing production and research artifacts:

```text
MediTriageAI_Data_Engine/
├── config/                          # Centralized YAML/JSON configuration files
├── meditriage/                      # Production Python package
│   ├── builder/                     # Ingest adapters & builder stages (01-06)
│   ├── data/                        # Processed dataset storage (dataset.parquet)
│   ├── evaluation/                  # Evaluator, clinical safety, and OOD metrics
│   ├── models/                      # E-PATH and transformer architectures
│   ├── multilingual/                # Multilingual rescue engine (variation, phenotype, hard_negative)
│   ├── training/                    # Loss functions, optimizers, training engine
│   └── utils/                       # Core utilities
├── datasets/                        # Raw dataset download scripts, licenses, metadata
├── docs/                            # Governance, architecture, and lineage documentation
├── paper_artifacts/                 # Paper figures, tables, and publication diagrams
├── results/                         # Immutable experiment lineages & checkpoints
│   ├── xlm_roberta_large/           # Dual-head smoke checkpoint & metrics
│   ├── emergent_path_triage/        # E-PATH smoke checkpoint & metrics
│   └── multilingual_forensic/       # Authoritative forensic audit reports (00-18)
├── scripts/                         # CLI execution & utility scripts
├── tests/                           # Unit, builder, and architecture test suite
├── README.md                        # Project entry point
└── requirements.txt                 # Environment dependencies
```

> **Note:** In strict compliance with Phase 3A safety rules, no files have been moved, renamed, or deleted.
