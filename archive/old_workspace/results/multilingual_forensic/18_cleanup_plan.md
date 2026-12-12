# 18. Repository Cleanup Plan & Safety Policy

> **Phase 3A.10 Repository Hygiene Action Plan**
> **Status:** AWAITING USER APPROVAL | TWO-PHASE SAFETY MODEL ENFORCED

---

## Executive Safety Guarantee

In accordance with Phase 3A governance rules:

- **NO** tracked production code has been modified.
- **NO** model architecture has been altered.
- **NO** production dataset has been rebuilt or modified.
- **NO** checkpoint has been deleted, renamed, or modified.
- **NO** git commit or push has been performed.
- **NO** deletion has been executed.

This cleanup plan defines the strict classification boundaries for review and approval prior to any Phase 3B deletion execution.

---

## Category 1: SAFE TO DELETE (382 Files)

These files are strictly ephemeral compiler caches, test session artifacts, linter caches, and 0-byte placeholder logs. Deleting these files has **ZERO** impact on code execution, research reproducibility, or git history.

| Subdirectory / Pattern | File Count | Description | Impact of Deletion |
|---|---|---|---|
| `**/__pycache__/*.pyc` | 354 | Python bytecode compiler caches | None (Automatically regenerated on run) |
| `.pytest_cache/` | 5 | Pytest test execution cache | None (Automatically regenerated on test run) |
| `.ruff_cache/` | 21 | Ruff linter indexing cache | None (Automatically regenerated on lint) |
| `analysis/cache/` | 5 | Empty intermediate analysis caches | None (Temporary directory) |
| `analysis.log` | 1 | 0-byte empty log file at root | None (0-byte file) |
| `tmp_preflight/training.log` | 1 | 0-byte empty log file in temp folder | None (0-byte file) |

---

## Category 2: SAFE TO KEEP (196 Files)

Active core code, supporting analysis engines, documentation, paper publication artifacts, and reusable caches.

| Component / Scope | File Count | Role | Reason to Keep |
|---|---|---|---|
| `src/` (Core & Transforms) | 69 | Pipeline orchestration & transforms | Supporting production infrastructure |
| `reconstruction/` (Stages 1–10 & LLM) | 37 | Dataset reconstruction modules | Research lineage & comparison |
| `ref/` (Benchmarking & Metrics) | 35 | Reference benchmarking framework | Evaluation comparison framework |
| `analysis/` (Statistical & Calibration) | 13 | Calibration & agreement analysis | Offline analysis tools |
| `paper_artifacts/` (Figures, Tables, SVGs) | 26 | Publication figures & LaTeX tables | Scientific paper artifacts |
| `docs/` & Root `*.md` | 32 | Architecture, lineage, governance docs | Core project documentation |
| `dashboard_web/` | 4 | HTML/JS/CSS interactive dashboard | Interactive evaluation visualization |
| `results/multilingual_cache/` | 1 | Translation cache (`translation_cache.json`) | Reusable API translation cache |
| `scripts/paper/` & `scripts/` | 26 | CLI utilities & paper generators | Reproducible script tooling |

---

## Category 3: KEEP BUT REVIEW LATER (946 Files)

These files are untracked build artifacts, raw archives, or scratch scripts that are **NOT** eligible for automatic deletion. They are preserved for manual inspection or future archive decisions.

| Component / Scope | File Count | Total Size | Description & Review Recommendation |
|---|---|---|---|
| `meditriage/data/build_temp/` | 912 | 7.61 GB | Intermediate chunk parquet files across stages 01–06. Preserved until full pipeline re-run is verified. |
| `datasets_bundle.tar.gz` | 1 | 993.9 MB | 1GB archive bundle of raw datasets. Untracked. Preserved for offline raw data backup. |
| `scratch/` (Root Scratch) | 24 | ~140 KB | Ad-hoc forensic and verification scripts. Outputs are preserved in markdown reports; keep scripts for audit reproducibility. |
| `results/multilingual_forensic/scratch/` | 8 | ~50 KB | Forensic audit scripts and tools. Kept as audit lineage evidence. |
| `data/processed/improved/` duplicates | 2 | ~22.3 MB | Duplicate logs (`dry_run_change_log.csv`, `dry_run_label_review_candidates.csv`). Preserved for lineage. |
| `datasets/raw/mtsamples/mtsamples (1).csv` | 1 | 17.0 MB | Duplicate raw MTSamples file. Preserved until raw dataset directory deduplication review. |

---

## Category 4: UNKNOWN (0 Files)

There are **0** unknown or unclassified files in the repository. Every file has been indexed, hashed, cross-referenced, and assigned a definite role.

---

## Category 5: PROTECTED (427 Files)

Strictly non-deletable, non-modifiable authoritative research assets.

| Asset Type | File Count | Scope / Files | Protection Rationale |
|---|---|---|---|
| **Authoritative Dataset** | 1 | `meditriage/data/processed/dataset.parquet` (1.31 GB) | Frozen production dataset |
| **Authoritative Checkpoints** | 2 | `results/xlm_roberta_large/checkpoint.pt` & `results/emergent_path_triage/checkpoint.pt` (2.23 GB) | Frozen research checkpoints |
| **Checkpoint Hashes** | 2 | `checkpoint.pt.sha256` files | Lineage verification hashes |
| **Multilingual Modules** | 31 | `meditriage/multilingual/` (all submodules) | Required for Phase 4 Multilingual Rescue |
| **Model Architectures** | 28 | `models/emergent_path_triage/` & `meditriage/models/` | E-PATH and transformer definitions |
| **Data Builder Pipeline** | 26 | `meditriage/builder/` (adapters, stages, utils) | Authoritative dataset construction code |
| **Training Pipeline** | 15 | `meditriage/training/` (engine, losses, optimizers) | Authoritative training code |
| **Evaluation Pipeline** | 8 | `meditriage/evaluation/` (evaluator, safety, OOD) | Authoritative evaluation framework |
| **Automated Test Suite** | 49 | `tests/` & `meditriage/tests/` | Automated test validation suite |
| **Configurations** | 11 | `config/`, `configs/`, env, reqs, pytest.ini | Environment and pipeline configurations |
| **Forensic Reports** | 25 | `results/multilingual_forensic/` (Reports 00–16, CSV/JSON) | Authoritative forensic audit record |
| **Raw / Processed Datasets** | 100 | `datasets/raw/`, `meditriage/data/raw/`, `test.parquet` | Raw input data & test fixtures |
| **Dataset Licenses / Metadata** | 28 | `datasets/licenses/`, `datasets/metadata/` | Provenance and licensing records |
| **Experiment Results** | 101 | `results/xlm_roberta_large/`, `results/emergent_path_triage/`, `results/dry_run/` | Immutable experiment metrics & logs |

---

## Approval Gate & Deletion Policy (Two-Phase Model)

1. **Phase A (Current):** Inventory, classification, dependency mapping, and cleanup plan generation completed.
2. **Phase B (Pending Approval):** Only after explicit review and approval by the user, the 382 safe-to-delete files (Python caches, `.pytest_cache`, `.ruff_cache`, empty logs) will be removed.
3. **Execution Prohibition:** No production code, datasets, checkpoints, or research artifacts will be deleted or moved during cleanup.
