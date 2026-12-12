# 06 — Architecture Drift Report

## Architecture Chronology

Evidence derived from git history, source code, model registry, and checkpoint artifacts.

| # | Model Class | Backbone | Purpose | Baseline/Novel | Trained? | Current? | Used by checkpoint.pt? | First Commit Evidence |
|---|---|---|---|---|---|---|---|---|
| 1 | `MediTriageTransformer` | `xlm-roberta-base` | Original dual-head classifier | Baseline | YES | YES (as wrapper) | **YES** — checkpoint state_dict matches this architecture | Early commits |
| 2 | `XLMRobertaLargeModel` | `xlm-roberta-base` (mislabeled) | Model zoo entry wrapping XLM-R | Baseline | YES | YES | YES — `config.model_cls` in checkpoint | `run_experiment.py` MODEL_ZOO |
| 3 | `MBertModel` | `bert-base-multilingual-cased` | Multilingual BERT baseline | Baseline | UNKNOWN | YES (in zoo) | NO | `run_experiment.py` |
| 4 | `DistilBertMultilingualModel` | `distilbert-base-multilingual-cased` | Efficient multilingual baseline | Baseline | UNKNOWN | YES (in zoo) | NO | `run_experiment.py` |
| 5 | `IndicBertModel` | `ai4bharat/indic-bert` | Indic language baseline | Baseline | UNKNOWN | YES (in zoo) | NO | `run_experiment.py` |
| 6 | `EmergentPathTriageModel` | `xlm-roberta-base` | E-PATH-CO-REASON novel architecture | **Novel** | PARTIAL (smoke) | YES (in zoo) | **NO** | `90b58e1` feat(multilingual) |
| 7 | `EmergentPathTriageTransformer` | `xlm-roberta-base` | Full E-PATH with DCES/DCRR/CTB/DCP/AMCO/DCCF | **Novel** | **NOT with production data** | YES (in code) | **NO** | Same commit |

## Architecture Drift Analysis

### Drift 1: Naming Mismatch
- **Source code**: `XLMRobertaLargeModel` class wraps `xlm-roberta-base` (hidden=768, layers=12).
- **HuggingFace**: `xlm-roberta-large` would have hidden=1024, layers=24.
- **Classification**: **YELLOW** — Confusing but not functionally broken. The model works with base-size weights.

### Drift 2: E-PATH-CO-REASON Implementation vs Checkpoint
- **Source code**: `EmergentPathTriageTransformer` is fully implemented with DCES, DCRR, CTB, DCP, AMCO, DCCF modules.
- **Checkpoint**: Contains ZERO E-PATH components. Pure `encoder → classifier` architecture.
- **Classification**: **RED** — The novel architecture exists only in code, not in any trained artifact on this clone.

### Drift 3: Checkpoint.pt vs Audit Prompt Expectations
- **Audit prompt**: References `best_model.pt` with SHA `9b4a15e1...`, 778K test rows, high accuracy.
- **This clone**: Contains `checkpoint.pt` with SHA `4479b86d...`, 800 test rows, near-random accuracy.
- **Classification**: **RED** — The expected frozen checkpoint artifact is not present.

### Drift 4: E-PATH Results Directory
- `results/emergent_path_triage/` exists with its own `checkpoint.pt` (1.1GB), metadata, and metrics.
- Same git commit `3760b26`, same timestamp range (~10 minutes earlier), same CPU/no-GPU environment.
- **Classification**: **YELLOW** — Both checkpoints are smoke-test artifacts from the same development session, NOT production-trained models.

## Key Finding

The E-PATH-CO-REASON architecture represents a genuine novel contribution at the **source code level**, but NO trained E-PATH checkpoint exists in this repository that demonstrates learned E-PATH-specific behaviors (routing, evidence synthesis, thought block selection). The production evaluation metrics cited in the audit prompt come from a DGX artifact (`best_model.pt`) that is not present on this clone.
