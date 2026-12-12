# Repository Inventory (OALD 48-hour plan, Part 5)

Snapshot taken 2026-12-10 on branch `training-pipeline` (no modified/staged tracked files; no stashes). The older `docs/REPOSITORY_INVENTORY.md` was **not** touched.

## Top-level sizes (files)
| Dir | Size | Files | Role |
|---|---|---|---|
| results | 8.6G | 477 | model checkpoints, predictions, run outputs (git-ignored `results/*`) — **keep** |
| data | 1.1G | 106 | processed cohorts (`mimic_iv_ed/` splits, `mc_med/`, `mm_mcmed/`, `mimic_derived/`, `external_yale/`) — credentialed-derived, **local only** |
| docs / docs1 | 12M / 92K | 81 / 4 | project docs, audits — keep |
| paper, paper_artifacts | 2.3M / 421K | 86 / 26 | manuscript drafts and figures — **never overwrite** |
| reports | 1.8M | 83 (+new) | `recovery/`, `transfer_mimic/`, `final_research_audit/`, `oald_48h/` |
| scripts | 1.1M | 84 | pipelines; `mm/`, `mm_agefree/` untracked research code |
| experiments | 64K | 8 | git-ignored (`.gitignore:105 experiments/`); holds new `oald_v1/` |
| models, src, tests, meditriage | — | — | source code and tests — keep |
| scratch, logs, reconstruction, ref, analysis, triagesafe, xet, pod_upload (12M), test_results (empty), test_amp_results (empty) | small | — | uncertain/legacy — recommend archive review, **not deleted** |

## Research assets (retain)
- Checkpoints: 52 `.pt/.pth/.ckpt` files in `results/` (24 original MC-MED in `results/mm/`, 24 age-free in `results/mm_agefree/checkpoints/`, plus XLM-R and others).
- Predictions: `results/mm_agefree/runs/*_mcmed_test_probs.npz`, `results/mm_agefree/mimic_probs/*.npz`, `results/mm/`, `results/triagesafe/`, `results/v62*/`, `results/yale_diagnostics/`.
- Audit/research reports: `reports/final_research_audit/` (01–08), `reports/recovery/`, `reports/transfer_mimic/agefree_v1/`.
- New this phase: `reports/oald_48h/` (11 deliverables + manifests), `experiments/oald_v1/` (code, aggregates), `results/oald_v1/` (local outcome arrays, predictions, logs).

## Data schemas verified (headers/aggregates only)
- MC-MED `data/mc_med/visits.csv`: 105,834 ESI-valid visits; has `ED_dispo`, `DC_dispo`, `Admit_service`, ESI, vitals, CC. 
- MIMIC-IV-ED splits (`data/mimic_iv_ed/splits/*.parquet`): triage-level columns only; **no outcome fields**. Outcomes come from the raw zip `mimic-iv-ed-2.2.zip` (`ed/edstays`), read on the fly.
- MIMIC-IV hosp/icu tables: **not present locally**.

## Ambiguous items for the user to decide (nothing removed)
- `scratch/` (45 files), `pod_upload/` (12M), `xet/`, `logs/`, `test_results/` and `test_amp_results/` (empty dirs), `docs1/`: purpose uncertain; archive rather than delete.
- Memory/docs that call the MIMIC test "sealed/untouched": misleading (see `MIMIC_TEST_EXPOSURE_AUDIT.md`); correction pending user go-ahead.
- `reports/final_research_audit/07_*`: wrong QA-MoE citation (MICCAI "0666", arXiv 2604.09905) still present; correction pending.
- `data/` and `results/` MIMIC-derived files must never be uploaded to Kaggle or third-party services.
