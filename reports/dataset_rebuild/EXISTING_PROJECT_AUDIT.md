# Existing Project Audit (Phase 0)

Full detail lives in `reports/final_delivery/` (PROJECT_AUDIT, LABEL_QUALITY_AND_BASELINE_AUDIT, MODEL_RECOVERY_DECISION, EMBEDDING_AUDIT). This file records the state at the start of the rebuild and answers the eight discrepancies.

## Repository state
- Branch `training-pipeline`, commit `f22047c`, 0 tracked modifications, 0 stashes.
- Untracked: 18 pre-existing research paths (MIMIC/MC-MED derivatives, phase reports, `scripts/mm*`), plus files created in the previous delivery (`reports/final_delivery/`, `prototype/`, `presentation/`, `paper/MEDITRIAGEAI_RESEARCH_MANUSCRIPT.md`, `DEMO_README.md`, three scripts, one test).
- `temp_test_checkpoints/` (6.6 GB): inspected before removal. It held `best_model.pt`/`latest_model.pt` (3.3 GB each), two `.sha256` files and a 561-byte `predictions.csv` produced by `tests/test_emergent_path_triage.py:1711` using a 2-sample toy dataset. Untracked, not git-ignored, rewritten on every test run. Removed on your instruction ("delete if unnecessary"); nothing else was deleted.
- Existing assets (all untouched): datasets (`data/processed/improved/dataset_improved.csv`, `data/clinical_triage_*.csv`), checkpoints (`results/emergent_path_triage`, `results/xlm_roberta_large`, `results/baseline_experiment_a`, `results/smoke_test`, `results/mm*`), tokenizer logic (`src/vocab_injection.py`), training/eval (`scripts/train.py`, `src/trainer.py`, `src/evaluation.py`), prototype (`prototype/`, old `dashboard/`), manuscripts (drafts listed in `final_delivery/MANUSCRIPT_STATUS.md`).

## The eight discrepancies
| # | Question | Evidence-based answer |
|---|---|---|
| 1 | 10 vs 13 departments | Repo implements 13 (`src/model.py`, frozen spec). Those 13 are a by-product of a mapping from MTSamples specialty names (`src/specialty_mapping.py`), not a clinically derived routing set. The 10-class scheme is not found anywhere. Unresolved for the report; resolved for the rebuild by designing the taxonomy from sources (see TAXONOMY_PROPOSAL.md) |
| 2 | 7 vs 39 tokens | Repo adds 39 variants, 7 rows anchored. Report's 7 tokens overlap by 3. Not reconcilable |
| 3 | 17,996 examples | Consistent with 19,996 - 2,000 test (draft lineage); source file not located. Inference only |
| 4 | MTSamples -> synthetic Hinglish | Confirmed: templated Hinglish prefix + one English fragment |
| 5 | Regex urgency labels | Confirmed: `regex_heuristic_v0` on all 16,030 rows |
| 6 | ~96% one class | Confirmed: S4 = 96.1% (99.04% in `clinical_triage_hinglish.csv`) |
| 7 | 89.9% / 88.0% | Not reproduced; no artifact supports it |
| 8 | DGX checkpoint | Absent locally; cited only in an internal forensic report (13 classes, 8.2M rows, different run) |

## Consequence
The existing data cannot serve as the basis of a research benchmark: labels are heuristic, Hinglish is templated, and there is no urgency rubric. This justifies rebuilding from a documented taxonomy (this effort), not extending the old files. Old artifacts are preserved for provenance only.
