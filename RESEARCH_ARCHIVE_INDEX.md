# Research archive index

Maps every research stream to its evidence. Companion files: `EXPERIMENT_INDEX.csv`, `CHECKPOINT_MANIFEST.csv`, `LITERATURE_INDEX.csv`, `FINAL_RESEARCH_HANDOVER.md`, `CLAUDE.md`.

Keep the four streams separate. Their datasets, metrics and conclusions must never be combined.

## Where things live
| Location | What it holds |
|---|---|
| Existing paths (`reports/`, `paper/`, `results/`, `scripts/`, `models/`, `triagesafe/`, `prototype/`) | Current, tracked work. Never overwritten by this archive. |
| `archive/origin_main/` | Files that were on `origin/main` but are no longer at the branch tip, at their original relative paths (literature survey, master context capsule, SUMMARY_OF_EVENTS, STATE_SUMMARY, BASELINE_RESULTS, LEAKAGE_AUDIT, model-zoo metrics, ablation tables, clinician annotation CSVs, Colab notebook). |
| `archive/commit_208e2b3/` | Per-version model-zoo result reports (RESULTS_MASTER through V7, mBERT and XLM-R reports, retrain logs, SVM analysis). |
| `archive/commit_9b432c2/` | The 2026-07-18 zoo metrics files, which differ from the 07-25 ones. |
| `archive/cleanup_f460b7c/` | Text files removed by cleanup commit f460b7c: earlier paper versions, audits, phase reports, docs, `.planning/`, `docs1/`. Binary build intermediates are not restored (still in Git history). |
| `archive/old_workspace/` | Aggregate evidence copied from `C:\Users\bhuta\Desktop\MediTriageAI_Data_Engine`: multilingual forensic reports, E-PATH smoke and DGX-claim reports, baseline_experiment_a metrics, TriageSafe and multimodal summaries, OALD logs, paper artifact tables. |
| `archive/RESTORE_MANIFEST.csv` | One row per file considered: source, original path, archive path, bytes, SHA-256, and what was done (restored, skipped as duplicate, not copied and why). |

Where a file existed in two sources with different content, both are kept (for example two versions of `summary_agefree.json`: the old-workspace one is 144,210 bytes, the f460b7c one 137,144 bytes). Byte-identical duplicates were stored once.

## Stream A: original model zoo (MTSamples + templated Hinglish)
- Code: `models/*.py`, `src/model.py`, `scripts/{train,run_experiment,evaluate,train_ddp,colab_train}.py`.
- Evidence: `archive/origin_main/{BASELINE_RESULTS,DIAGNOSIS_V2,SAMPLING_FIX,LEAKAGE_AUDIT,ANNOTATION_INTEGRITY_CHECK,CONFUSION_ANALYSIS,STATE_SUMMARY,SUMMARY_OF_EVENTS,FINAL_STATE_SUMMARY}.md`, `archive/origin_main/results/*/metrics.json` (07-25 run), `archive/commit_208e2b3/RESULTS_MASTER*.md`, `archive/old_workspace/results/multilingual_forensic/` (11 reports).
- Status: only classical baselines and the 07-25 zoo metrics are usable. Earlier runs used tiny random stand-ins or a broken subset. No mBERT, DistilBERT or MuRIL checkpoints survive.

## Stream B: E-PATH-CO-REASON and AMCO
- Code: `models/emergent_path_triage/`, `ref/experiments.py`.
- Evidence: `archive/old_workspace/results/emergent_path_triage/` (smoke metrics, forensic correction report, post-training manifest), `archive/origin_main/analysis/results/ablation_summary/ablation_results.csv`, `archive/origin_main/results/baseline_campaign/`, `archive/origin_main/meditriageai_colab_execution.ipynb`.
- Status: implemented; AMCO has STATIC and HOMOSCEDASTIC only; trained at smoke scale only. The DGX 10-epoch result is claimed-only.

## Stream C: MEDiTRIAGEAI-HX
- Data: `data/meditriageai_hx/`. Results: `results/xlmr_base_hx_urgency/`. Reports: `reports/final_submission/`, `reports/dataset_rebuild/`.
- Status: fully trained, evaluated, hash-verified. This is the live demo stream.

## Stream D: TriageSafe, multimodal study, ALC-FS
- D1: `results/triagesafe/`, `results/v62*`, `results/v62_yale`, `results/yale_diagnostics`, `reports/research/`, `reports/v62*`, `paper/v6_1/`.
- D2: `reports/final_research_audit/` (audit 01-08), `archive/old_workspace/results/mm/summary.json`, `archive/old_workspace/reports/transfer_mimic/agefree_v1/`.
- Status: trained, evaluated, audited. 48 checkpoints preserved locally (not in GitHub).

## Manuscripts
| File | Stream | Status |
|---|---|---|
| `paper/MEDITRIAGEAI_RESEARCH_MANUSCRIPT.md` | A | unpublished working draft, superseded |
| `reports/final_submission/final_package/MediTriageAI_Final_Research_Paper.md` | C | preliminary report |
| `reports/final_submission/final_package/MediTriageAI_IEEE_Review_Paper.docx/.pdf` | C | review paper, 10 audited references |
| `reports/final_submission/final_package/MediTriageAI_Final_Internship_Report.docx/.pdf` | A to C | official, do not edit |
| `paper/triagesafe.tex` (v6), `paper/v6_1/` | D1 | IEEE conference drafts |
| `archive/cleanup_f460b7c/reports/final_submission/MEDITRIAGEAI_RESEARCH_PAPER*.md` | C | earlier paper versions (history) |
| `archive/cleanup_f460b7c/reports/final_submission/final_package/FINAL_INTERNSHIP_PROJECT_REPORT.md` | A to C | superseded 36-page report text |

## Historical versus current evidence
- Current: items under existing paths, and rows in `EXPERIMENT_INDEX.csv` marked "completed, evaluated".
- Historical or superseded: `archive/`. Read `EXPERIMENT_INDEX.csv` caveat column before quoting any number from it.
- Invalid: A02 and A03 (tiny random models, slicing bug). Claimed-only: B06 (DGX run). Do not present these as results.

## Excluded from GitHub (kept locally)
See `FINAL_RESEARCH_HANDOVER.md`, section "Excluded from GitHub".

### Third-party dataset copies no longer tracked (2026-12-13)
These files remain on disk at the same paths but are not in the public tree. Full path, SHA-256, source, reason and backup location are in `FINAL_RESEARCH_HANDOVER.md` section 5a. Some links in older archive documents may point to them.
- `meditriage/data/canonical/v1.0.0/dataset.parquet`, `meditriage/data/canonical/pilot/dataset.parquet`, `meditriage/data/raw/mtsamples.csv`
- `data/clinical_triage_clean.csv`, `data/clinical_triage_hinglish.csv`, `data/ood_queries.csv`
- `archive/origin_main/meditriage/data/processed/clinician_{annotation_sheet_178,annotation_template,test_set_v2}.csv`
- `archive/origin_main/analysis/results/experiment_2026_07_20_071544/tables/failure_cases.csv`
- `archive/old_workspace/results/multilingual_cache/translation_cache.json`

Sanitized in place (embedded sample text removed): `docs/dataset_schemas.json`, `archive/commit_208e2b3/svm_analysis.json`, `archive/old_workspace/scratch/adapter_audit_results.json`.

Old public commits, forks and cached copies may still contain earlier versions (history was not rewritten).

## Final release (2026-12-13)
`reports/final_submission/final_package/final_viva_release/`: `MediTriageAI_Complete_Research_Report.docx` / `.pdf` (all four streams, literature by verification level, appendices from the three index files), `MediTriageAI_Final_Research_Viva.pptx` (22 slides with speaker notes), `MediTriageAI_Viva_Demo_Guide.md`, `figures/` and `build/` (scripts that regenerate the charts from result files). Separate from the official internship report, certificate and earlier papers, which were not edited.
