# Final Repository Audit

Written before any cleanup (12 December 2026). Nothing was deleted or overwritten while producing this audit.

## 1. Repository state
| Item | Finding |
|---|---|
| Root | `C:\Users\bhuta\Desktop\MediTriageAI_Data_Engine` |
| Branch | `training-pipeline` (main branch: `main`) |
| HEAD | `f22047c verify: independent re-check of site C diagnostic` |
| Earlier cleanup or final commit | None. The last five commits are research commits about the Yale data; no submission-package commit exists. |
| Tracked and modified | `README.md`, `SYSTEM_ARCHITECTURE.md` (both edited additively) |
| Untracked | 38 entries, including `prototype/`, `scripts/hx/`, `scripts/xlmr/`, `reports/final_submission/`, `data/meditriageai_hx/`, `tests/test_hx_*`, `tests/test_prototype_*`, `tests/test_response_enhancer.py`, `DEMO_README.md` |
| Ignored (by `.gitignore`) | `.venv/`, `.pytest_cache/`, `data/dashboard/`, `data/mimic_*`, `data/mc_med/`, `data/processed/`, `frontend/dist/`, `frontend/node_modules/`, `logs/`, `experiments/`, `pod_upload/`, `graphify-out/`, `results/*` (checkpoints), caches |
| Background processes | One leftover: my FastAPI server (PID 9012, port 8000) from an earlier check. It was stopped by PID. Other Python processes belong to other programs and were not touched. Streamlit (port 8791) was already stopped. No Word or PowerPoint process is running. |

Important: `results/*` is git-ignored, so checkpoints and run outputs will not enter a commit. That is intended (large files, restricted derivatives).

## 2. Authoritative files
| Role | Authoritative file |
|---|---|
| Final internship report | `reports/final_submission/final_package/MediTriageAI_Final_Internship_Report.pdf` (+ `.docx`); changes listed in `REVISED_REPORT_CHANGELOG.md` |
| Original report (immutable) | `original_report_backup/internship_report_ORIGINAL.pdf` (SHA-256 prefix 6f4a2654871f6841) |
| Certificate source | Page 4 of the final report (identical to page 4 of the original) |
| Presentation | `MediTriageAI_Final_Viva_Presentation.pptx` (16 slides, speaker notes), script `VIVA_PRESENTATION_SCRIPT.md` |
| Research paper | `MediTriageAI_Final_Research_Paper.md` (final package); longer manuscript history under `reports/phase7*` and `paper/` |
| Application | `prototype/` (Track A, Streamlit), `dashboard/` + `frontend/` (Track B), `triagesafe/` |
| Experiment results | `results/xlmr_base_hx_urgency/` (XLM-R), `reports/final_submission/experiments/results.json` (TF-IDF) |
| Diagrams | `diagrams/` (`.drawio` + `.png`), generator `diagrams/make_diagrams.py` |
| Viva materials | `viva_preparation/` and `STRICT_EVALUATOR_QA.md` |

## 3. Superseded, duplicate or historical (kept, labelled)
| File | Status |
|---|---|
| `FINAL_INTERNSHIP_PROJECT_REPORT.{md,docx,pdf}` (36 pages) | An earlier, different document. **Superseded** by the revised 12-to-17-page report. Kept for history; do not submit. |
| `MediTriageAI_Final_Presentation.pptx`, `..._v2_xlmr.pptx` (earlier decks) | Superseded by the viva presentation. Kept. |
| `MEDITRIAGEAI_RESEARCH_PAPER*.md`, `*_pre_closure.md`, `DEMO_SCRIPT_pre_closure.md`, `FINAL_SUBMISSION_CHECKLIST_pre_closure.md` | Earlier paper and checklist versions. Kept. |
| `previous_versions/` | Backups made at each stage. Kept. |
| Root `API_REFERENCE.md`, `PROJECT_STATUS.md`, `DEPLOYMENT.md`, `TRAINING_GUIDE.md`, templates | Describe the older trainer framework. Kept; the root README says so. |
| `paper_artifacts/diagrams/architecture.png`, `pipeline.png` | Older TriageSafe paper figures (git-ignored). Historical; not the current architecture. |
| `document_build/mermaid_sources/` + `build_diagrams.py` | Mermaid diagrams for the superseded 36-page report. Historical. |

## 4. Temporary or regenerable files (cleanup candidates)
All are rendered previews or superseded intermediate builds that can be regenerated from the kept scripts.
- `deck_preview/`, `deck_preview2/`, `deck_preview3/` (slide PNG renders)
- `revised_report_build/`: `pv_a1_*.png`, `pv_a2_*.png`, `m*.png`, `montage_new.png`, `ref_orig_p*.png`, `cert_check.png`, and the superseded iterations `rr_build_a1/a2.docx`, `rr_stage_a1/a2.{docx,pdf}`
- `document_build/`: `pages_preview/`, `pv2/`, `sheet*.png`, `c2_page.png`, `eq_page.png`, `final_check.png`
- `__pycache__/` in `prototype/` and `src/`, and `.pytest_cache/`

Kept even though intermediate (purpose uncertain): `rr_build_a3.docx`, `rr_stage_a3.*` (source of the final DOCX/PDF), all other `document_build` DOCX/PDF iterations and scripts, `node_modules/`, `.venv/`.

## 5. Documentation inventory
READMEs found: root `README.md`, `DEMO_README.md`, `final_package/README.md`, `analysis/README.md`, `models/emergent_path_triage/README.md`, `paper_artifacts/README.md`, and third-party/data READMEs under `data/` and `datasets/` (not edited). There is **no** README in `prototype/`, `dashboard/` or `frontend/`; these will be added. Root `README.md` contains Track A/B, launch, tests, XLM-R and the final-submission section but also repeated or stale parts and no certificate/diagram links.

## 6. Diagram inventory (before this task)
Existing `.drawio`: five (original proposed, HX actual, XLM-R pipeline, Streamlit, FastAPI/React) plus the response-enhancement diagram. (Update: the three missing diagrams, overall system, data preparation and request-to-response, plus a TF-IDF/XLM-R workflow, were created in Phase 5; see `diagrams/DIAGRAM_INVENTORY.md`.) The PNGs were rendered by script from the same geometry, not exported by draw.io (see Phase 5 notes).

## 7. Risks found
- Two reports and several decks sit side by side; an evaluator could open the wrong one (mitigated by README and handover).
- `results/*` and `data/*` are ignored; the commit will not contain checkpoints or restricted data (correct).
- Many untracked directories include very large or credentialed data (`data/external_yale/`, `data/mimic_derived/`, `data/mm_mcmed/`); these must not be staged.
