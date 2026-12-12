# Final handover (12 December 2026; submission and viva 14 December 2026)

## What is ready
- Revised internship report, separate certificate, viva deck, research paper, ten architecture diagrams, viva preparation, working Streamlit demo.
- Tests: the 57 tests covering this submission passed. `verify_consistency.py` printed CONSISTENT. All ten draw.io files validated. Details: `FINAL_SUBMISSION_CONSISTENCY_REPORT.md`.

## Where things are (folder `reports/final_submission/final_package/`)
| Item | Path |
|---|---|
| Final report (17 pages) | `MediTriageAI_Final_Internship_Report.pdf`, `.docx` |
| Certificate (1 page, unchanged copy of report page 4) | `MediTriageAI_Internship_Certificate.pdf` |
| Viva deck (16 slides + notes) | `MediTriageAI_Final_Viva_Presentation.pptx` |
| Research paper | `MediTriageAI_Final_Research_Paper.md` |
| Diagrams: editable source / preview | `diagrams/*.drawio` / `diagrams/*.png`; list in `diagrams/DIAGRAM_INVENTORY.md` |
| Viva preparation | `viva_preparation/`, `STRICT_EVALUATOR_QA.md`, `VIVA_PRESENTATION_SCRIPT.md` |
| Starting point | `README.md` in the repository root |

## Run the demo
From the repository root in PowerShell: `python -m pip install -r requirements.txt`, then
`python -m streamlit run prototype/app.py --server.port 8791 --server.address localhost --server.headless true` and open http://localhost:8791. Steps and test inputs: `DEMO_README.md`. Do not use port 8765.

## Say these limitations out loud
- Data are synthetic and AI-authored; no clinician or native-speaker review; all partitions exposed, no sealed test.
- Models under-triage urgent cases. XLM-R and TF-IDF intervals overlap; one seed.
- The XLM-R model in the app is untrained; the trained checkpoint is not integrated.
- Track A and Track B are separate. Track B needs local credentialed-data files.
- The optional live API call in the response explanation was never tested with a real key. Templates are offline and deterministic.
- Diagram PNGs were rendered by script from the same specification, not exported by draw.io.

## Cleaned up and kept
Removed 58 regenerable items (preview images, intermediate report builds, caches, about 29 MB), each logged first in `FINAL_CLEANUP_LOG.md`. Kept: all datasets, results, checkpoints, source, tests, original report and certificate, earlier decks, the superseded 36-page report (marked superseded), and all backups in `previous_versions/`.

## Commit
One local commit, not pushed. The hash cannot be written inside the commit itself; read it with `git log -1 --oneline`.

## Submit these files separately
1. `MediTriageAI_Final_Internship_Report.pdf` (and `.docx` if asked for Word)
2. `MediTriageAI_Internship_Certificate.pdf`
3. `MediTriageAI_Final_Viva_Presentation.pptx`
4. `MediTriageAI_Final_Research_Paper.md`
5. The `diagrams/` folder (`.drawio` and `.png`)
6. The repository (or a zip of it without `data/`, `results/` checkpoints and `node_modules`)
Keep for the viva only: `viva_preparation/`.
