# Final setup checklist (any Windows machine)

Run from the repository root in PowerShell. Tick each line before the viva.

## 1. Dependencies
- [ ] Python 3.12 installed (`python --version`); the project was run on 3.12.10.
- [ ] `python -m pip install -r requirements.txt` completes without errors (torch, transformers < 4.45, scikit-learn, streamlit, fastapi, uvicorn, lightgbm, sentence-transformers).
- [ ] Optional, only to rebuild the React app: Node.js, then `cd frontend; npm install; npm run build` (a built `frontend/dist` already exists).

## 2. Model and data artifacts (what is and is not portable)
| Artifact | Needed for | In git? | If missing |
|---|---|---|---|
| `prototype/artifacts/hx_tfidf_baseline.joblib` (1.3 MB) | Streamlit "Research demo" tab | untracked, not ignored | `python scripts/hx/exp_baselines_s2.py` rebuilds it in seconds (fixed seed) |
| `data/meditriageai_hx/*.jsonl` | rebuilding the baseline, tests | untracked | copy the folder; do not regenerate |
| `results/xlm_roberta_large/checkpoint.pt` (~1 GB, untrained step-0) | Streamlit XLM-R tabs only | git-ignored | app still runs; transformer tabs are disabled with a warning |
| `xlm-roberta-base` tokenizer and config in the local Hugging Face cache | same tabs | not in repo | `engine.py` uses `local_files_only=True`: on a new machine run once with internet: `python -c "from transformers import AutoTokenizer, AutoConfig; AutoTokenizer.from_pretrained('xlm-roberta-base'); AutoConfig.from_pretrained('xlm-roberta-base')"` |
| `results/xlmr_base_hx_urgency/` (metrics, predictions, `best_checkpoint.pt`) | evidence for the report; recomputing metrics | checkpoint git-ignored | copy the folder; never retrain for the viva |
| `data/dashboard/model.txt`, `meta.pkl` | Track B only | git-ignored, derived from credentialed data | Track B cannot run on another machine; demo Track A only |
Credentialed-data folders (`data/external_yale`, `data/mimic_derived`, `data/mm_mcmed`, `data/dashboard`) must stay on the original machine.

## 3. Environment configuration
- [ ] No environment variable is required for Track A. The optional AI layer is off unless `MEDITRIAGE_AI_API_KEY` is set; leave it unset for the viva.
- [ ] `.env` is not needed for the demo (`.env.example` is for an older API service).
- [ ] Port 8791 is free (Streamlit). Port 8765 belongs to another application: do not use it.
- [ ] Set `PYTHONIOENCODING=utf-8` if Hindi text prints as errors in the console.

## 4. Launch and verify
```powershell
python -m streamlit run prototype/app.py --server.port 8791 --server.address localhost --server.headless true
```
- [ ] Open http://localhost:8791; the disclaimer is visible and the "Research demo (HX baseline)" tab answers a test sentence.
- [ ] Track B (only on the original machine): `python -m uvicorn dashboard.api:app --host 127.0.0.1 --port 8000`, then http://127.0.0.1:8000/api/health returns `{"ok":true}`.
- [ ] Terminal fallback: `python scripts/pipeline_demo.py "Mera bhut dard ho raha hai aur bukhar bhi hai"`.
- [ ] Tests: `python -m pytest tests/test_prototype_demo.py tests/test_prototype_safety.py tests/test_hx_pilot.py tests/test_hx_gate4b.py -q` gives 33 passed.

## 5. Files to bring
- [ ] `MediTriageAI_Final_Internship_Report.pdf` (and the original backup if asked), `MediTriageAI_Final_Viva_Presentation.pptx` plus a PDF export, `viva_preparation/`, `diagrams/*.drawio` and `.png`.
- [ ] Open the PPTX once on the viva machine to check fonts (Calibri) and the slide 10 and 13 layout.
