# Setup and Run Guide (Windows, PowerShell, repo root)

Requirements: system Python 3.12 with the packages in `requirements.txt` (torch, transformers 4.44, scikit-learn, streamlit, fastapi, uvicorn, sentence-transformers, lightgbm, joblib). Node is needed only to rebuild the React app (a built `frontend/dist` is present). Use the system `python`, not `.venv`. Avoid port 8765 (another app).

## 1. Prototype A (main demo)
```powershell
python -m streamlit run prototype/app.py --server.port 8791 --server.address localhost --server.headless true
```
Open http://localhost:8791 . First load takes ~20 s (loads the 1 GB checkpoint). If `prototype/artifacts/hx_tfidf_baseline.joblib` is missing, rebuild it:
```powershell
python scripts/hx/exp_baselines_s2.py
```

## 2. Prototype B (English ED demo, needs local artifacts)
```powershell
python -m uvicorn dashboard.api:app --host 127.0.0.1 --port 8000
```
Needs `data/dashboard/model.txt` and `meta.pkl` (local, gitignored, derived from credentialed data; rebuild via `python dashboard/build_artifacts.py`, ~4 min, needs credentialed data on this machine). To rebuild the UI: `cd frontend; npm install; npm run build`.

## 3. Command-line inference
```powershell
python scripts/pipeline_demo.py "Mera bhut dard ho raha hai aur bukhar bhi hai"
```

## 4. Reproduce research artefacts
```powershell
python scripts/hx/build_v1_2.py
python scripts/hx/build_splits_s2.py
python scripts/hx/exp_baselines_s2.py
python scripts/hx/gate4b_style_audit.py --data data/meditriageai_hx/pilot_v1_2_style_balanced.jsonl --out reports/dataset_rebuild/gate4b/style_audit_pilot_v1_2_all.json
```
(`build_v1_2.py` writes `pilot_v1_2_style_balanced.jsonl`; re-running regenerates it from read-only v1.1 and overwrites only that file.)

## 5. Tests
```powershell
python -m pytest tests/test_prototype_demo.py tests/test_prototype_safety.py tests/test_hx_pilot.py tests/test_hx_gate4b.py -q
```

## 6. Stopping servers
Close the terminal running the server (Ctrl+C). Do not stop processes you did not start.

## 7. Safety reminders
Synthetic or illustrative text only. Never enter real patient data. Do not upload credentialed data, derived embeddings or notes anywhere. The optional AI layer stays off unless you set `MEDITRIAGE_AI_API_KEY` yourself; nothing is committed or pushed by these steps.

## XLM-R research experiment (optional, about 35 minutes on CPU, needs roughly 3 GB free RAM and the cached `xlm-roberta-base`)
```
python scripts/xlmr/train_xlmr.py
python scripts/xlmr/eval_xlmr.py dev
python scripts/xlmr/eval_xlmr.py eval
```
Outputs go to `results/xlmr_base_hx_urgency/` (existing outputs must be moved first; the eval script refuses to re-run). Do not run two trainings at once. Not needed for the demo.
