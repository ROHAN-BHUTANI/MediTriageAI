# dashboard/ — Track B backend (FastAPI)

The backend for the English emergency-department application (Track B). It is **separate from Track A** and is not a multilingual model.

## What is here
| File | Purpose |
|---|---|
| `api.py` | FastAPI app. Routes: `GET /api/health`, `GET /api/map`, `GET /api/search`, `POST /api/predict`. Serves the built React app from `frontend/dist`. |
| `core.py` | Prediction logic (LightGBM on TF-IDF, MiniLM retrieval features and vitals, conformal threshold) |
| `build_artifacts.py` | Builds the local model files from credentialed data |
| `app.py` | Earlier standalone interface |

## Requirements
The model files `data/dashboard/model.txt` and `meta.pkl` are derived from credentialed MIMIC-IV-ED data. They stay on the local machine and are **not in the repository**. Without them the API cannot predict.

## Run
```powershell
python -m uvicorn dashboard.api:app --host 127.0.0.1 --port 8000
```
Open http://127.0.0.1:8000.

## Limits
English only. The Hindi/Hinglish output is a word-level re-rendering of the English input, not multilingual inference. There is no database, login or cloud deployment. Research use only; not clinically validated. Do not use the browser voice-dictation button (it sends audio to the browser vendor's speech service).
