# prototype/ — Track A (Streamlit research demo)

A small web app that shows how a triage-text pipeline works. It is a **research demo, not a medical device**. Use synthetic or illustrative text only.

## What is here
| File | Purpose |
|---|---|
| `app.py` | The Streamlit interface (tabs, input checks, results) |
| `engine.py` | Loads the TF-IDF model and the XLM-R tokenizer and runs inference |
| `safety.py` | Input validation and the rule-based red-flag keyword screen |
| `response_enhancer.py` | "AI-assisted Response Explanation": templates in English, Hindi, Hinglish, plus an optional API step |
| `ai_layer.py`, `hx_demo.py`, `normalization_experiment.py` | Earlier helper code kept for the demo |
| `artifacts/` | The saved TF-IDF model (`hx_tfidf_baseline.joblib`); rebuild with `python scripts/hx/exp_baselines_s2.py` |

## Run
From the repository root (Windows PowerShell):

```powershell
python -m streamlit run prototype/app.py --server.port 8791 --server.address localhost --server.headless true
```

Open http://localhost:8791. Port 8765 belongs to another application.

## What you will see
- **Research demo tab:** urgency estimate and specialist group from the TF-IDF model, plus a separate red-flag banner from keyword rules. Short or invalid input is refused.
- **Response explanation:** five short sections (understanding, estimate, how it was produced, safety warning, uncertainty). It never changes the estimate or the warning.
- **Other tabs (tokens, embeddings, prediction):** use an **untrained** XLM-R checkpoint (step 0). They show mechanics only. Do not read their output as a prediction.

## Requirements
Python 3.12 and `requirements.txt`. The transformer tabs need the XLM-R tokenizer in the local Hugging Face cache (one online download on a new machine) and the checkpoint `results/xlm_roberta_large/checkpoint.pt`.

## Optional API step
Off by default. It needs the environment variable `MEDITRIAGE_AI_API_KEY` and a consent tick in the interface. It is **unverified** with a real key. Never enter real patient data.

## Limits
Trained on synthetic data; the model can under-triage; the keyword screen is not validated; Hindi and Hinglish templates are not native-reviewed. See [the root README](../README.md).
