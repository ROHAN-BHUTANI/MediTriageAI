# prototype/ — Track A (Streamlit research demo)

A small web app that shows how a triage-text pipeline works. It is a **research demo, not a medical device**. Use synthetic or illustrative text only.

## What is here
| File | Purpose |
|---|---|
| `app.py` | Streamlit **research workbench**: sidebar navigation to sections A-I (overview, dataset, baselines, XLM-R lab, embeddings, architecture, live demo, error analysis, evidence library) |
| `workbench/` | `data.py` (artifact loaders), `inventory.py` (live artifact catalogue), `pages_research.py` (sections A-F, H, I), `demo.py` (section G), `ui.py` (styling, charts) |
| `hx_demo.py` | TF-IDF + logistic-regression model (urgency and specialist category), trained on synthetic HX data |
| `xlmr_urgency.py` | Loads the fine-tuned XLM-R urgency model from the research experiment, only if its weights file is present and matches the recorded SHA-256 |
| `ai_assist.py` | AI-assisted layer: offline TF-IDF explainer (word contributions) and an optional Gemini second opinion (key in `GEMINI_API_KEY`, consent required, only escalates caution) |
| `safety.py` | Input validation and the rule-based red-flag keyword screen |
| `response_enhancer.py` | Plain-language explanation: templates in English, Hindi, Hinglish, plus an optional external API step |
| `engine.py`, `ai_layer.py`, `normalization_experiment.py` | Earlier helper code. The app no longer uses them (`engine.py` loads an untrained step-0 checkpoint from an earlier phase) |
| `artifacts/` | The saved TF-IDF model (`hx_tfidf_baseline.joblib`); rebuild with `python scripts/hx/exp_baselines_s2.py` |

## Run
From the repository root (Windows PowerShell):

```powershell
python -m streamlit run prototype/app.py --server.port 8791 --server.address localhost --server.headless true
```

Open http://localhost:8791. Port 8765 belongs to another application.

## Evidence rule
Every number and chart in the workbench is read from a project artifact (`results/`, `reports/`, `data/`) or is a labelled calculation from one. A missing artifact is shown as unavailable. Real embedding rows come from `reports/final_submission/workbench/legacy_step0_embedding_rows.npz` (made by `scripts/extract_embedding_vectors.py` from the untrained step-0 checkpoint). The artifact catalogue is `reports/final_submission/RESEARCH_ARTIFACT_INVENTORY.md` (`python scripts/build_artifact_inventory.py`).

## What is ML and what is not
| Part | Type |
|---|---|
| TF-IDF baseline | Trained ML model (synthetic data). Needs `prototype/artifacts/hx_tfidf_baseline.joblib` |
| XLM-R fine-tuned | Trained ML model. Needs `results/xlmr_base_hx_urgency/best_checkpoint.pt` (about 1.1 GB, **not stored in Git**). If the file is missing the app says "Not available" and shows no XLM-R output |
| Safety screen | Hand-written keyword rules. Not ML, not validated |
| Explanation | Fixed templates. An optional external AI step needs `MEDITRIAGE_AI_API_KEY` **and** a consent tick. It has not been tested with a live key |

The XLM-R model needs the `xlm-roberta-base` tokenizer in the local Hugging Face cache (one online download on a new machine). Set `MEDITRIAGE_XLMR_CKPT` to use a weights file stored elsewhere.

## Tests
`python -m pytest tests/test_app_ui.py tests/test_response_enhancer.py tests/test_prototype_safety.py tests/test_hx_pilot.py tests/test_hx_gate4b.py -q`.
`python scripts/xlmr/verify_app_inference.py` checks that the app's XLM-R wrapper reproduces the stored experiment predictions.

## Limits
Trained on synthetic data; the models can under-triage; the keyword screen is not validated; Hindi and Hinglish templates are not native-reviewed. See [the root README](../README.md).
