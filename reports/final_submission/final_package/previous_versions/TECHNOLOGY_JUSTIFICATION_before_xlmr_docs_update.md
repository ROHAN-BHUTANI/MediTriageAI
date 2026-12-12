# Technology Justification

Each choice is explained by what the repository shows. Where the original motivation was not recorded, this is stated rather than invented; "alternatives" are those that could reasonably have been used, not evidence of what was evaluated.

| Technology | Used for | Why it fits this project | Alternatives (not benchmarked here) |
|---|---|---|---|
| Python 3.12 | all pipelines | one language for data, ML and serving; the ML libraries below are Python-first | R, Julia |
| PyTorch + Hugging Face transformers | XLM-R dual-head model, tokenizer | XLM-R is a multilingual encoder with Hindi pre-training; HF gives tokenizer and checkpoint tooling | TensorFlow/Keras; Indic-specific encoders (`models/indic_bert.py`, `mbert.py` exist in the repo, not evaluated here) |
| Custom vocabulary injection (39 tokens) | domain/Hinglish terms | keeps frequent clinical Hinglish terms as single tokens; effect on accuracy **not demonstrated** | plain subword tokenisation |
| scikit-learn TF-IDF + logistic regression | HX baselines and the demo model | strong, cheap, reproducible baseline; required before any claim for a transformer; trains in seconds on CPU | linear SVM, naive Bayes, gradient boosting |
| sentence-transformers (multilingual MiniLM) | retrieval features in TriageSafe | small CPU-friendly multilingual sentence encoder; **not validated for Romanized Hindi/Hinglish** | LaBSE, multilingual-e5, IndicBERT embeddings |
| LightGBM | TriageSafe ESI model | tabular vitals + sparse text + retrieval features; fast on CPU | XGBoost, a neural fusion model |
| Conformal risk control | under-triage threshold | gives a finite-sample guarantee on the miss rate under exchangeability; transfer to other hospitals is shown to be unreliable in the repo's own results | fixed recall threshold, calibration only |
| Streamlit | Prototype A UI | fastest path to an inspectable demo of tokenizer → model → output; no front-end build needed | Gradio, Flask + HTML |
| FastAPI + pydantic + uvicorn | Prototype B API | typed validation (422 on bad input), automatic OpenAPI docs, async server | Flask, Django REST |
| React 19 + Vite + Tailwind + three.js | Prototype B UI | component UI and a 3-D complaint-embedding map for exposition | server-rendered templates, plain HTML (`dashboard_web/` also exists) |
| JSONL / CSV / parquet / joblib | data and artifacts | simple, diffable, no server; JSONL records carry provenance fields | SQLite/PostgreSQL (not used: no multi-user need, and no database was built) |
| pytest | tests | existing test culture (50+ files) | unittest |
| Rule-based red-flag screen | escalation messaging | transparent, instantly auditable, independent of a weak model; deliberately labelled non-ML | a validated triage instrument (not available/verified) |

## Notes
- **No database was implemented.** Adding one would not strengthen the research claim.
- **No cloud services** were used; compute was local CPU (plus earlier Kaggle GPU runs for TriageSafe, recorded in project memory, not part of this submission's reproducible commands).
- Choice of the TF-IDF baseline for the demo over the transformer is forced by evidence: the transformer checkpoint is untrained and no validated multilingual training run exists.
