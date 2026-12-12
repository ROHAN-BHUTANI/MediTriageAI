# Project Implementation Audit (final submission sprint, Phase 1)

Audit date 2026-12-12. Repo `MediTriageAI_Data_Engine`, branch `training-pipeline`, HEAD `f22047c`; most work is untracked. Evidence = files read or commands run this session; "not re-run" is stated where true. This is a research prototype, **not a medical device, not clinically validated**.

## 1. The repository is three lineages, not one product
| Lineage | What it is | Model status | User-facing app |
|---|---|---|---|
| **A. MediTriageAI (multilingual)** | XLM-R dual-head (13 departments + S1–S5) for Hinglish complaints; `src/`, `models/`, `meditriage/`, `prototype/` | Only checkpoint is an **untrained step-0 smoke export** (`results/xlm_roberta_large/checkpoint.pt`, epoch 0, global_step 0, 1.06 GB). Original report model is not recoverable (`reports/final_delivery/MODEL_RECOVERY_DECISION.md`). | Streamlit `prototype/app.py` |
| **B. TriageSafe** | English ED chief-complaint + vitals ESI model with conformal under-triage control; trained on credentialed MIMIC-IV-ED (+ MC-MED external); `triagesafe/`, `scripts/ts_*.py`, `dashboard/` | **Trained** LightGBM on TF-IDF + multilingual-MiniLM retrieval features; artifacts `data/dashboard/{model.txt,meta.pkl}` (gitignored, local only, derived from credentialed data) | FastAPI `dashboard/api.py` + React/three.js `frontend/` (built `frontend/dist`) |
| **C. MEDiTRIAGEAI-HX** | Synthetic multilingual (EN / Hindi / Romanized Hindi / Hinglish) triage-scenario dataset, taxonomy U1–U5 + 13 specialists, audits and split S2; `data/meditriageai_hx/`, `scripts/hx/` | No model trained on it | none (dataset + reports) |

Consequence: the only **meaningfully trained** model is B (English, adult ED, US data). The multilingual model (A) is untrained, and the multilingual dataset (C) has no model yet. Any end-to-end claim of a "trained multilingual triage model" would be false.

## 2. Technology stack (verified from manifests and imports)
Python 3.12 (system), PyTorch 2.x CPU, Hugging Face transformers 4.44, sentence-transformers 3.0.1, LightGBM, scikit-learn, pandas/pyarrow, SciPy; Streamlit 1.57 (prototype A); FastAPI 0.136 + uvicorn + pydantic (B); React 19, Vite, Tailwind 4, three.js, framer-motion (B front end; Node v24 present); pytest. No database. Persistence = local files (parquet/JSONL/pickle). No auth on the API.

## 3. Entry points and endpoints
- Streamlit: `prototype/app.py` → `prototype/engine.py` (real tokenizer with 39 injected tokens + real checkpoint on CPU), `prototype/ai_layer.py` (optional external LLM note, off without `MEDITRIAGE_AI_API_KEY`; deterministic fallback).
- FastAPI: `dashboard/api.py`. Verified live this session on port 8011: `GET /api/health` → `{"ok":true}`; `POST /api/predict` (text 1–200 chars, optional six vitals with range validation, arrival, gender, alpha 0.05/0.10) returned ESI probabilities, P(critical), conformal threshold, flag, neighbours, vitals flags, and Hinglish/Hindi re-renderings; empty text → **422**; `GET /api/search?q=` empty → **400**; `GET /api/map` (3-D embedding map aggregates); `/` serves the built React app (200). CORS allows only `localhost:5173`/`127.0.0.1:5173`.
- Hindi/Hinglish "language" outputs in B are **lexicon renderings of the English input** (`triagesafe/multilingual.py`, `LEXICON_REVIEWED=False`), not native text understanding; the encoder is multilingual MiniLM, which is not validated for Romanized Hindi/Hinglish.

## 4. Datasets and provenance
- MIMIC-IV-ED, MC-MED: credentialed PhysioNet data, local only, never uploaded; derived artifacts under `data/mimic_derived/`, `data/mm_mcmed/`, `data/dashboard/` are untracked/gitignored. (File-level counts: README states 418,084 MIMIC stays; MC-MED local file differs from the public release and the difference is **unexplained**, `reports/phase7g_manuscript_corrections/REMAINING_UNRESOLVED_ISSUES.md` #1.)
- Legacy MediTriageAI synthetic Hinglish data (regex-generated severity labels, ~96.1% one class; majority baseline 0.9559; 17,996-row file not on disk) – `reports/final_delivery/LABEL_QUALITY_AND_BASELINE_AUDIT.md`.
- MEDiTRIAGEAI-HX: v1.0 (367 scenarios, 86 concept families, 1,468 texts), v1.1 (+1 phrasing/family), v1.2 (+style counterfactuals; S2 split proposal). All AI-authored, labels deterministic from an authored lexicon; no native-speaker or clinician review; all partitions EXPOSED (`reports/dataset_rebuild/GATE4B_FINAL_DECISION.md`). Hashes of originals verified unchanged this session.

## 5. What works (evidence)
| Item | Evidence |
|---|---|
| Streamlit app mechanics (tokenizer, checkpoint load, two heads, empty/long/Devanagari input) | `tests/test_prototype_demo.py` – 6 passed this session (23 passed with HX tests) |
| FastAPI back end + conformal threshold + validation | live calls above |
| React app is built (`frontend/dist`) and served by FastAPI | `/` → 200 (rendering in a browser: Phase 2/8) |
| HX dataset tooling and tests | `tests/test_hx_pilot.py`, `tests/test_hx_gate4b.py` pass |
| TriageSafe published numbers (e.g. MIMIC macro-F1 0.545, critical AUROC 0.873) | in repo README/result JSONs and `reports/final_research_audit/02_*`; **not re-run this session** |

## 6. Broken, incomplete or risky
1. Prototype A outputs (department / S1–S5) come from **untrained heads**; near-uniform. Good for mechanics, meaningless as predictions.
2. No trained multilingual model exists; no experiments on HX data yet.
3. AI layer never run with a real key (by design; not claimed).
4. Report/implementation mismatches in legacy report: 10 vs 13 departments, 7 vs 39 tokens, 256-d head vs linear heads; 89.9%/88.0% unverified.
5. `frontend/` package is named `triagesafe-demo`; `.env.example` declares API user/password variables that `dashboard/api.py` does not use (no auth implemented).
6. Not a single product: A and B use different taxonomies (13 departments + S1–S5 vs ESI 1–5) and do not share code paths.
7. Several MIMIC-derived and manuscript items remain `[UNRESOLVED]` (see Phase 7G list); literature readiness was previously rated FAIL.

## 7. Exact commands (PowerShell, repo root, system Python)
```powershell
python -m streamlit run prototype/app.py --server.port 8791
```
```powershell
python -m uvicorn dashboard.api:app --host 127.0.0.1 --port 8000
```
```powershell
python scripts/pipeline_demo.py "Mera bhut dard ho raha hai aur bukhar bhi hai"
```
```powershell
python -m pytest tests/test_prototype_demo.py tests/test_hx_pilot.py tests/test_hx_gate4b.py -q
```
(Port 8765 belongs to another app on this machine; avoid it. `data/dashboard/` artifacts must exist locally; rebuild with `python dashboard/build_artifacts.py`, ~4 min, needs credentialed data.)

## 8. Security and privacy limitations
No authentication or HTTPS; API intended for localhost only; no input logging implemented, but not audited for server logs; credentialed data must never be uploaded, and the AI layer (external LLM) must only receive synthetic text and is off by default; no PII scrubbing; no rate limiting; pickled artifacts (`meta.pkl`) must only be loaded from trusted local builds; no clinical safety validation; the output can be misread as medical advice unless disclaimers are shown.

## 9. Decisions this audit implies
Present the project as an **audited research prototype and dataset-methodology study**: (i) multilingual dataset + audit (C) as the research contribution; (ii) Prototype A for pipeline mechanics (untrained); (iii) Prototype B as the one trained, quantitatively evaluated demo (English, with Hinglish/Hindi stress renderings). Phase 2 adds an explicitly labelled demonstration mode rather than altering any model claims.
