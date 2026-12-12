# System Architecture (as implemented)

Research prototype; not a medical device. Only components that exist in the repository are shown. **There is no database, message queue, cloud deployment, container or authentication layer.** Persistence is local files.

## 1. Component map
```
                 ┌──────────────────────── Prototype A (Streamlit, localhost:8791) ────────────────────────┐
 user (browser) ─┤ prototype/app.py                                                                        │
                 │   ├─ prototype/safety.py     validation · script detection · RULE-BASED red-flag screen   │
                 │   ├─ prototype/hx_demo.py ── prototype/artifacts/hx_tfidf_baseline.joblib (TF-IDF + LR)   │
                 │   │        trained by scripts/hx/exp_baselines_s2.py on HX v1.2, S2-train (synthetic)     │
                 │   ├─ prototype/engine.py ─── src/model.py (XLM-R + 2 linear heads) + results/xlm_roberta_ │
                 │   │        large/checkpoint.pt  (UNTRAINED step-0 export; src/vocab_injection.py: 39 tok.) │
                 │   └─ prototype/ai_layer.py   optional external LLM note (off by default; fallback offline)│
                 └──────────────────────────────────────────────────────────────────────────────────────────┘

                 ┌──────────────── Prototype B (FastAPI + React, localhost:8000) ──────────────────────────┐
 user (browser) ─┤ frontend/ (React 19, Vite, Tailwind, three.js) ──HTTP/JSON──► dashboard/api.py (FastAPI) │
                 │                                                    └► dashboard/core.py                  │
                 │   sentence-transformers MiniLM encoder ─► kNN retrieval features + TF-IDF + vitals       │
                 │   ─► LightGBM booster (data/dashboard/model.txt) ─► ESI probs, P(critical), conformal λ   │
                 │   triagesafe/multilingual.py: Hinglish/Hindi lexicon re-rendering of the English input   │
                 └──────────────────────────────────────────────────────────────────────────────────────────┘

 Research pipeline (offline):  scripts/hx/*  →  data/meditriageai_hx/ (v1.0 → v1.1 → v1.2, S2 map, worksheet)
                               → audits (reports/dataset_rebuild/) → baselines (reports/final_submission/experiments/)
```

## 2. Frontend → backend request flow
**Prototype A (single process).** Streamlit re-runs `app.py` on each interaction; there is no separate API. Flow: text box → `safety.validate` → `safety.detect_language` → `safety.red_flags` (banner) → [optional normalisation] → `hx_demo.HXBaseline.predict` (tab 1) and `Engine.run` (tabs 2–5).
**Prototype B (client/server).** Browser loads the built SPA from `/` (FastAPI static mount) → `POST /api/predict` JSON → pydantic validation (422 on bad input) → `core.predict` → JSON response (probabilities, threshold, flag, neighbours, vitals flags, language renderings). `GET /api/search`, `/api/map`, `/api/health` support the map and status.

## 3. Data preprocessing flow
- Prototype A baseline: raw text → no preprocessing beyond sklearn TF-IDF (word 1–2-gram, lowercase, min_df 2). Optional spelling normalisation applies only to the transformer tabs.
- Transformer: tokenizer `xlm-roberta-base` + 39 injected domain tokens, max length 64, truncation flagged in UI.
- Prototype B: lowercase → MiniLM embedding (normalised) → k=30 neighbour ESI distribution; TF-IDF; six vitals with range-gating to NaN; arrival mode; sex.

## 4. Model inference flow
Baseline: TF-IDF vector → logistic regression probabilities (urgency 7 classes, specialist 14) → top-1; abstain if p < 0.35. Transformer: tokens → XLM-R encoder → [CLS] → dropout → two linear heads (13 departments, S1–S5) → softmax (untrained). ESI model: feature stack → LightGBM → P(ESI 1–2) compared with a conformal-risk-control threshold λ calibrated offline (α = 0.05 / 0.10).

## 5. Dataset-to-training workflow
`scripts/hx/generate_pilot.py` (seeded; authored lexicon) → `build_v1_1.py` (+phrasing C) → `build_v1_2.py` (+style counterfactuals, surface variants) → `build_splits_s2.py` (family-level split) → `exp_baselines_s2.py` (train on S2 train; report dev/eval; save demo model). Original files are hash-checked and never overwritten. No transformer training on HX has been run.

## 6. Error-handling flow
Empty/too-long/non-letter text → warning, no inference (A). Text under 3 words → "insufficient information" (A). Missing transformer checkpoint → transformer tabs disabled, baseline continues (A). Missing baseline artifact → instruction to rebuild (A). Bad API body → HTTP 422; empty search → 400 (B). External AI layer failure → deterministic fallback (A). No retries, timeouts or circuit breakers are implemented.

## 7. Security and privacy considerations
Servers bind to localhost; CORS is limited to the dev origins; no auth/HTTPS; no input persistence implemented; synthetic/illustrative inputs only; credentialed MIMIC/MC-MED data and derived artifacts stay local (gitignored) and are never uploaded; the optional AI layer is opt-in and sends text to an external API, so it must only receive synthetic text; pickle/joblib artifacts must come from trusted local builds; all outputs carry non-clinical disclaimers; the red-flag screen is rule-based, small and unvalidated.

## 8. Not present (do not claim)
Database; user accounts; audit logging; cloud hosting; CI/CD; model monitoring; clinical integration; mobile app; speech input (a `Voice.jsx` component exists in the React app and was not validated here).

## 6. Research experiment outside the applications (added 2026-12-12)
`scripts/xlmr/train_xlmr.py` and `eval_xlmr.py` fine-tune `xlm-roberta-base` (+ `XLMRobertaForSequenceClassification`, 7 outputs) on HX v1.2 / split S2 and write to `results/xlmr_base_hx_urgency/` (checkpoint, config, manifest, metrics, predictions). No application module imports or loads this checkpoint (verified by searching all `*.py`). Streamlit's `prototype/engine.py` still loads `results/xlm_roberta_large/checkpoint.pt`, the untrained step-0 export. Integrating the research checkpoint would require new code and tests; it was deliberately not done.

## Response explanation layer (added 12 December 2026)
`prototype/response_enhancer.py` sits after the classifier and the red-flag screen and before the Streamlit output. Inputs: complaint text, detected script, red-flag list, HX baseline urgency label/score/abstention, validity and too-short status. It copies the label, abstention, red-flag list and emergency note into a locked block, then builds five sections with a deterministic template generator (English/Hindi/Hinglish; not an LLM). An optional external LLM (env `MEDITRIAGE_AI_API_KEY`, user consent) may add one validated restatement line to section 1 only; sections 2-5 are never produced by an LLM. Any failure (no key, no network, provider error, rejected output, template error) leaves the deterministic response. Diagram: `final_package/diagrams/RESPONSE_ENHANCEMENT_ARCHITECTURE.png`. It changes no prediction and is outside the evaluated ML experiments.

## Diagrams (current)
Editable draw.io sources with PNG previews are in `final_package/diagrams/`; the list and purpose of each is in `final_package/diagrams/DIAGRAM_INVENTORY.md`.
- `OVERALL_SYSTEM_ARCHITECTURE`: both tracks and the separate XLM-R experiment (its checkpoint is saved but not loaded by any app).
- `STREAMLIT_PROTOTYPE_ARCHITECTURE`: Track A. `FASTAPI_REACT_ARCHITECTURE`: Track B.
- `DATA_PREPARATION_WORKFLOW`, `TFIDF_XLMR_EXPERIMENT_WORKFLOW`: data and experiments.
- `RESPONSE_ENHANCEMENT_ARCHITECTURE`, `REQUEST_TO_RESPONSE_WORKFLOW`: the response explanation layer and the request-to-response path.
- `ORIGINAL_PROPOSED_ARCHITECTURE` is the **original proposal** (historical, not the built system). `XLMR_TRAINING_PIPELINE` and `MEDITRIAGEAI_HX_ACTUAL_ARCHITECTURE` are earlier views kept for reference.
