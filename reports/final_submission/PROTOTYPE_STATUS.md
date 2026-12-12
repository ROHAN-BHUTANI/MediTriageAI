# Prototype Status (final submission)

Legend: IMPLEMENTED / PARTIALLY IMPLEMENTED / DEMONSTRATION ONLY / NOT IMPLEMENTED. Verified this session unless stated. Nothing here is clinically validated.

## A. Streamlit research demo (`prototype/app.py`, port 8791, bound to localhost)
| Feature | Status | Notes / evidence |
|---|---|---|
| Complaint text input (EN / Hindi / Romanized Hindi / Hinglish) | IMPLEMENTED | browser test: Hinglish, English, Devanagari inputs |
| Language selector | PARTIALLY IMPLEMENTED | choice is informational + mismatch warning only; script detection cannot separate English / Romanized / Hinglish (disclosed in UI); the model does not use the selection |
| Input validation (empty, non-letter, >500 chars, <3 words) | IMPLEMENTED | `prototype/safety.py`; `tests/test_prototype_safety.py` 10 passed |
| Complaint preprocessing | IMPLEMENTED | optional deterministic spelling normalisation (repo table); tokenizer view with 39 injected tokens |
| Emergency escalation messaging | IMPLEMENTED (rule-based) | red-flag keyword screen (breathing, unresponsive, seizure, chest pain, heavy bleeding, stroke signs, self-harm/poison, allergy/snakebite/burn) + persistent "contact emergency services (India: 112)" text. NOT ML, small, not validated; absence of a match is explicitly stated as not meaning safe |
| Urgency + specialist output (research demo tab) | DEMONSTRATION ONLY | real TF-IDF+LR trained on synthetic HX S2-train families (`scripts/hx/exp_baselines_s2.py`); weak (eval urgency macro-F1 ≈ 0.54; specialist ≈ 0.17); can under-triage (≈28–36% of urgent synthetic docs). Warning shown when the red-flag screen and the model disagree |
| Uncertainty / abstention | IMPLEMENTED (heuristic) | abstains if top p < 0.35 (untuned a-priori threshold) |
| Insufficient-information handling | IMPLEMENTED | <3 words → no prediction; the baseline also has an INSUFF/OOS class (trained on synthetic vague/OOS texts) |
| XLM-R transformer inference (Prediction/Tokens/Embeddings/Model-info tabs) | DEMONSTRATION ONLY | real forward pass, **untrained step-0 checkpoint**; outputs carry no meaning; UI says so; app degrades gracefully if checkpoint missing |
| Optional external AI layer | DEMONSTRATION ONLY | off without `MEDITRIAGE_AI_API_KEY`; never run with a real key; deterministic offline fallback |
| ML-only vs normalisation experiment tab | IMPLEMENTED (legacy result) | normalisation slightly lowered macro-F1 (0.2482→0.2395) on legacy data |
| Loading / error states | PARTIALLY IMPLEMENTED | Streamlit spinner on model load, validation warnings, checkpoint-missing fallback; no timeout/retry logic |
| Accounts, history, persistence | NOT IMPLEMENTED | none by design (no data stored) |

## B. TriageSafe FastAPI + React demo (`dashboard/api.py`, `frontend/`)
| Feature | Status | Notes |
|---|---|---|
| English complaint + vitals → ESI probabilities, P(critical), conformal flag | IMPLEMENTED | trained LightGBM; live API calls this session (200 / 422 / 400) |
| Hinglish/Hindi re-rendering stress test | DEMONSTRATION ONLY | lexicon rendering of the English input, not native-language understanding; lexicon unreviewed |
| 3-D embedding map, neighbour search | IMPLEMENTED | `/api/map`, `/api/search` (aggregates; local artifacts from credentialed data stay local) |
| React UI | PARTIALLY IMPLEMENTED | built `frontend/dist` served at `/`; visual check recorded in FINAL_API_RUNTIME_VERIFICATION.md in final_package |
| Auth, HTTPS, logging policy, rate limits | NOT IMPLEMENTED | localhost-only use |
| Clinical validation / deployment | NOT IMPLEMENTED | not claimed |

## C. Dataset and research tooling
| Feature | Status |
|---|---|
| HX v1.0/v1.1/v1.2 datasets, validator, audits, split S2, language worksheet | IMPLEMENTED (research artefacts; AI-authored, unvalidated) |
| Transformer / H1 training on HX | NOT IMPLEMENTED (blocked by Gate 4B decision) |
| Native-speaker and clinician review | NOT IMPLEMENTED |

## D. Honest summary
- The only part that shows a **meaningful, measured** classifier on the multilingual dataset is the small TF-IDF baseline (synthetic data, exposed partitions).
- The transformer is real code with an untrained checkpoint.
- No prediction is fabricated; no rule-based output is presented as ML (the red-flag screen is labelled rule-based and shown separately).
