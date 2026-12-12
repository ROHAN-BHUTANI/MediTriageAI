# Final Project Feature Inventory (12 December 2026)
| Feature | Status | Where | Evaluated in the paper? |
|---|---|---|---|
| HX synthetic dataset v1.0-v1.2, split S2 | implemented | `data/meditriageai_hx/`, `scripts/hx/` | yes (data description) |
| TF-IDF baseline | implemented, trained | `scripts/hx/exp_baselines_s2.py`, `prototype/hx_demo.py` | yes |
| XLM-R-base fine-tuning (exploratory) | implemented, one seed | `scripts/xlmr/`, `results/xlmr_base_hx_urgency/` | yes |
| Input validation, abstention (p<0.35), insufficient-information handling | implemented | `prototype/safety.py`, `hx_demo.py` | no (application) |
| Rule-based red-flag screen | implemented, not validated | `prototype/safety.py` | no |
| Streamlit research prototype (Track A) | implemented | `prototype/app.py` | no |
| XLM-R mechanics tabs (untrained step-0 checkpoint) | demonstration only | `prototype/engine.py` | no |
| FastAPI + React English ED app (Track B) | implemented, local artifacts only | `dashboard/`, `frontend/` | separate study |
| Optional AI paraphrase tab (older) | optional, off without key | `prototype/ai_layer.py` | no |
| **AI-assisted Response Explanation** (template, EN/HI/Hinglish; optional LLM restatement) | implemented; template mode tested, live LLM call not verified | `prototype/response_enhancer.py`, `tests/test_response_enhancer.py` | **no: UI feature, no performance claim** |
| Editable architecture diagrams (6) | done | `diagrams/` | no |
| Fine-tuned XLM-R inside any app | NOT implemented | - | - |
| Clinical / native-speaker validation, sealed test | NOT done | - | - |
