# Prototype Guide (research demonstration mode)

**What it is:** a local Streamlit app that runs the *real* tokenizer and a *real* checkpoint on CPU and shows the inference mechanics.
**What it is not:** a trained triage classifier. The only checkpoint with this architecture is a step-0 export (`results/xlm_roberta_large/checkpoint.pt`, `global_step=0`): its heads are untrained. See `MODEL_RECOVERY_DECISION.md`.
The existing dashboards (`dashboard/`, `dashboard_web/`, `frontend/`) are untouched.

## Launch (offline, no API key needed)
```powershell
python -m streamlit run prototype/app.py --server.port 8791
```
Open http://localhost:8791 (first load ~30 s while the 1.1 GB checkpoint loads). Use the system Python (torch 2.4.1 + streamlit); `.venv` has no streamlit.
Port 8765 was in use by another application on this machine; pick any free port.

## Tabs
1. **Prediction**: department (13) and urgency (S1-S5) probabilities, top alternatives, inference time, not-a-medical-decision banner.
2. **Tokens & pipeline**: tokens, IDs, attention mask, tensor shapes, CLS norm, raw logits.
3. **Embeddings**: 39 added tokens with IDs, anchors, cosines, norms, report-token table, PCA of real rows.
4. **Model info**: architecture, vocab sizes, parameters, checkpoint epoch/step, load report.
5. **AI assist (optional)**: deterministic offline fallback always shown; external LLM paraphrase only if `MEDITRIAGE_AI_API_KEY` is set *and* the user ticks a consent box. It never changes the ML output, never emits a department/urgency, never overrides silently.
6. **Experiment**: ML-only vs ML+normalisation (below).
7. **Limitations**.

Example buttons (Hinglish, English, mixed, spelling variation, ambiguous) are **illustrative sentences written for the demo, not dataset rows**.

## Experiment (fixed protocol, `python prototype/normalization_experiment.py`)
Department task, TF-IDF+LogReg (balanced), `dataset_improved` fixed split, seed 42:

| Arm | Acc | Balanced acc | Macro-F1 | Macro-F1 EN | Macro-F1 Hinglish |
|---|---|---|---|---|---|
| ML only | 0.3516 | 0.2715 | 0.2482 | 0.5072 | 0.2014 |
| ML + normalisation | 0.3384 | 0.2621 | 0.2395 | 0.5078 | 0.1919 |
| AI workflow | not run | | | | |

Normalisation **did not help** (macro-F1 -0.0087). English text scores far higher than Hinglish (degradation 0.51 -> 0.20). No improvement is claimed for the AI workflow.

## CLI and inspection
```powershell
python scripts/pipeline_demo.py "Mera bhut dard ho raha hai aur bukhar bhi hai"
python scripts/inspect_embeddings.py --checkpoint results/xlm_roberta_large/checkpoint.pt
```
Sample output: `reports/final_delivery/pipeline_demo/example_hinglish.txt`.
