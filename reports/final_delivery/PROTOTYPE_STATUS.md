# Prototype Status

| Component | Status | Evidence |
|---|---|---|
| Real tokenizer + 39 custom tokens | Working | `tests/test_prototype_demo.py` (6 passed) |
| Real checkpoint load (CPU) | Working; checkpoint is **untrained (step 0)** | load report: no missing keys; unexpected = unused pooler |
| Single/empty/long/Devanagari input | Working | tests |
| Both heads (13 + 5), softmax | Working, outputs not meaningful | CLI + app |
| Streamlit app launched and exercised | Prediction, Embeddings, AI-assist tabs read in the browser; values matched the CLI (CARDIO_PULM 0.123, S2 0.267) | session |
| AI layer, missing key / failure | Falls back to deterministic annotation | tests |
| AI layer with a real key | **Not exercised** (no key; no data sent externally) | - |
| Meaningful classifier | **No.** Not trained: audit says labels do not justify it | `LABEL_QUALITY_AND_BASELINE_AUDIT.md` |
| Real vs illustrative | Model outputs are real forward passes; example sentences are illustrative | UI labels |
| Remaining recovery work | Obtain DGX checkpoints / 17,996-row file | `MODEL_RECOVERY_DECISION.md` |
