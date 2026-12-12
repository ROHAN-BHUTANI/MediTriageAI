# Test and Reproducibility Report

## Existing suite (`.venv`, `pytest tests`, `--ignore=tests/builder --ignore=tests/test_canonical_pipeline.py`)
| Run | Result |
|---|---|
| Baseline (before changes) | 439 passed, 10 failed, 3 skipped (5m36s) |
| Final (after changes) | 439 passed, 10 failed, 3 skipped (8m11s) |
Identical failures both times, so no regression. Causes seen: `pyarrow`/parquet engine missing in `.venv` (builder tests: 5 collection errors; `test_phase4`, `test_reconstruction`), Gemini provider tests, checkpoint-lifecycle tests, one schema sampling test. They were not fixed (out of scope). Also `scratch/run_smoke_test.py` errors at collection for the same pyarrow reason.

## New prototype tests (system Python 3.12, torch 2.4.1 CPU)
`tests/test_prototype_demo.py`: **6 passed**. Covers tokenizer/added tokens, embedding dims (250,041x768), checkpoint load report, both heads + softmax sums, deterministic repeat inference, empty/long (truncated to 64)/Devanagari input, normaliser, missing API key, AI network failure, deterministic fallback.

## Manually exercised
- `scripts/pipeline_demo.py` ran; output saved in `pipeline_demo/`.
- Streamlit app launched on port 8791 and the Prediction, Embeddings and AI-assist tabs were read in the browser; Prediction values matched the CLI. Experiment/Model-info/Limitations tabs were not visually checked.
- `inspect_embeddings.py` run on two checkpoints. The deck was generated but not rendered visually.
- Not tested: AI layer with a real key; GPU; non-CPU; Python 3.12 `.venv` for the app (no streamlit there).

## Reproducibility
Seeds: 42 (audit, baselines). Commands in `DEMO_README.md`. Protected originals (datasets, two checkpoints, submitted PDF) re-hashed after all work: unchanged.
