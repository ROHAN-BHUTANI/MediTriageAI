# TriageSafe — Safe, Multilingual Emergency Triage on MIMIC-IV-ED

> **Research prototype. Not a medical device. Not clinically validated.**

Most triage models are scored on accuracy. The dangerous error is **under-triage** — telling a
critical patient (ESI 1–2) they are less urgent. TriageSafe is a pipeline that makes that error
*measurable, controllable and auditable*.

## What is in the box

| Part | What it does | Where |
|---|---|---|
| **Foundation dataset** | 418,084 real ED stays (MIMIC-IV-ED v2.2), patient-grouped split, zero leakage, triage-time features only | `scripts/build_mimic_iv_ed.py`, `docs/MIMIC_IV_ED_*.md` |
| **Imbalance-aware model** | XLM-R + vitals MLP, logit-adjusted ordinal loss (S3 = 54 %, S5 = 0.26 %) | `triagesafe/model.py`, `scripts/ts_train.py` |
| **Safety layer (core idea)** | Ordinal-quantile rule + *Conformal Risk Control*: bounds the share of critical patients **not** flagged by a chosen α, finite-sample, distribution-free. Mondrian variant per arrival mode | `triagesafe/crc.py`, `scripts/ts_conformal.py` |
| **Multilingual stress test** | Same patients/labels rendered to Hinglish & Hindi, with **held-out vocabulary** | `triagesafe/multilingual.py` |
| **Fair audits** | Critical-miss rate by race / gender / arrival mode (race never used as a feature) | `scripts/ts_conformal.py` |
| **Paper** | LaTeX draft; every table is generated from result JSONs | `paper/` , `scripts/ts_make_tables.py` |

## Results so far (CPU, full data, validation-B — test set still sealed)

| Model | Macro-F1 | Balanced acc | Accuracy |
|---|---|---|---|
| Majority class | 0.140 | 0.200 | 0.539 |
| Vitals only (LightGBM) | 0.366 | 0.365 | 0.611 |
| Text only (TF-IDF + LR) | 0.400 | 0.368 | 0.668 |
| **Text + vitals (LightGBM, √-weights)** | **0.555** | **0.569** | **0.684** |

Safety layer on the best model (guarantee on critical patients, α = target miss rate):

| α | observed critical miss | patients flagged critical | flag precision |
|---|---|---|---|
| 0.10 | 0.088 | 60.9 % | 58.3 % |
| 0.05 | 0.044 | 72.5 % | 51.3 % |
| 0.02 | 0.017 | 83.5 % | 45.8 % |

The price of safety is visible: stricter α ⇒ more flagged patients. XLM-R results come from the GPU pod
(`notebooks/pod_runner.ipynb`) and fill `paper/tab_pod.tex`. See [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

## Quick start

```bash
pip install -r requirements.txt            # torch, transformers, lightgbm, scikit-learn, pyarrow
# 1. frozen splits (needs your PhysioNet credentialed MIMIC-IV-ED zip)
python scripts/build_mimic_iv_ed.py
# 2. CPU baselines on full data (~10 min, 12 cores)
python scripts/ts_baselines.py
# 3. safety layer on any saved probabilities
python scripts/ts_conformal.py --probs fusion_lgbm_sqrtw
# 4. multilingual CPU study
python scripts/ts_multilingual_local.py
# 5. GPU pod: preflight first, then run notebooks/pod_runner.ipynb
python scripts/ts_train.py --preflight
# 6. tables for the paper
python scripts/ts_make_tables.py
pytest tests/test_triagesafe.py
```

## Rules this repo follows

- **Sealed test set.** Test is scored once (`--final`), from probabilities saved during development.
- **No patient leakage.** Splits are grouped by `subject_id`; checked before every training run.
- **No post-triage features.** Disposition, diagnosis, medications, outtime are blocked by an assertion.
- **MIMIC data never leaves your machine/pod.** Data, parquet splits and per-patient probabilities are git-ignored;
  only aggregate JSON is tracked. Do not paste patient rows into chat tools or LLM APIs (PhysioNet DUA).
- **Honest scope.** Hindi/Hinglish numbers are a *synthetic* benchmark until a native speaker reviews
  the lexicon (`LEXICON_REVIEWED` flag) — and no real Hinglish ESI dataset exists publicly.

## Legacy code

Earlier phases (MTSamples regex labels, 13-dataset reconstruction, `meditriage/`, `src/`) are kept for history.
Their results used heuristic labels and are **superseded**; do not cite `docs/PAPER_RESULTS_DRAFT.md`.

## Citation / licence

See `CITATION.cff` and `LICENSE`. MIMIC-IV-ED is under the PhysioNet Credentialed Health Data License 1.5.0.
