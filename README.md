# TriageSafe: Retrieval-Augmented ESI Prediction with Conformal Under-Triage Control Across Hospitals

> **Research prototype. Not a medical device. Not clinically validated.**

Most triage models are scored on accuracy. The dangerous error is **under-triage**: telling a critical patient
(ESI 1-2) they are less urgent. TriageSafe makes that error measurable and controllable, and asks the practical question
a deployment faces: **what happens at a different hospital, and how much local data helps?**

## What is in the box

| Part | What it does | Where |
|---|---|---|
| **Data** | MIMIC-IV-ED (418,084 stays, patient-grouped splits, triage-time features only) + MC-MED (Stanford, external site) | `scripts/build_mimic_iv_ed.py`, `scripts/ts_mcmed_shift.py` |
| **Retrieval-augmented model** | Multilingual sentence embeddings of the chief complaint; the ESI distribution of the k most similar past cases is a feature; the index can be extended with a new hospital's labels **without retraining** | `scripts/ts_retrieval.py` |
| **Safety layer** | Threshold on P(ESI 1-2) calibrated with Conformal Risk Control (finite-sample); compared with naive and baseline flaggers | `triagesafe/crc.py`, `scripts/ts_shift_final.py` |
| **Statistics** | Patient-grouped bootstrap 95% CIs, paired model comparison | `scripts/ts_bootstrap.py`, `scripts/ts_bootstrap_ret.py` |
| **Multilingual stress test** | Synthetic Hinglish/Hindi renderings (lexicon-based, partly circular, not native-reviewed) | `triagesafe/multilingual.py` |
| **Paper** | IEEE draft; every number is generated from result JSONs | `paper/`, `scripts/ts_make_tables.py` |
| **Review trail** | Gap analysis and simulated reviewer rounds | `docs/GAP_ANALYSIS.md`, `docs/REVIEW_ROUND*.md` |

## Headline results (sealed MIMIC test and MC-MED, bootstrap CIs in the paper)

| | MIMIC test | MC-MED (zero-shot) |
|---|---|---|
| Retrieval model: macro-F1 / QWK / critical AUROC | 0.545 / 0.665 / 0.873 | 0.350 / 0.448 / 0.782 |
| Gain from retrieval (critical AUROC, paired 95% CI) | +0.004 [0.003, 0.004] | +0.017 [0.015, 0.018] |

- A MIMIC-calibrated 5% miss threshold gives **6.3%** at MC-MED (critical share falls from 39% to 24%).
- With very few local labels the naive threshold misses far more than intended; the finite-sample correction fixes that at the cost of flagging almost everyone. They coincide for large calibration sets.
- At a matched 5% miss rate a random flagger flags 95% of patients, a vitals-only GBM 89%, the retrieval model 78%: useful, not magic.
- Label-free reweighting of the calibration set did not help (negative result). Index extension matches fine-tuning on the same local labels at 5,000 visits and beats it at 1,000.
- Macro-F1 stays near 0.55 on MIMIC: nurse-assigned ESI labels are noisy, and heavy tuning did not move it.

- **Third setting, NHAMCS** (CDC national ED survey 2019-2021, 25,072 adult visits, 442 hospital-year groups; label = ESI-like "immediacy", complaint = coded reason-for-visit title): critical AUROC of the retrieval model 0.749, embedding gain over TF-IDF +0.015 [0.010, 0.020] (hospital-grouped bootstrap); a MIMIC-calibrated 5% threshold misses 7.5% (TF-IDF model, overshoot) or 2.5% (retrieval model, conservative): threshold transfer is unreliable in both directions.

See the paper (main text plus `paper/supplement.tex`) for tables, limitations and the full protocol.

## Quick start

```bash
pip install -r requirements.txt            # torch, transformers, lightgbm, scikit-learn, pyarrow
# 1. frozen splits (needs your PhysioNet credentialed MIMIC-IV-ED zip)
python scripts/build_mimic_iv_ed.py
# 2. CPU baselines on full data (~10 min, 12 cores)
python scripts/ts_baselines.py
# 3. safety layer on any saved probabilities
python scripts/ts_conformal.py --probs fusion_lgbm_sqrtw
# 4. retrieval model (needs sentence-transformers; first run embeds ~150k strings on CPU)
FINAL=1 SEEDS=3 python scripts/ts_retrieval.py
# 4b. external site (needs your PhysioNet MC-MED visits.csv in data/mc_med/)
python scripts/ts_mcmed_shift.py && python scripts/ts_bootstrap_ret.py && python scripts/ts_shift_final.py
# 4c. third setting: NHAMCS (needs the CDC files in datasets/raw/nhamcs_ed and the CDC documentation PDFs in data/nhamcs_docs)
python scripts/ts_nhamcs_rfv.py && python scripts/ts_nhamcs_shift.py
# 5. GPU pod: preflight first, then run notebooks/pod_runner.ipynb
python scripts/ts_train.py --preflight
# 6. tables for the paper
python scripts/ts_make_tables.py --final   # use --final: default mode would overwrite sealed-test tables with validation ones
pytest tests/test_triagesafe.py
# 7. research demo app (React + three.js front end, FastAPI back end); artifacts stay local in data/dashboard
python dashboard/build_artifacts.py                      # trains the demo model once (~4 min), builds the 3-D map
cd frontend && npm install && npm run build && cd ..     # builds the React app (needs Node)
python -m uvicorn dashboard.api:app --host 127.0.0.1 --port 8000   # open http://127.0.0.1:8000
# (a basic Streamlit fallback is still available: python -m streamlit run dashboard/app.py --server.address localhost)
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
