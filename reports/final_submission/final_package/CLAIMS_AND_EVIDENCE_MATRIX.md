# Claims and Evidence Matrix (2026-12-12)

Paths are relative to the repository root. "Verified" means I read the artifact or recomputed the number in this session or an earlier audited session of this project. Nothing here was taken from memory alone.

## A. Track A (Streamlit, HX)
| # | Claim | Evidence | Status |
|---|---|---|---|
| A1 | Streamlit prototype with tabs Research demo, Prediction, Tokens & pipeline, Embeddings, Model info, AI assist, Experiment, Limitations | `prototype/app.py`; run through Streamlit AppTest (`FINAL_DEMO_READINESS.md`) | Verified |
| A2 | Input validation: empty, digits-only, >500 chars, <3 words | `prototype/safety.py`; `tests/test_prototype_safety.py` (10 tests) | Verified |
| A3 | Red-flag screen is rule-based regex, unvalidated | `prototype/safety.py`; no measured sensitivity anywhere in the repo | Verified |
| A4 | TF-IDF word 1–2-gram + LR is the only trained HX model in the app; abstains at p<0.35 | `prototype/hx_demo.py`, `prototype/artifacts/hx_tfidf_baseline.joblib`, `scripts/hx/exp_baselines_s2.py` | Verified |
| A5 | Streamlit XLM-R tabs use an untrained step-0 checkpoint | `prototype/engine.py:21` (`CKPT = results/xlm_roberta_large/checkpoint.pt`); checkpoint metadata epoch 0, global_step 0, backbone xlm-roberta-base | Verified |
| A6 | The new fine-tuned checkpoint is NOT loaded by any app | `grep xlmr_base_hx_urgency` over all `*.py`: matches only under `scripts/xlmr/` | Verified 2026-12-12 |
| A7 | 33 tests pass | `pytest tests/test_prototype_demo.py tests/test_prototype_safety.py tests/test_hx_pilot.py tests/test_hx_gate4b.py` | Verified (closure stage) |

## B. Track B (FastAPI + React)
| # | Claim | Evidence | Status |
|---|---|---|---|
| B1 | Separate English ED model; LightGBM + MiniLM retrieval + TF-IDF + vitals; conformal threshold | `dashboard/api.py`, `dashboard/core.py`, `data/dashboard/{model.txt,meta.pkl}` (git-ignored) | Verified (earlier audit) |
| B2 | Hindi/Hinglish text is a lexicon re-rendering of the English input | `dashboard/api.py:90` (loop over "hinglish","hindi"), `triagesafe/multilingual.py`, `dashboard/app.py:140–147` (caption says lexicon rendering) | Verified |
| B3 | Local credentialed data stays local | `.gitignore`, `docs/dataset_governance.md` | Verified; policy statement |

## C. Dataset
| # | Claim | Evidence | Status |
|---|---|---|---|
| C1 | 367 scenarios, 86 families, 1,468 original texts | `data/meditriageai_hx/pilot_v1_2_style_balanced.jsonl` (367 rows read), `reports/final_submission/DATASET_AND_METHODOLOGY.md` | Verified (rows); other counts from audit docs |
| C2 | Scenario counts U1 40, U2 76, U3 88, U4 71, U5 60, INSUFF 24, OOS 8 | `DATASET_AND_METHODOLOGY.md` l.12 | Documented in audit; not recomputed in this session |
| C3 | S2: 2,532/956/1,404 documents; 45/16/25 families | recomputed from `scripts/hx/exp_baselines_s2.load()` this session | Verified |
| C4 | Class support train/dev/eval (dev has no INSUFF/OOS) | same recomputation | Verified |
| C5 | Shortcut statistics (85%, 43.6%, V 0.607→0.177, structure-only 0.404/0.315/0.359) | `reports/dataset_rebuild/GATE4B_*.md`, `scripts/hx/gate4_analysis.py`, `gate4b_style_audit.py` | Verified in earlier gates; not recomputed now |
| C6 | Labels lexicon-derived; no clinician or native-speaker review | `DATASET_AND_METHODOLOGY.md`, `GATE4B_LANGUAGE_REVIEW_PROTOCOL.md` (protocol only, not executed) | Verified |
| C7 | All partitions exposed, no sealed test | `RESEARCH_LIMITATIONS.md` §9, Phase 7F/7G audits | Verified |

## D. TF-IDF baseline
| # | Claim | Evidence | Status |
|---|---|---|---|
| D1 | Word macro-F1 0.489 dev / 0.537 eval; char 0.455 / 0.572; majority 0.096/0.054; structure 0.264/0.282; permuted 0.158/0.120 | `reports/final_submission/experiments/results.json` | Verified; word values re-reproduced this session by `eval_xlmr.py` |
| D2 | Under-triage word 0.279/0.357, severe 0.151/0.155; char 0.140/0.284 | `results.json`; `metrics_{dev,eval}.json` (word) | Verified |
| D3 | Bootstrap CIs for TF-IDF differ slightly between `results.json` ([0.339,0.590]/[0.417,0.630]) and `metrics_*.json` ([0.333,0.599]/[0.415,0.609]) | different random states for 300 resamples | **Discrepancy noted** and stated in the paper (§11) |

## E. XLM-R experiment
| # | Claim | Evidence | Status |
|---|---|---|---|
| E1 | Backbone `xlm-roberta-base`, pretrained then fine-tuned | `results/xlmr_base_hx_urgency/config.json` (`model`), script `scripts/xlmr/train_xlmr.py` (`from_pretrained(MODEL)`) | Verified |
| E2 | Embeddings frozen; 85,650,439 trainable of 278,049,031 | `config.json` (`freeze_embeddings 1`, `trainable_params`, `total_params`) | Verified |
| E3 | CPU only, torch 2.4.1+cpu, transformers 4.44.2 | `config.json` (`device cpu`, `versions`); `torch.cuda.is_available()==False` | Verified |
| E4 | 3 epochs, lr 2e-5, bs 16, maxlen 64, seed 20261214, balanced weighted CE; 0 truncated | `config.json` | Verified |
| E5 | Selected epoch 3, dev macro-F1 0.5255; epochs 0.426/0.499/0.525 | `selected.json`, `train_log.json` | Verified |
| E6 | Train on S2 train only; selection on dev; eval scored once | `train_xlmr.py` (never loads eval), `eval_xlmr.py` (refuses if `metrics_eval.json` exists), file timestamps | Verified by code reading |
| E7 | Duplicate training process incident | observed on `Get-CimInstance` (two `train_xlmr.py` processes started 13:32:07 and 13:32:42); later PID 28496 stopped; PID 3636 finished | Verified (observed live); log carries interleaved step counts |
| E8 | Manifest with dataset, split and checkpoint SHA-256 | `results/xlmr_base_hx_urgency/manifest.json` | Verified |
| E9 | XLM-R and TF-IDF compared on identical records and labels | element-wise check of `predictions_{dev,eval}_*.json`: 956/956 and 1,404/1,404 identical (sid, language, kind, true label) | Verified this session |
| E10 | Dev 0.525 [0.366,0.647] vs 0.489 [0.333,0.599]; eval 0.625 [0.508,0.706] vs 0.537 [0.415,0.609] | `metrics_{dev,eval}.json` | Verified |
| E11 | Under-triage XLM-R 0.215/0.300; severe 0.023/0.098 | `metrics_*.json` | Verified |
| E12 | 66 of 160 INSUFF eval docs predicted U1 | recounted from `predictions_eval_xlmr_base_finetuned.json`: INSUFF 80, U1 66, U2 8, U3 3, OOS 2, U5 1 | Verified |
| E13 | The 66 come from 3 families; 40 are style-counterfactual, mostly third-person wording | recounted: vague_3 30, vague_5 24, vague_4 12; kinds style_cf 40, phrasingC 10, surface 10, original 6; example texts read | Verified (counts). **Interpretation (observer-wording shortcut) is a hypothesis; no ablation run** |
| E14 | TF-IDF: INSUFF→INSUFF 84, →U1 15 | `predictions_eval_tfidf_word.json` | Verified |
| E15 | Per-language eval macro-F1 | `metrics_eval.json` | Verified |
| E16 | Eval gain is partly INSUFF/OOS; U1–U5-only 0.572 vs 0.521 | `metrics_eval.json` (`U1_U5_only_rows_macro_f1`), per-class recall | Verified |
| E17 | Old checkpoint untouched | hash inventory (`ORIGINAL_INVENTORY_AND_HASHES.md`), no code writes to `results/xlm_roberta_large/` | Verified |
| E18 | H1 not implemented | no H1 code run; none in `scripts/xlmr/` | Verified |
| E19 | Single seed; no variance estimate; one configuration | `train_xlmr.py` (one `--seed`), no sweep | Verified |

## F. Items that remain unverified
- ref 10 (NHSRC guideline) year/edition; ACEM G24 version; ESI co-authors (`FINAL_LITERATURE_REVIEW_AUDIT.md`).
- C2/C5 were verified in earlier gates and not recomputed in this stage.
- A clean single-launch re-run of the XLM-R training was not done.
