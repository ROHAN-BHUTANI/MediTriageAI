# MIMIC-IV-ED "sealed" test partition: exposure audit

Scope: `data/mimic_iv_ed/splits/test.parquet` (built by `scripts/build_mimic_iv_ed.py`, files dated 2026-09-01 12:42). Read-only audit of code, logs and result JSON on branch `training-pipeline`. No row-level data was opened or printed; only code, aggregate JSON/markdown and file metadata were read. Labels: VERIFIED = seen in code/results/metadata in this audit; UNKNOWN = not provable from the repository.

Method limits: grep of `*.py/*.ipynb/*.sh/*.yaml` across the repo (scripts/, triagesafe/, src/, meditriage/, experiments/, notebooks/, reports/, tests/, analysis/), plus review of every `scripts/ts_*.py`, `scripts/mm*`, `scripts/v62*`, `reports/*/verify*.py`, result JSON keys and paper `.tex`. Kaggle/Colab console logs are NOT in the repo.

## 1. Summary verdict

**The partition is NOT pristine / untouched.** It is a *pre-specified, report-only* hold-out that has been scored many times by many models.

- VERIFIED: test labels were used to compute metrics for at least 14 distinct fitted models/variants (5 TF-IDF/LightGBM baselines, 7 XLM-R runs, GBM v2, retrieval models A and C), plus conformal (CRC) operating points on XLM-R probabilities, bootstrap CIs, a figure, and a manuscript audit (section 3).
- VERIFIED: in all code paths found, hyperparameters, tau (logit adjustment), early stopping, CRC lambda and retrieval settings are fitted on train / VAL-A / VAL-B only. Alpha grid is a fixed constant (`scripts/ts_conformal.py:25`, `ALPHAS = [0.01, 0.02, 0.05, 0.10]`). I found NO code path that selects a model, threshold, alpha, variant, or feature using test labels.
- UNKNOWN (cannot be excluded): indirect influence. The baseline test numbers were visible from 2026-11-28 ~20:35, and the tuned GBM v2, history probe, retrieval study and all later work were designed after that. Whether those design choices were affected by seeing test numbers is not provable from files.
- Test labels were also read, in aggregate, by every `ts_train.py` run (class-presence assertion, `scripts/ts_train.py:80-81`) and by the builder (class counts). These are not decisions.
- The v6.0/v6.1/v6.2 ALC-FS work (`scripts/ts_alc_fs*.py`, `scripts/v62*`) never touched the MIMIC test partition (section 4). Its "test"/"dev" labels are NHAMCS cluster halves and Yale within-site partitions.
- The age-free MC-MED to MIMIC experiment (`scripts/mm_agefree/*`) never touched `test.parquet` (section 5).
- Train/val/test are patient-disjoint (section 6).

What it can still honestly be used for:
1. As the single-use reported held-out set for the already-reported TriageSafe models, described as "pre-specified held-out test, scored once per final model, with disclosed multi-model exposure". Not as "untouched".
2. As a secondary/confirmatory-with-disclosure set for any new model, only if every use is logged and no choice is made from it. Any new comparison made against it is a further look and must be counted.
3. Label-free uses (distribution shift on features, text statistics) are unaffected.
It should NOT be used as a clean final test for new method development (e.g. OALD), nor to select among new variants.

## 2. Verification of the project-memory claim "XLM-R test scored once (final)"

Verdict: **partly supported, but wording is misleading. Do not repeat it unqualified.**

- VERIFIED: design intent. `scripts/ts_train.py:6` and `:225-250`: test metrics are computed only with `--final`; an "unseal" path (`:118-134`) rescoring saved probabilities exists, so rescoring was possible by design.
- VERIFIED: seven XLM-R runs have test metrics, not one: `fusion_la_full` (6 language conditions), `sub_fusion_la`, `sub_fusion_s43`, `sub_fusion_s44`, `sub_no_langaug`, `sub_plain_ce`, `sub_text_only` (2 conditions each), in `results/triagesafe/*/metrics_final.json`. So the partition was scored by 7 XLM-R runs plus 2 CRC passes (english, mixed) on the full model.
- VERIFIED: in every `ts_train.py` run, test probabilities for the requested conditions are computed and saved even without `--final` (`:244-248`); labels are used for metrics only under `--final`.
- UNKNOWN: whether each run was scored exactly once. Runs executed on Kaggle (2026-11-28); console logs are not in the repo, results were transcribed from screenshots and ingested with `scripts/gpu_ingest.py` (CRC-checked lines). XLM-R test probability files are not stored locally (only 1 KB `metrics_final.json` per run), so the numbers cannot be recomputed locally.
- VERIFIED: the earlier Colab results were val-B only and the file says "TEST split was never scored" (`results/triagesafe/colab/transcribed_partial_results.json`). That sentence refers to the lost Colab runs, not the Kaggle runs.
- No evidence that any XLM-R run was selected using test: all 7 runs are reported, none dropped (VERIFIED from `report_kaggle_*.txt`).
- `results/xlm_roberta_large/` (2026-08-05, `n_test_rows: 800`) is an older, different pipeline. It predates the MIMIC split build (2026-09-01) so it cannot have used this partition (VERIFIED by dates).

## 3. Exposure table

Dates are file mtimes unless noted. CAUTION (VERIFIED): many files share a bulk mtime of 2026-11-28 20:50 (`baselines_final.json`, all `metrics_final.json`, `ts_train.py`, `ts_conformal.py`, notebook, `conformal_*_final.json`) which is two minutes after commit 11893de (20:48:45); this looks like a bulk touch/checkout, so the `.npy` mtimes and logs are better run-time evidence than the JSON mtimes.

| # | Artifact | Script (file:line) | Purpose | Test labels influenced decisions? | Date |
|---|---|---|---|---|---|
| 1 | `results/triagesafe/baselines_dev*.json`, `baselines_dev_quick.json` | `scripts/ts_baselines.py:53,102` (no `--final`) | Dev baselines. Test probs saved, test metrics NOT computed (no `test_*` keys in JSON, VERIFIED) | N (labels not used; probs saved only) | 2026-11-27 22:49, 23:05 |
| 2 | `baselines_final.json`, `baselines_final.log`, `probs_*_test.npy`, `SUMMARY_final.md`, `paper/tab_baselines.tex` | `scripts/ts_baselines.py:77-79` (`--final`) | Test metrics for majority, TF-IDF LR, vitals LGBM, fusion LGBM, fusion LGBM sqrt-w, each argmax and logit-adjusted. tau tuned on VAL-A (`:34-41,74`) | N (tau/early stop on VAL-A only) | npy 2026-11-28 20:22-20:35; JSON 20:50 |
| 3 | `fusion_la_full/`, `sub_*/metrics_final.json`, `paper/tab_pod.tex` | `scripts/ts_train.py:244-250` (Kaggle, via `notebooks/pod_runner.ipynb`), `scripts/gpu_ingest.py:36-50` | 7 XLM-R runs, test macro-F1 (+ full metrics for `fusion_la_full` english) | N found; run count per model UNKNOWN (Kaggle logs absent) | 2026-11-28 (ingest 20:50) |
| 4 | `conformal_fusion_la_full_probs_{english,mixed}_final.json`, `paper/tab_crc_*`, `tab_cov_*` | `scripts/ts_conformal.py:41-55` (`--final`) | CRC operating points; lambda calibrated on VAL-B, applied to test | N (lambda on VAL-B; alpha grid fixed) | 2026-11-28 (Kaggle; ingest 20:50) |
| 5 | `conformal_fusion_lgbm_sqrtw_dev.json`, `tab_*_fusion_lgbm_sqrtw.tex` | `scripts/ts_conformal.py` (dev) | VAL-B only (`:51`) | N | 2026-11-28 11:14 |
| 6 | `gbm_v2_dev.json` | `scripts/ts_gbm_v2.py` (no `--final`, `:45,57`) | Tuned GBM v2 on VAL-B only; `Fte` not even built | N | 2026-11-28 21:38 |
| 7 | `gbm_v2_final.json`, `probs_gbm_v2_test.npy` | `scripts/ts_gbm_v2.py:58-72` (`--final`) | Test metrics for GBM v2 (3-seed bag) | N for selection; **v2 was designed after test baselines were visible (see 8)** | 2026-11-29 00:10 |
| 8 | (design decision, no artifact) | n/a | Decision to build "tuned GBM v2"/history probe after viewing baselines test numbers (20:35-20:50) | **UNKNOWN** (v2 hyperparameters and history features were evaluated on VAL-B: `gbm_v2_dev.json` 21:38, `history_probe.json` 21:23; motivation not recorded) | 2026-11-28 evening |
| 9 | `bootstrap_ci.json`, `paper/tab_ci.tex` | `scripts/ts_bootstrap.py:95-103` | Patient-grouped bootstrap on test probs of GBM v2 vs v1; lambda from VAL-B (`:97-98`, docstring `:3` "no test peeking") | N | 2026-11-29 00:36 |
| 10 | `retrieval_dev.json` | `scripts/ts_retrieval.py` (env `FINAL` unset, test not loaded `:109-110`) | Dev study of A, B, C on VAL-B / MC-MED | N. This is the stage where "C is the proposed model" was decided (VAL-B), dated BEFORE the final run | 2026-11-29 00:49 |
| 11 | `retrieval_final.json`, `probs_ret_{A,C}_test.npy`, `paper/tab_ret_indomain.tex` | `scripts/ts_retrieval.py:40,109-110,176-194` (`FINAL=1`; B dropped at `:169-170`) | Test metrics for models A and C | N (B dropped, but based on dev; `retrieval_dev.json` precedes) | npy 2026-11-29 10:12, 10:17; JSON 10:57 |
| 12 | smoke run of `ts_retrieval.py` (no artifact; "writes nothing", `:111,253-254`) | `scripts/ts_retrieval.py:106-125` | Throwaway subsample models scored once on the full test split (disclosed in `paper/triagesafe.tex:39` and `reports/research/RESEARCH_STATE_AND_PROVENANCE_AUDIT.md:39`) | N per paper. Cannot be verified: no log | UNKNOWN |
| 13 | `bootstrap_ret.json`, `paper/tab_ret_paired.tex` | `scripts/ts_bootstrap_ret.py:22-29` | Paired bootstrap C vs A on test | N | 2026-11-29 11:02 |
| 14 | `paper/fig_triage.{pdf,png}` | `scripts/ts_figures.py:20-25` | Figure: miss vs flag for A/C on test labels | N (visual; reported grid) | 2026-11-29 11:15 |
| 15 | `paper/numbers.tex`, tables | `scripts/ts_make_tables.py:18` (`--final`) | Formats the JSON above; reads no parquet | N | 2026-11-29 16:55 |
| 16 | (re-check, no artifact) | `scripts/audit_manuscript.py:94-107` | Recomputes test critical-AUROC for A/C from saved probs; also reads test `subject_id` for overlap check | N (verification only; another look at test labels) | 2026-12-01 10:52 (script mtime) |
| 17 | Builder stats `data/mimic_iv_ed/statistics/split_statistics.json` | `scripts/build_mimic_iv_ed.py:403,552-562` | Class counts of test (aggregate), sha256 | N | 2026-09-01 |
| 18 | Every `ts_train.py` run incl. preflight | `scripts/ts_train.py:77-82` | Reads test labels to assert all 5 classes present, patient disjointness | N (assertion only) | 2026-11-27 onward |

Not touching the test partition (VERIFIED by code): `scripts/ts_history_probe.py:51`, `ts_multilingual_local.py:20`, `ts_decomp.py:40-41`, `ts_mcmed_shift.py:79-80`, `ts_nhamcs_shift.py:81-82`, `ts_shift_final.py:73-74` (all load train/val only); `scripts/run_baseline_a.py:454-455` (train/val only; its `docs/BASELINE_EXPERIMENT_A.md:31` "sealed and untouched" statement is consistent with the code); `src/dataset.py` / `scripts/train*.py` (operate on canonical multilingual datasets with their own `split` column, not the MIMIC split files; no MIMIC path found in `experiments/`, `logs/`).

Also VERIFIED: `docs/REVIEW_ROUND2.md:12` already lists "Sealed-test statement weakened (smoke test; many models on one test split)". `docs/REVIEW_ROUND1.md:13-14` and `docs/BASELINE_EXPERIMENT_A.md:31` still use "sealed/untouched" wording; these predate or ignore the exposure above.

## 4. Variant-selection check (v6.0 / v6.1 / v6.2, alpha, delta, model choice)

- VERIFIED: `scripts/ts_alc_fs.py:107-123`, `ts_alc_fs_v61.py:108-124`, `audit_alc_fs.py:148-153` read only `data/mc_med/shift_probs.npz`, `probs_ret_{A,C}_mcmed.npy`, `nhamcs_scores.npz`, `shift_final.json`, `nhamcs_shift.json`. No MIMIC test arrays or parquet.
- VERIFIED: `scripts/v62/run_v62.py:84-91`: `real` data = `nhamcs_scores.npz`; "dev"/"test" = random halves of NHAMCS clusters (`audit_v62.py:104-106`). `scripts/v62_corrected/*` and `scripts/v62_yale/*` use NHAMCS or within-Yale "train/cal/test" partitions (`run_yale.py:89`). None load `data/mimic_iv_ed/splits/test.parquet`. So v6.0 vs v6.1 vs v6.2 choices, delta, alpha, K did not use the MIMIC test partition.
- Indirect link (VERIFIED): the NHAMCS and MC-MED scores come from models A/C trained on MIMIC train with early stopping on VAL-A. Those models' retrieval settings were fixed before validation (paper claim, `paper/triagesafe.tex:39`; UNKNOWN independently) and A/C were chosen on VAL-B (`retrieval_dev.json` 2026-11-29 00:49 precedes `retrieval_final.json` 10:57). Not a test-label dependency.
- CRC alpha grid and "critical vs marginal" rule: fixed grid, both rules reported (`ts_conformal.py:25,56-60`). No selection on test.
- Choosing which XLM-R condition to headline (english vs mixed): both CRC variants reported (`SUMMARY_final.md`). No selection evidence.

## 5. Age-free MC-MED to MIMIC experiment (`scripts/mm_agefree/*`)

VERIFIED: never touched `test.parquet`.
- `scripts/mm_agefree/prep_mimic.py:1-2,26-30`: docstring states "train + val partitions ONLY"; loop is `for s in ("train","val")`; `COLS` excludes age/pain/race/split label.
- `prep_mimic.py` output counts (`results/mm_agefree_prep_log.txt`): 355,363 stays / 171,084 patients = train 292,652 + val 62,711 stays, consistent with `split_statistics.json` (test 62,721 excluded). Dated 2026-12-10 01:56.
- `aggregate_af.py:137` reads `train`, `val` chiefcomplaint only; `eval_mimic.py` reads only `mimic_cohort.npz`; `reports/final_research_audit/audit_verify_metrics.py:130` also train+val. `grep` for `test.parquet|load_split|"test"` over `scripts/mm_agefree` returned no matches.
- `scripts/mm/*` has no MIMIC reference at all (grep `mimic` case-insensitive: none).
- Note for wording: that experiment used MIMIC train+val (MIMIC was never a training source there, so this is a legitimate external set), so "MIMIC test sealed" and "MIMIC external cohort" are different things; the age-free results do not consume the sealed partition.

## 6. Patient disjointness

VERIFIED (aggregates only):
- Build: `StratifiedGroupKFold(n_splits=20, shuffle, seed 42)` grouped on `subject_id`; folds 0-13 train, 14-16 val, 17-19 test (`scripts/build_mimic_iv_ed.py:386-399`).
- `data/mimic_iv_ed/statistics/split_statistics.json`: stays/patients train 292,652 / 140,908; val 62,711 / 30,176; test 62,721 / 30,161; `train_val`, `train_test`, `val_test` subject overlap all 0; `leakage_free: true`. Stay-id overlap also 0 (`docs/MIMIC_IV_ED_FINAL_INTEGRITY_REVIEW.md:157-165`).
- Re-asserted at runtime in every XLM-R run (`scripts/ts_train.py:77-78`) and in `scripts/audit_manuscript.py:97`.
- Caveat: disjointness is by `subject_id` only. Same patients' prior-visit history features (GBM v2) never cross splits (`ts_history_probe.py:5`), but site-level/temporal leakage (single hospital, overlapping calendar time across splits) is not addressed by this split. Test is i.i.d. with train, not temporally held out (UNKNOWN whether `intime` ordering was checked).

## 7. Unresolved items

1. UNKNOWN: exact number of times each XLM-R run and `ts_conformal --final` pass scored the test split on Kaggle (logs absent; transcribed results only).
2. UNKNOWN: date and output of the smoke run that scored test with throwaway models (paper discloses it; `SMOKE` writes nothing).
3. UNKNOWN: whether seeing the baselines' test results (2026-11-28 ~20:35-20:50) shaped the design of GBM v2, the history probe, the retrieval idea, or paper claims. Dev artifacts show VAL-B-based evaluation of each, but motivation is undocumented. The `e9c573b` commit message mentions a "reviewer critique" step; its content was not examined for test references.
4. UNKNOWN: whether any interactive/notebook session (REPL, Colab/Kaggle cells, Jupyter) looked at test data outside tracked scripts. Only tracked files were audited; no shell history was read.
5. Mtime inconsistency: `baselines_final.log` 20:35 vs `baselines_final.json` 20:50 and bulk 20:50 touches (see section 3 caution). Cause not established.
6. Stale statements to correct: "sealed and untouched" in `docs/BASELINE_EXPERIMENT_A.md:31`, "sealed test" in `docs/REVIEW_ROUND1.md:13-14`, "keep sealed test untouched" and "sealed-test rules in memory" in `reports/final_research_audit/06_TOP_FIVE_DATASET_FEASIBILITY.md:16-18`, `07_...:23,36` (these suggest using it as a clean external split), and the memory note "XLM-R test scored once (final)".
7. Not checked: `data/mimic_derived/` (untracked; no `splits/` directory present, VERIFIED by listing) and whether any derived caches (`data/retrieval`, embedding caches) contain test-complaint embeddings. `ts_retrieval.py` embeds test complaints in FINAL mode (`:176`); a retrieval index built from train only (`Etr`) per code, so no leakage from test into the index (code-read only; UNKNOWN for the cache contents).

## 8. Recommended policy for future use

1. Terminology: call it "held-out test, pre-specified, multiply scored (>= 14 models), no label-driven tuning found", never "pristine/untouched/sealed". Fix the stale docs in item 6 above and the memory note.
2. New method development (OALD and later): do not use this partition for any choice. Develop on train + VAL-A/VAL-B; if a fresh MIMIC hold-out is needed, carve a new patient-grouped split from train+val (these have been used for development but not for final reporting), hash-register it before any modelling, and disjoint it from the old test.
3. For genuinely blind evidence use sources not yet analysed: a new site (Yale/MC-MED are already development-exposed; NHAMCS exposed), or a prospective/temporal hold-out. State clearly which sets are development-exposed.
4. If this partition must be reused: pre-register model, metrics and thresholds (freeze code git hash and probabilities), score once, append a line to an access ledger (date, script, git hash, model id, purpose), and report the cumulative number of models evaluated on it. Treat any new result as confirmatory-with-multiplicity (e.g. report the number of comparisons; do not pick the best of N).
5. Enforce mechanically: move `test.parquet` out of the default `D.load_split` path or require an explicit `--unseal-test <ledger-id>` argument; keep `test_*` probabilities out of the repo working tree; make `ts_train.py` stop computing/saving test probabilities without `--final`.
6. Keep all label-free diagnostics (feature shift, text statistics) separate from label-using ones; the former are safe on this partition.
7. Re-run nothing here; any rescoring must be ledgered even when it is only a verification (e.g. `audit_manuscript.py:99-107` re-read test labels).
