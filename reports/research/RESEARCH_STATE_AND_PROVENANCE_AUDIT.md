# Research state and provenance audit (2026-12-01)

Branch `training-pipeline`. Scope: what exists, which pipeline each result belongs to, and whether it can be traced to an artifact.
Status labels: VERIFIED (artifact in repo reproduces it), EMPIRICALLY SUPPORTED, THEORETICALLY ESTABLISHED, UNVERIFIED, BLOCKED, FAILED.

## 1. There are two unrelated pipelines (not equivalent)

| | A. Legacy 13-class specialist + severity system | B. TriageSafe ESI under-triage study |
|---|---|---|
| Code | `src/`, `scripts/train*.py`, `run_baseline*.py`, `colab_*`, `pod_*` | `triagesafe/`, `scripts/ts_*.py`, `dashboard/`, `frontend/` |
| Data | MTSamples-derived text with heuristic (regex) labels, synthetic Hinglish, MIMIC-IV-ED pilot | MIMIC-IV-ED (418,084 stays), MC-MED (105,834 labelled visits), NHAMCS 2019-2021 (25,072 adults) |
| Target | 13 specialist departments + 5 severity levels (heuristic) | ESI 1-5; critical = ESI 1-2 (NHAMCS: IMMEDR 1-5 "immediacy", ESI-like only) |
| Evidence | `docs/PAPER_RESULTS_DRAFT.md` self-declares SUPERSEDED, "heuristic labels" and "simulated placeholder ablation numbers" | JSON outputs in `results/triagesafe/` consumed by `scripts/ts_make_tables.py` |
| Status | **UNVERIFIED, do not cite** (not re-run in this audit) | **VERIFIED** (see section 2) |

Pipeline A is not used by the paper. Pipeline B is the only research claim.

## 2. Pipeline B: claim to artifact trace

| Claim (paper) | Artifact | Status |
|---|---|---|
| MIMIC patient-disjoint splits, zero overlap | `triagesafe/data.py`, split scripts, assertion in `ts_*` loaders | VERIFIED |
| Cross-site drop in critical AUROC (0.873 / 0.782 / 0.749 for model C) | `bootstrap_ret.json`, `mcmed_shift.json`, `nhamcs_shift.json` | VERIFIED |
| Retrieval gain +0.004 / +0.017 / +0.015 with grouped bootstrap CIs | same JSONs | EMPIRICALLY SUPPORTED |
| Source threshold miss 0.063 at MC-MED | recomputed from `data/mc_med/shift_probs.npz` + `probs_ret_C_mcmed.npy`; equals `shift_final.json` (0.0630) | VERIFIED |
| ALC-FS exact guarantee and `n_min` | `triagesafe/alc_fs.py`, `tests/test_alc_fs.py` (20 pass, 1 skip) | THEORETICALLY ESTABLISHED |
| Calibration-size study | `scripts/ts_alc_fs.py` -> `results/triagesafe/alc_fs.json` (2000 draws, seeds in script); tables via `scripts/ts_alc_tables.py` | EMPIRICALLY SUPPORTED |
| NHAMCS scores used above | `results/triagesafe/nhamcs_scores.npz` (scores, binary labels, cluster ids only), written by `ts_nhamcs_shift.py` | VERIFIED (JSON zero-shot miss 0.025 reproduced) |
| Hindi/Hinglish robustness | synthetic lexicon, circular, no native review | UNVERIFIED as real-world robustness |
| Clinical validity of "critical" definition and 5% target | no clinician review | BLOCKED (needs clinician) |
| Demo app | local only, no usability study | NOT EVALUATED |

## 3. Data availability and licensing
MIMIC-IV-ED and MC-MED: PhysioNet credentialed, local copies in git-ignored `data/`; NHAMCS: CDC public domain. `data/mimic_derived/` and the Overleaf zip are intentionally untracked. The released scores file contains no identifiers (scores, labels, cluster ids).

## 4. Known provenance gaps
1. MC-MED label is the recorded ESI at triage; MC-MED had development exposure (the retrieval idea followed an earlier MC-MED result); no hyperparameter was tuned on it.
2. NHAMCS IMMEDR is not guaranteed to equal ESI; reported as a separate task, not as ESI validation.
3. A smoke run of the final-mode retrieval script touched the sealed MIMIC test split once with throwaway models (disclosed in the paper).
4. `ts_nhamcs_shift.py` was edited on 2026-12-01 only to export de-identified scores; the script is deterministic and the reproduced zero-shot miss matches the earlier JSON, but the other NHAMCS JSON fields were not regenerated.
5. Protected earlier evidence was not modified.
