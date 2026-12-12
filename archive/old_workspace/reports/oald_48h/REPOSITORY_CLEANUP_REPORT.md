# Repository Cleanup Report

## What was removed (only confirmed-disposable, regenerable)
- 35 directories: `.pytest_cache` and `__pycache__` in project code (excluding `.venv`). Exact list: `removed_disposable_manifest.txt`.
- Tracked-file impact: 0 (`git ls-files` matched no `__pycache__`/`.pyc` entries). `git status` after cleanup shows no deletions; only the same untracked research folders plus new work.

## What was not touched
- 209 `__pycache__` dirs inside `.venv` (environment, not project).
- All datasets, checkpoints, predictions, results, reports, manuscripts, source, tests, notebooks, configs, git history. No duplicate removal (no exact-duplicate verification was done, so none was attempted).

## Verification after cleanup
- Imports/scripts: the new `experiments/oald_v1/*.py` and the existing `scripts/mm*/` libraries import and run (training of the existing recipe's data loaders reused; `oald_train.py` loads the cached `data/mm_mcmed/data.npz` and runs).
- Full `pytest` run: **not confirmed**. The earlier background run returned exit code 0 but its log was empty, so I do not claim a pass. Recommended: run `python -m pytest -q` yourself and send me the tail if anything fails.

## Recommended archive (not done)
`scratch/`, `pod_upload/`, `xet/`, `logs/`, empty `test_results/`, `test_amp_results/`, `docs1/` — move to a dated `archive/` folder after you confirm they are unneeded.
