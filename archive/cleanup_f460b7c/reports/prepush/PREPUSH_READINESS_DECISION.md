# Pre-push readiness decision

**Decision: PASS WITH LIMITATIONS**

- Commit: 3913db6682ea5d895a5c214a5eae6bc8b8e75c6c on `training-pipeline`
- Files: exactly 79 (76 added, 3 modified)
- Tests: 28 passed, 1 skipped (ALC-FS and v6.1 suites, rerun during this audit)
- Original v6 integrity: 13 of 13 recorded hashes match
- Untracked: `data/mimic_derived/` and `results/triagesafe/baselines_dev_quick.json` remain untracked and are not in the commit
- Sensitive data or generated artifacts in the commit: none found
- Not pushed

## Why not a plain PASS
1. Audit scripts were not re-run (read-only rule); committed outputs and unit tests were verified instead, and experiments cannot be rerun without credentialed data.
2. The v6 files in `paper/` still carry corrected-later defects; only `paper/v6_1/` is the corrected draft.
3. Decision A is a technical preprint draft only. No clinician review, no new-hospital or temporal validation, clustered dependence unsolved, Overleaf recompile and venue check pending.

## Safe to push?
Nothing in the commit blocks a push to a private or working branch. Before making the repository public, consider a short README note pointing to `paper/v6_1/` as the corrected version and stating the research-only, non-clinical scope. This audit was done by the same assistant that built the work and is not a substitute for independent human review.

The push has not been made and awaits your instruction.
