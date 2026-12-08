# Autonomous research progress

## Iteration 1 (2026-12-01): ALC-FS calibration-size workstream
- Objective: turn "how much local data is enough" into an exact rule, a test suite, an experiment and a paper section.
- Files added: `triagesafe/alc_fs.py`, `tests/test_alc_fs.py`, `scripts/ts_alc_fs.py`, `scripts/ts_alc_tables.py`, `reports/research/*.md`, `paper/{tab_alc*.tex,numbers_alc.tex,fig_alc.*}`.
- Files changed: `scripts/ts_nhamcs_shift.py` (de-identified score export), `paper/triagesafe.tex` (v6), `paper/supplement.tex` (S8, moved naive-vs-CRC table).
- Tests: `tests/test_alc_fs.py` 20 passed, 1 skipped (delta=0.05 below its planning size). Full suite: 529 passed, 3 skipped (621 s). The test run left a `temp_test_checkpoints/` folder, which I deleted.
- Results: see INTERNAL_REVIEW_ALC_FS.md and the paper table. ALC-FS meets 0.90 at MC-MED, marginal CRC drifts to 0.57, naive about 0.5, source threshold 0.0. NHAMCS hospital-year draws fall to 0.84 at 2500 visits.
- Failures/corrections: a heredoc-quoted edit script failed in the shell; rewritten as a file. Bibliography reordered to first-citation order after adding four verified references.
- Audit pass (iteration 2, 2026-12-01): see `AUDIT_ALC_FS_v6_1.md`. Found and fixed (in versioned v6.1 files only) a marginal-baseline off-by-one, mislabelled NHAMCS cluster sizes, overflowing tables; verified the rule, reproduced the experiment, compiled both documents. Decision: A for v6.1. Nothing committed.
- Remaining (iteration 1 list): compile in Overleaf; clinician review; cluster-aware rule; a temporal or second-hospital validation if data allow; supervisor and venue decisions.
