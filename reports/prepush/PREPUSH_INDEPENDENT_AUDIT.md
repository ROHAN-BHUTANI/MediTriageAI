# Pre-push independent audit of commit 3913db6

Scope: read-only. No file in the repository was modified, staged, committed or reset, and no push was made. Only the three reports in `reports/prepush/` were created (untracked). No additional patient data was accessed. The brief named `C:\Users\HP\Desktop\meditriage\MediTriageAI`; the repository actually audited is `C:\Users\bhuta\Desktop\MediTriageAI_Data_Engine` (the session's repo, same project and branch).

Limits of independence: the auditor is the same assistant that produced the work, so this is a mechanical re-verification by command, not a second human review.

## Results by check

| # | Check | Result | Evidence |
|---|---|---|---|
| 1 | Branch is `training-pipeline` | PASS | `git branch --show-current` |
| 2 | HEAD is 3913db6 | PASS | full hash 3913db6682ea5d895a5c214a5eae6bc8b8e75c6c |
| 3 | 79 committed files | PASS | `git diff-tree` gives 79 (76 A, 3 M); stat 19,838 insertions, 10 deletions. Listed with hashes in PREPUSH_FILE_INVENTORY.md |
| 4 | ALC-FS rule and tests | PASS | `pytest tests/test_alc_fs.py tests/test_alc_fs_v61.py`: 28 passed, 1 skipped (35 s). n_min recomputed: 45 (alpha .05, delta .10), 59 (delta .05), 22 (alpha .10), matching the paper. Full suite earlier in the session: 529 passed, 3 skipped |
| 5 | Result JSONs vs audit report | PASS | alc_fs.json and alc_fs_v61.json have identical structure (reps 2000, sizes 25..2500, alphas .05/.10). They differ in 860 fields, all in marginal-rule entries, which is the documented off-by-one fix (D1). All ALC-FS, naive and source entries are identical. Planning table matches macros (219 and 278 visits) |
| 6 | Audit scripts and reproducibility | PASS WITH LIMITATIONS | audit_manuscript.json: 47 of 47 numeric checks PASS, 28 references, citation order matches. Audit scripts were not re-run (they write outputs, which the read-only rule forbids); the committed outputs and the unit tests were checked instead. Experiments need MIMIC-derived, MC-MED and NHAMCS data that are not in the repo, so a clean-clone rerun is not possible without credentialed access |
| 7 | paper/v6_1 reflects decision A | PASS WITH LIMITATIONS | Decision A is stated for v6.1 and not v6. The manuscript abstract and limitations say nothing is clinically validated, the critical definition and 5% target are unreviewed research assumptions, the guarantee weakened to 0.84 under hospital-year dependence, and it is not a medical device. Open items below remain |
| 8 | Original v6 files unchanged | PASS | `sha256sum -c ORIGINALS_SHA256.txt`: all 13 listed files OK (including paper/triagesafe.tex, supplement.tex, tab_alc*.tex, numbers_alc.tex, fig_alc.pdf, alc_fs.py, ts_alc_fs.py, ts_alc_tables.py, test_alc_fs.py, alc_fs.json). Working tree clean against HEAD for tracked files |
| 9 | data/mimic_derived/ untracked | PASS | `git ls-files` returns 0 entries; shows as `??` |
| 10 | baselines_dev_quick.json untracked | PASS | same |
| 11 | Sensitive data or artifacts committed | PASS | No zip, npz, csv, gz, parquet, pkl, joblib, .env, secret or token paths. nhamcs_scores.npz is git-ignored (`.gitignore:143`). Email, user-path and key regex scan of text files found nothing |
| 12 | Diff and cleanliness | PASS | `git status` shows only the two intended untracked items before these reports were added. Largest committed files are about 370 KB (PDFs) and 215 KB (JSON) |

## Findings

No blocking finding. Non-blocking observations:

1. **Interpretation of "original v6".** `paper/triagesafe.tex` and `paper/supplement.tex` are modified relative to the parent commit ac6aa26 (they gained the v6 ALC-FS content); "original v6" means their pre-commit working-tree content, which is byte-identical to the recorded hashes. They are not identical to the pre-v6 trimmed paper.
2. **v6 files still contain the known defects** (marginal baseline off-by-one, mislabelled cluster sizes, overflowing tables). They are kept deliberately for provenance; anyone reading `paper/` instead of `paper/v6_1/` gets the uncorrected numbers (marginal 0.68 to 0.57 in v6 text, corrected in v6.1). A short README note in the repo would reduce that risk; none was added, to respect read-only.
3. **Duplicate generated files.** `paper/v6_1/` carries a full copy of figures and tables (43 files), which is intentional versioning but adds weight.
4. **.gitignore pattern** `results/triagesafe/*` ignores result files; the two JSONs were force-added. Future result files will need the same.
5. **Open scientific items (unchanged from the audit):** no clinician review of the ESI 1-2 critical definition or 5% target; no new-hospital or temporal validation; clustered dependence unsolved (0.84 coverage at NHAMCS hospital-year draws); Overleaf recompile and venue format check pending; retrieval-ablation macros regenerated from JSON only; four references not machine-verified. The contribution is classical order-statistic machinery applied to under-triage.

## SHA-256 (key files, committed content)

| File | SHA-256 |
|---|---|
| paper/triagesafe.tex (v6) | 994954acc14d2b3b2b2677d7e20fce59c2574a8773ced8a8f2b9ee9e17d1b9cd |
| paper/supplement.tex (v6) | a7dd9d75d3469c0d9cc77e1edf2d8c94c973cecd750b557f1319cff722856cf8 |
| paper/numbers_alc.tex (v6) | 1ef25ecf89214203725eb29c95fa315b426e344fabe8af81ccb463eadd5868bc |
| results/triagesafe/alc_fs.json | b61a187e145e9b77e8f2d805747ab2ced41afb40da26f228966fd771432fa75f |
| results/triagesafe/alc_fs_v61.json | 933ad63c0eede935188ac31b699c595a04adddf6834dec0f68ce00b69b21d97b |
| triagesafe/alc_fs.py | a767ddfd1598dcc1dbd16e3542c53c49b4cb31611b4e418db0186c43676105cc |
| triagesafe/alc_fs_v61.py | 13660b496ddbfa1c206893dcc2d3d7f41006134276da1af26c5facf1177fce4a |
| paper/v6_1/triagesafe.tex | e56e2cdbb41b035ccb5e36d7da5207fcc72ccd86203d734145093fd647242894 |
| paper/v6_1/supplement.tex | d9a44313726b28d1ad3378a50aff140c17fe67e4ad417fa632a8ec1132398cc7 |
| paper/v6_1/numbers_alc.tex | 05d2458f05b8a7b4bd7776e7ff9834f341363b3a02a557e55d69912ab1c7e651 |
| tests/test_alc_fs_v61.py | 3b3ed1fb3169d9c2b15ef288181a1fe63aba4f850ef39f4ed21878c8d2ea4a20 |
| scripts/audit_alc_fs.py | 3244a2ec5dad6f3513138c5e9b7f698e0778584980b72264aa8b00409ed824d8 |
| scripts/audit_manuscript.py | 6f552cbf09377f238cb56e7fdc145f53507ccd5d8d072b363d88c8f66b387c38 |
| reports/research/AUDIT_ALC_FS_v6_1.md | 1e413c8883cae9984da3776f4c22999e06830cacf8152149ba98d0ab1b7a26c7 |
| reports/research/audit_v1/audit_results.json | c62634500c0d63af741528e54966438469f377fa3991bda4e8a9707c17f029be |
| reports/research/audit_v1/audit_manuscript.json | efd71a9e1be99f8ce96c0dbf1fb348ff763893ed87aa92fbeb67f2a10d7ecf89 |

All 79 file hashes: PREPUSH_FILE_INVENTORY.md.
