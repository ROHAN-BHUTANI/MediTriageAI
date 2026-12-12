# Final research handover

How to navigate the whole MediTriageAI programme and prepare the viva. Read `CLAUDE.md` first, then `RESEARCH_ARCHIVE_INDEX.md`.

## 1. Orientation
Four separate streams share one repository name. Do not merge their numbers.
- A: original model zoo on MTSamples. B: E-PATH-CO-REASON and AMCO. C: MEDiTRIAGEAI-HX (live demo). D: TriageSafe, the 48-checkpoint multimodal study and ALC-FS.
- Index files: `EXPERIMENT_INDEX.csv` (45 experiment rows), `CHECKPOINT_MANIFEST.csv` (58 rows: 53 present, 5 not found), `LITERATURE_INDEX.csv` (63 rows), `archive/RESTORE_MANIFEST.csv` (every file considered).

## 2. Viva plan (order of presentation)
1. Stream C, live: open the workbench (`prototype/README.md`), show the dataset, baselines, the trained XLM-R results, the legacy step-0 embedding rows, and the optional AI layer. Be ready to say: single seed, AI-authored data, no sealed test, 66 of 160 insufficient-information documents rated U1.
2. Stream D: ALC-FS result and its clustering limitation, the Yale replication that missed its pre-set criterion, and the multimodal study's low external critical recall. Open `reports/final_research_audit/01` and `08`.
3. Stream A: the honest history. Tiny random stand-ins, the slicing bug, regex "clinician" labels, the 07-25 zoo metrics with no checkpoints, and why `xlm_roberta_large` is actually base.
4. Stream B: the architecture, what is implemented, that AMCO has two of four strategies, smoke-only training, and that the DGX figures are unverified.

Likely questions and where the answer is:
- Where are the embeddings? `reports/final_submission/workbench/legacy_step0_embedding_rows.npz` (untrained step-0 export; the HX model uses the original vocabulary).
- Where are the XLM-R findings? `results/xlmr_base_hx_urgency/` and `reports/final_submission/XLMR_EXPERIMENTAL_RESULTS.md`.
- Where is the trained checkpoint? See `CHECKPOINT_MANIFEST.csv` (SHA-256 `be8086677b83c02a35fe0f7b649bef3ee81e39bc68892d2bfe851c5308246372`).
- Why did the zoo models fail early? `archive/origin_main/DIAGNOSIS_V2.md`, `SAMPLING_FIX.md`.
- Is the literature verified? `LITERATURE_INDEX.csv`, column `verification_status`.

## 3. Things to fix before claiming more
- Reconcile the TriageSafe train/test direction between `reports/final_research_audit/07` and `paper/v6_1`, and what "sealed test" covers.
- Resolve the Script Gap arXiv ID (2512.10780 in the manuscripts, 2602.04518 in the old draft).
- Open and verify any historical survey lead before citing it. Confirm or drop reference 10 in the IEEE review paper.
- Run `scripts/eval_second_opinion.py` with a key before claiming the AI layer helps. The live Gemini call is untested.

## 4. What was recovered (this phase)
| Source | Files restored into `archive/` |
|---|---|
| `origin/main` files no longer at the tip | 173 (4 byte-identical copies of a 7.5 MB failure table kept once) |
| Commit `208e2b3` (per-version zoo reports, retrain logs) | 21 |
| Commit `9b432c2` (07-18 zoo metrics) | 12 |
| Cleanup commit `f460b7c` (text files only) | 211 |
| Old workspace (aggregate evidence only) | 400 |
Nothing was overwritten. Byte-identical duplicates are listed in `archive/RESTORE_MANIFEST.csv` and stored once. Newer tracked documents were not replaced.

## 5. Excluded from GitHub (still on this machine)
- Checkpoints (git-ignored, never committed): `C:\Users\bhuta\Desktop\MediTriageAI_Data_Engine\results\{xlmr_base_hx_urgency,xlm_roberta_large,emergent_path_triage,baseline_experiment_a,mm,mm_agefree}` and a copy of the HX checkpoint in the clone's `results/xlmr_base_hx_urgency/`.
- Credentialed or patient-level data: MIMIC-IV-ED and MC-MED raw and derived data (`data/mimic_derived`, `data/mm_mcmed`, `data/dashboard`), per-patient prediction arrays (`results/mm*/**/*.npz`, `results/oald*/preds`, `results/triagesafe/*.npy`).
- Large raw datasets: `datasets/raw` (about 5.7 GB) in the old workspace.
- Binary build files, decks and Word build intermediates (still in Git history), `graphify-out/`, `pod_upload/`, `.venv`.

## 6. Cleanup log
| Item | Action | Reason |
|---|---|---|
| `.pytest_cache`, `prototype/__pycache__`, `src/__pycache__` | deleted | regenerated caches (109 KB) |
| 12 PNG build assets restored from the old workspace and f460b7c (page images, extracts) | restored then pruned before commit | temporary document-build images |
| PowerPoint lock file `~$*.pptx` | not present at check time | nothing to remove |
| Historical reports, predictions, scripts, checkpoints | none deleted | policy: preserve anything uncertain |
| Byte-identical tracked duplicates | none removed | not found worth the risk; see manifest for archive duplicates |

Pre-existing note: `results/v62/*.npz` and `results/v62_corrected/*.npz` (score arrays) are already tracked from earlier commits. They were not changed here. Check them before any public release if you want per-visit arrays off GitHub.

## 7. Checks run in this phase
- `pytest -p no:cacheprovider` on `tests/test_app_ui.py`, `test_prototype_demo.py`, `test_prototype_safety.py`, `test_hx_gate4b.py`, `test_hx_pilot.py`, `test_alc_fs.py`, `test_alc_fs_v61.py`, `test_amco.py`: 94 passed, 7 skipped (checkpoint-dependent legacy tests).
- `check_links.py`: 0 broken in 11 documents. `validate_drawio.py`: all valid.
- Checkpoint hashes: 48 of 48 TriageSafe hashes match the audit file; the HX, step-0 and E-PATH smoke hashes match their recorded values.
- Not run: the full legacy suite (it writes about 6 GB of checkpoints), any training, any live API call.
