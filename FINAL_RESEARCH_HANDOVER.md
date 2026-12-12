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

### 5a. Third-party dataset copies removed from the public branch tip (2026-12-13)
Removed from the tracked tree with `git rm --cached` (the files are still on disk at the same paths) and added to `.gitignore` by exact path. Reason for all rows: redistribution terms of the underlying source were not verified for this repository, and some rows hold verbatim third-party text. No legal conclusion is drawn here. Before any public redistribution: confirm the source's current licence or terms, confirm the derived copy is allowed under them, and keep attribution; otherwise publish only a download-and-rebuild script and checksums.

Private backup of exact original bytes (outside the repo, not on GitHub): `C:\Users\bhuta\Desktop\MediTriageAI_PRIVATE_BACKUP_2026-12-13\files\<original path>`. Hashes: `SHA256_MANIFEST.csv` in that folder.

| Original local path | Bytes | SHA-256 | Source dataset (where known) | Why excluded |
|---|---|---|---|---|
| `meditriage/data/canonical/v1.0.0/dataset.parquet` | 21,574,426 | `f64ed360b246416cf3b117a27f9c09843f1ad53430a3fd2575358587c1902513` | merge of nhamcs_ed, neiss, mtsamples, kaggle_medical_triage, symptom2disease (53,067 rows) | contains source records and text from several third-party sets; per-source terms not verified |
| `meditriage/data/canonical/pilot/dataset.parquet` | 436,509 | `31cbff85c863b79dc842e767f49b9dd7f9e162de60c3276d5b1591d4a6d0d39a` | same merge, pilot subset (1,398 rows) | as above |
| `meditriage/data/raw/mtsamples.csv` | 17,012,236 | `83a65fd7ca071930264e27e6fb011bc5303a21294ff734d7a8198cfbb1db7a2a` | MTSamples (HF NickyNicky/medical_mtsamples per `datasets/metadata`) | verbatim transcription text; the "CC0" label in our metadata was not verified against the original publisher |
| `data/clinical_triage_clean.csv` | 14,190,029 | `894bccbcf3e4eb61a1490e32d4d6729ae1eefba8f1dfc6eae1305ccee909e9fd` | MTSamples-derived; 398 of 400 sampled rows matched MTSamples text verbatim | verbatim third-party text |
| `data/clinical_triage_hinglish.csv` | 1,744,984 | `26c1d95fd5bcca50bb6ed4420c99fef7f596050a8f769c5c3814c0acc68bd84f` | derivative of the above (0 of 400 sampled rows verbatim) | derived from unverified-terms text |
| `data/ood_queries.csv` | 1,195,553 | `48f941a73c37f7c7a1d27290d2c6a7f410897b494f90b8a90fc1c18fc7af31f0` | mixed; about 99 of 400 sampled rows matched MTSamples, remainder not traced | origin of part of the rows unknown |
| `archive/origin_main/meditriage/data/processed/clinician_annotation_sheet_178.csv` | 581,109 | `78695a203db489c241be28a881aa3cf0ec93042f1480195dbb0f87b6acb72ddb` | MTSamples-derived text | contains source text |
| `archive/origin_main/meditriage/data/processed/clinician_annotation_template.csv` | 590,942 | `39fa496afba6bd69e3b90b5660f3245a3dbbe266ad85c4fce016adfb25a93bc9` | MTSamples-derived text | contains source text |
| `archive/origin_main/meditriage/data/processed/clinician_test_set_v2.csv` | 608,213 | `39b43392d29f5ae558fed67455ef3d6a60058cdac5626574c3b45ff5b9fdfd0b` | MTSamples-derived text | contains source text |
| `archive/origin_main/analysis/results/experiment_2026_07_20_071544/tables/failure_cases.csv` | 7,566,698 | `a6463e40125e9a84af7a15d8337013de23018fd9ea3754f9f67405c67f9fc1f1` | model failure table with input text (7,848 rows) | contains source text |
| `archive/old_workspace/results/multilingual_cache/translation_cache.json` | 648,228 | `c8c169242ba98c85ba5afec56402e2614c95fda3d0a065c305a863ef6cccafc1` | machine translations of 1,266 source passages (304 with Devanagari) | passages derived from source text |

Sanitized in place (structure kept, embedded third-party records replaced by a "REMOVED" note; exact originals in the backup):

| Path (unchanged) | Original bytes | Original SHA-256 | What was removed |
|---|---|---|---|
| `docs/dataset_schemas.json` | 11,600,361 | `9d856476dfe0a787b94690acaed35c66f56662b4b8d74d1117041b46a09603b8` | `sample` records for 11 datasets; the 10,178-row index map under `medical_meadow_medqa.schema` was collapsed to one structure |
| `archive/commit_208e2b3/svm_analysis.json` | 45,444 | `05d38e2885ab097a6acdcee1602b4ab1254f321b73b91670940bccb69777403f` | `examples` (15 MTSamples transcriptions); labels, confusion matrix and top pairs kept |
| `archive/old_workspace/scratch/adapter_audit_results.json` | 43,535 | `ba0bf83e08dc4bf874dd15edf73f9fd567878f2e8b842b2e1b091f0b14358bbc` | `sample_records` (ChatDoctor, MedDialog, etc. text); counts and flags kept |

Historical copies that exist only in Git history (not at the tip, so not changed): `1_raw_seeds/mtsamples_raw_copy.csv`, `2_expanded_raw/raw_dataset_snapshot.csv`, `mtsamples_raw.csv`, `meditriage/data/processed/dataset.csv`. They were not rewritten.

Kept public on purpose (checked, no row-level third-party text or identifiers): the seven `results/v62*/*.npz` arrays, aggregate results, the synthetic MEDiTRIAGEAI-HX data and predictions, prediction tables with `sample_id` only, index CSVs, manifests, embedding evidence, papers.

### 5b. Public-history exposure (not fixed by this change)
No history was rewritten. Earlier public commits, forks, pull-request refs and any cached or cloned copies may still contain earlier versions of the files in 5a. This change only removes them from the current `training-pipeline` tip. Cleaning history would need a separate, explicitly authorised step.

## 6. Cleanup log
| Item | Action | Reason |
|---|---|---|
| `.pytest_cache`, `prototype/__pycache__`, `src/__pycache__` | deleted | regenerated caches (109 KB) |
| 12 PNG build assets restored from the old workspace and f460b7c (page images, extracts) | restored then pruned before commit | temporary document-build images |
| PowerPoint lock file `~$*.pptx` | not present at check time | nothing to remove |
| Historical reports, predictions, scripts, checkpoints | none deleted | policy: preserve anything uncertain |
| Byte-identical tracked duplicates | none removed | not found worth the risk; see manifest for archive duplicates |

Pre-existing note: `results/v62/*.npz` and `results/v62_corrected/*.npz` are replicate-level simulation outputs (one value per replicate, no row identity, text or IDs), built from NHAMCS public-use data. They are tracked from earlier commits and were not changed; their SHA-256 was recorded before and after the 2026-12-13 remediation and is identical.

## 7. Checks run in this phase
- `pytest -p no:cacheprovider` on `tests/test_app_ui.py`, `test_prototype_demo.py`, `test_prototype_safety.py`, `test_hx_gate4b.py`, `test_hx_pilot.py`, `test_alc_fs.py`, `test_alc_fs_v61.py`, `test_amco.py`: 94 passed, 7 skipped (checkpoint-dependent legacy tests).
- `check_links.py`: 0 broken in 11 documents. `validate_drawio.py`: all valid.
- Checkpoint hashes: 48 of 48 TriageSafe hashes match the audit file; the HX, step-0 and E-PATH smoke hashes match their recorded values.
- Not run: the full legacy suite (it writes about 6 GB of checkpoints), any training, any live API call.
