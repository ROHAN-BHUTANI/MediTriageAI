# MediTriageAI: persistent project context for Claude sessions

Read this first. It is a navigation file, not a replacement for the evidence reports it points to.
Owner: Rohan Bhutani (Graphic Era, B.Tech CSE). Org rule: education and research only, no commercial work, never invent citations or results. Submission and viva date: 14 Dec 2026.

## How to use this file (permanent operating context)
1. Read this file before changing anything.
2. Read the evidence files named under each stream before editing that stream.
3. Never omit existing model experiments from documentation, presentations or the prototype.
4. Never generate a metric without a source artifact (result file, log, prediction file).
5. Check saved checkpoints before any retraining.
6. Never overwrite historical experiments or final submission documents without permission.

Research archive (recovered evidence, committed): [RESEARCH_ARCHIVE_INDEX.md](RESEARCH_ARCHIVE_INDEX.md) (map of streams, documents and manuscripts), [EXPERIMENT_INDEX.csv](EXPERIMENT_INDEX.csv) (45 experiments with status and caveats), [CHECKPOINT_MANIFEST.csv](CHECKPOINT_MANIFEST.csv) (paths, bytes, SHA-256, training status), [LITERATURE_INDEX.csv](LITERATURE_INDEX.csv) (historical leads kept separate from verified citations), [FINAL_RESEARCH_HANDOVER.md](FINAL_RESEARCH_HANDOVER.md) (viva plan, exclusions, cleanup log). The old `origin/main` literature survey, master context capsule, SUMMARY_OF_EVENTS, STATE_SUMMARY and zoo results are now also under `archive/origin_main/`, per-version zoo reports under `archive/commit_208e2b3/`, removed cleanup files under `archive/cleanup_f460b7c/`, old-workspace evidence under `archive/old_workspace/`. `archive/RESTORE_MANIFEST.csv` lists every file considered. Do not edit `archive/` contents; add new evidence next to the index files instead.

Final release (2026-12-13): `reports/final_submission/final_package/final_viva_release/` holds the consolidated report (DOCX and PDF), the 22-slide viva deck with speaker notes, the demo guide, and the figure/build scripts. GitHub default branch is `training-pipeline`.

Viva structure: (1) Stream C is the primary live demonstration; (2) Stream D is the major experimental research contribution; (3) Stream A is model research and negative findings; (4) Stream B is architecture and optimization research.

## Never mix these
- HX XLM-R metrics (Stream C) and TriageSafe metrics (Stream D).
- E-PATH smoke checkpoints (800 rows, 25 steps) and any "trained" E-PATH claim (the DGX run is claimed-only).
- Original model-zoo experiments (Stream A, MTSamples) and the later HX experiment.
- Legacy step-0 embedding rows (untrained export) and trained-model embeddings (the HX XLM-R has its own, untouched original vocabulary).
- Historical literature leads (survey) and independently verified citations (audit files).

## Component status: implemented vs trained vs evaluated vs unavailable
| Component | Implemented | Trained | Evaluated | Unavailable |
|---|---|---|---|---|
| Zoo XLM-R (base, labelled large) | yes | step-0 export on disk; 2026-07-25 run inferred | 2026-07-25 metrics only | trained checkpoint, config log |
| Zoo mBERT / DistilBERT / MuRIL | yes | 2026-07-25 run inferred; earlier runs were tiny random | metrics only | checkpoints, paired statistics |
| E-PATH modules | yes (AMCO: STATIC, HOMOSCEDASTIC only) | smoke scale only | smoke metrics F1 0.03-0.05 | converged run, DGX artifacts, DWA, GRADNORM |
| HX TF-IDF baselines | yes | yes | yes (dev/eval) | sealed test |
| HX XLM-R-base | yes | yes, 1 seed, 3 epochs | yes (dev/eval) | multi-seed, sealed test |
| TriageSafe D1 / ALC-FS | yes | yes | yes (audited, Yale replay) | cluster guarantee, clinician review |
| TriageSafe D2 (48 checkpoints) | yes | yes, 3 seeds | yes (72 metric sets recomputed) | sealed MIMIC test access evidence |
| Gemini second opinion | yes | n/a | no | live call never tested |

## Rules for every session
- The latest Streamlit app (prototype/) shows only Stream C. It is NOT all of MediTriageAI.
- Do not discard old experiments or pipelines. Do not delete, move or overwrite checkpoints or reports.
- Do not mix results across streams or datasets. Never put Stream C numbers in a Stream D text or the reverse.
- A model wrapper is not a trained model. A unit test is not training evidence.
- A checkpoint missing from GitHub is not lost. Search the local disk first (see Checkpoints).
- Do not retrain until saved weights and logs have been searched.
- Never invent papers, DOIs, metrics or results. Respect the verification levels in the citation audits.
- The prototype must expose real evidence, not decorative cards.
- Credentialed data (MIMIC-IV-ED, MC-MED) and derived folders (data/dashboard, data/mimic_derived, data/mm_mcmed, data/external_yale) stay local. Never commit or upload them. No patient-level data to third parties.
- No push, reset, force-push, stash, `git clean` or commit unless the user asks in that turn.
- Never edit the certificate, signatures, dates, official internship report, viva deck or the previously published paper without explicit permission.
- API keys come from environment variables only. No paid API call without explicit permission. The live Gemini call has never been tested.
- No claims of clinical validity, deployment readiness, generalisability or native-speaker review.
- Port 8765 and any Streamlit on 8791 belong to the user. Never run the full `pytest tests` (it writes about 6 GB of checkpoints). Do not touch the PowerPoint lock file `~$*.pptx`.

## Git layout
- Clone: `C:\Users\bhuta\Desktop\MediTriageAI_from_GitHub` (branch `training-pipeline`, remote `ROHAN-BHUTANI/MediTriageAI`). Single-branch clone; `origin/main` was fetched as a remote-tracking ref only.
- Older workspace: `C:\Users\bhuta\Desktop\MediTriageAI_Data_Engine`. It holds checkpoints, results and untracked folders that are NOT in the clone. Read-only unless told otherwise.
- `origin/main` (tip 65a657c, 2026-07-28, 51 commits) is an ancestor of `training-pipeline`. It holds the Stream A/B history: literature survey, master context capsule, SUMMARY_OF_EVENTS, STATE_SUMMARY, RESULTS, LEAKAGE_AUDIT, etc. Read with `git show origin/main:<path>`.
- Several old files are gone from the branch tip. Recover with `git log --all --diff-filter=D --name-only -- <path>` then `git show <commit>^:<path>`. Old per-version results live at commit 208e2b3 (RESULTS_MASTER*.md, mBERT_RESULTS.md, XLM-RoBERTa-large_RESULTS.md).
- A repo cleanup (commit f460b7c) removed about 237 files, including `.planning/`, `docs1/`, `notebooks/`, many phase reports and older paper drafts. They are in Git history. Some of that removal touched history that the user may still want; check history before saying anything is gone.

## The four research streams (keep separate)

### Stream A: original model zoo (MediTriageTransformer, MTSamples + templated Hinglish, 13 departments x 5 severity)
- Code: `models/{base_model,xlm_roberta,mbert,distilbert_multi,indic_bert}.py`, `src/model.py`, `scripts/{run_experiment,train,train_ddp,colab_train,evaluate,launch_experiments}.py`, `configs/`, `config/`, `docs/MASTER_EXECUTION_RUNBOOK.md`, `docs/AUTHORITATIVE_ENTRYPOINTS.md`.
- Name traps: "XLM-R large" is `xlm-roberta-base` (768 hidden, 12 layers) since commit 9b432c2. "IndicBERT" is `google/muril-base-cased` since commit a7f632c. `mbert.py` has a random tiny-BERT fallback added 2026-11-27 (commit 9ec3367), so July runs cannot have used it.
- Training status: 160-row and first 3,000-row runs used tiny random stand-ins (hidden 64, 2 layers) and are invalid as transformer evidence. The first 3,000-row subset was 80.6% SURGERY (slicing bug, fixed in SAMPLING_FIX.md). The 2026-07-25 run (n_test 1,999) looks pretrained: specialist macro-F1 XLM-R(base) 0.3054, mBERT 0.2464, DistilBERT 0.2549, MuRIL 0.1095 (`results/*/metrics.json` on origin/main). Pretrained loading is inferred, not logged. No epochs or seeds are stored. No paired statistics exist for these runs.
- Classical baselines (origin/main BASELINE_RESULTS.md): specialist macro-F1 LR 10.40, SVM 11.01, RF 8.26.
- Stale or wrong history: STATE_SUMMARY.md headline (2.81% F1, p=0.1931) comes from the buggy subset; fixed V3 run has mBERT 3.68% vs SVM 17.84%, p=1.03e-5. The "clinician" 181-200 labels are regex output (ANNOTATION_INTEGRITY_CHECK.md), not human labels. FocalLoss "fix" for SURGERY to ORTHO has no retraining result; the diagnostic script itself rejects the shortcut hypothesis.
- Checkpoints: only `results/xlm_roberta_large/checkpoint.pt` (step 0, untrained, in the old workspace). mBERT, DistilBERT, MuRIL checkpoints: NOT FOUND anywhere on disk (HF cache has the base weights only).
- Read before editing: BASELINE_RESULTS.md, DIAGNOSIS_V2.md, SAMPLING_FIX.md, ANNOTATION_INTEGRITY_CHECK.md, LEAKAGE_AUDIT.md, results/statistical_validation*.json (all on origin/main), and `git show 208e2b3:RESULTS_MASTER_FULL_V3.md`.

### Stream B: E-PATH-CO-REASON and AMCO
- Code: `models/emergent_path_triage/` (model, dces, dcrr, ctb, dcp, dccf, heads, engine, hooks, amco, config, types), `ref/experiments.py`, tests `tests/test_emergent_path_triage.py`, `test_amco.py`.
- Implemented: all modules except AMCO strategies. AMCO has STATIC and HOMOSCEDASTIC only. DWA and GRADNORM are listed in config validation but NOT implemented; anything else silently becomes STATIC (model.py:178-181).
- Experiments: the 07-24 ablation (30 runs, 6 arms, 5 seeds, about 114 validation rows) ran the AMCO arm as STATIC, so AMCO/DCCF toggles had no effect. No post-fix ablation. Local training is smoke scale only: 800 rows, 25 steps (`DE results/emergent_path_triage/checkpoint.pt`, SHA-256 b9cb2946...). Colab T4 smoke ran 3 epochs; the full campaign cells have no output.
- A claimed DGX 10-epoch run (10.23M rows, test specialist F1 0.8139) is CLAIMED-ONLY. `best_model.pt` and logs are not on this machine, and the forensic report itself marks them unresolved. Do not present those numbers as results.
- Read before editing: `DE results/emergent_path_triage/forensic_correction_report.md`, `post_training_manifest.json`, `results/multilingual_forensic/` (11 reports; finds the dataset was 99.63% English and the multilingual augmentation was never executed because Stage 5 is a no-op).

### Stream C: MEDiTRIAGEAI-HX (synthetic multilingual urgency; this is what the Streamlit workbench shows)
- Data: `data/meditriageai_hx/` v1.0, v1.1, v1.2 (367 scenarios, 86 concept families, 4,892 documents; English, Devanagari Hindi, Romanized Hindi, Hinglish; classes U1-U5, INSUFF, OOS). AI-authored, not clinician-labelled. Split S2 by family: train 2,532 / dev 956 / eval 1,404 (45/16/25 families). No sealed test.
- Results (do not change): word TF-IDF + LR dev 0.489 / eval 0.537; XLM-R-base fine-tuned (CPU, 3 epochs, one seed, frozen word embeddings, 85,650,439 trainable parameters) dev 0.525 / eval 0.625 (CI 0.508-0.706); under-triage 21.5% dev / 30.0% eval; 66 of 160 INSUFF eval documents predicted U1.
- Trained checkpoint: `results/xlmr_base_hx_urgency/best_checkpoint.pt`, SHA-256 `be8086677b83c02a35fe0f7b649bef3ee81e39bc68892d2bfe851c5308246372`, 1,112,263,112 bytes. Present in BOTH workspaces and hash-verified on 2026-12-12. It is git-ignored. It uses the original XLM-R vocabulary, no custom-token injection.
- The untrained step-0 legacy export `DE results/xlm_roberta_large/checkpoint.pt` (SHA-256 4479b86d..., epoch 0, step 0) is a different file. Vocabulary injection (39 tokens: 7 anchored, 32 unanchored holding 26 distinct vectors) belongs to the legacy model only. Embedding rows: `reports/final_submission/workbench/legacy_step0_embedding_rows.npz`.
- Read before editing: reports/final_submission/{EXPERIMENTAL_RESULTS,XLMR_EXPERIMENTAL_RESULTS,XLMR_TRAINING_REPORT,DATASET_AND_METHODOLOGY,RESEARCH_ARTIFACT_INVENTORY}.md, reports/dataset_rebuild/, prototype/README.md.
- Optional AI layer: `prototype/ai_assist.py` (TF-IDF explainer; Gemini second opinion only with env key and consent; only escalates). Live call untested; `scripts/eval_second_opinion.py` never run.

### Stream D: TriageSafe (MIMIC-IV-ED, MC-MED, NHAMCS, Yale) and ALC-FS
- D1 TriageSafe / ALC-FS: LightGBM on a MiniLM text embedding + retrieval, trained on MIMIC-IV-ED (418,084 stays), external MC-MED (105,834 visits) and NHAMCS (25,072 visits, 442 hospital-year clusters). ALC-FS is an order-statistic / Clopper-Pearson rule for high-probability critical under-triage control (n_min 45 critical calibration visits for alpha 0.05, delta 0.10). It is an applied statistical study, not a new transformer, and no novelty claim is made (Wilks 1941, Clopper-Pearson 1934, Vovk 2013, Learn-then-Test are close priors). Limitation to keep visible: under NHAMCS hospital-year clustering attainment falls to about 0.84-0.86 against a 0.90 target. Versions: v6 (paper/triagesafe.tex), v6.1 (paper/v6_1), v6.2 (clustered extension, decision "promising but insufficient evidence", no manuscript). Yale replication: protocol frozen 2026-12-09, pre-set 0.88 criterion NOT met (site C n=360 mean 0.851); site C diagnostic is post hoc.
- D2 multimodal 8-architecture MC-MED to MIMIC age-free study (3 seeds): 24 original + 24 age-free checkpoints, 72 metric sets independently recomputed, verdict PASS WITH LIMITATIONS (`reports/final_research_audit/01,02,08`). External macro-F1 drops 0.09-0.19; external critical recall only 0.05-0.09 and under-triage 0.65-0.77 at argmax. Gate vs concat NOT demonstrated. These limitations must stay visible in any presentation.
- Checkpoints: 48/48 found in `DE results/mm/checkpoints/` and `DE results/mm_agefree/checkpoints/` (about 1 MB each), 48/48 hash prefixes match `audit_verify_checkpoints_output.json`. `results/mm*`, `reports/transfer_mimic/agefree_v1` exist only in the old workspace.
- Read before editing: reports/final_research_audit/01,07,08; reports/research/{ALC_FS_MATHEMATICAL_FRAMEWORK,AUDIT_ALC_FS_v6_1,INTERNAL_REVIEW_ALC_FS,NOVELTY_AND_RELATED_WORK_AUDIT}.md; reports/v62*, reports/yale_diagnostics; paper/v6_1/{triagesafe,supplement}.tex.
- Known direction/number conflicts to reconcile before any submission: doc 07 trains on MC-MED and validates on MIMIC; TriageSafe v6.x trains on MIMIC and tests on MC-MED. "Sealed test" wording in v6.x vs the OALD note that the MIMIC test partition was exposed.

## Other checkpoints and artifacts (old workspace unless stated)
| Path | Size | Note |
|---|---|---|
| results/baseline_experiment_a/checkpoint.pt | 3,332,132,638 B | XLM-R base on MIMIC-IV-ED, 1,000 samples, 1 epoch, seed 42, max_len 32, 2026-09-01. S5 recall 0. SHA-256 878cefa7ac6a91b6ec8bdb5280b0966891f23d7be723f536af813876878aa605 |
| results/emergent_path_triage/checkpoint.pt | 1,116,635,881 B | E-PATH smoke, 800 rows, 25 steps, 2026-07-31. SHA-256 b9cb29469b606c4c9a2a092042ff1004bbe8498cc33e282cfbff02277a6890ae |
| results/xlm_roberta_large/checkpoint.pt | 1,112,416,777 B | legacy step-0 untrained export, 2026-08-05. SHA-256 4479b86db7eb946209e19a5cedb30adeb3863f694dc5b19a51840479d0ddf7fc |
| results/xlmr_base_hx_urgency/best_checkpoint.pt | 1,112,263,112 B | trained HX XLM-R, 2026-12-12 (see Stream C for hash) |
| results/oald_v1, oald_rev_v1 | npz | prediction files from ordinal-loss runs (10 and 9 seeds); not yet reconciled with a report |
Lines of evidence still unreconciled: OALD experiments, `reports/oald_48h` (in Git history).

## Manuscripts (never collapse into one paper)
| File | Stream | Status |
|---|---|---|
| paper/MEDITRIAGEAI_RESEARCH_MANUSCRIPT.md | A (MTSamples dual-head) | unpublished working draft, superseded, results unreproduced |
| reports/final_submission/final_package/MediTriageAI_Final_Research_Paper.md | C | preliminary report, exploratory results |
| .../MediTriageAI_IEEE_Review_Paper.docx/.pdf | C | review paper, 10 audited references, short; ref 10 unverified |
| .../MediTriageAI_Final_Internship_Report.docx/.pdf | A to C | official report, do not edit |
| paper/triagesafe.tex (v6), paper/v6_1/ | D1 | IEEE conference drafts, preprint-ready with limitations |
| reports/research/ALC_FS_MATHEMATICAL_FRAMEWORK.md | D1 | working math note |
Do not move any numbers between these.

## Literature and citation status
- Original survey: `origin/main:meditriageai_literature_survey.md` (about 22 search-found leads, all unverified by its own statement) and `meditriageai_master_context_capsule.md` (a prompt file, not a source list). Survey items such as COMI-LINGUA, LinCE, RecallRisk-BERT, eSanjeevani, ASHABot, SympTEMIST have no later verification and are cited in no manuscript.
- Verified at primary level: Conneau 2020 (XLM-R), Khanuja 2020 (GLUECoS), Qin 2020 (CoSDA-ML), ACEM P06, Zachariasse 2017 and 2019, Bullard 2017. Record-only: ESI handbook, WHO guidance. Unverified: NHSRC/MoHFW guideline, ACEM G24, official CTAS/MTS documents.
- Audits: reports/final_submission/FINAL_CITATION_AUDIT.md, final_package/FINAL_LITERATURE_REVIEW_AUDIT.md, reports/dataset_rebuild/{NOVELTY_AND_PRIOR_ART_REVIEW,SOURCE_REGISTER}.md, reports/research/NOVELTY_AND_RELATED_WORK_AUDIT.md, reports/final_research_audit/04-07. TriageSafe's 28 references were machine-checked (25 matched, 1 weak, 3 not checkable); Devlin, Lin, Loshchilov, Caruana, Pedregosa, Menon, Reimers and Ke have no recorded check.
- Open: Script Gap arXiv ID (2512.10780 vs 2602.04518); read the CRS-Triage full text before asserting its splits.
- No source-paper PDFs exist locally. Only project reports and the compiled TriageSafe PDFs do.

## Prototype status
- `prototype/app.py` Streamlit workbench (sections A-I), `prototype/workbench/`, `prototype/xlmr_urgency.py`, `prototype/ai_assist.py`, tests in `tests/test_app_ui.py` (35 passing at last run). Track B (English MIMIC LightGBM + FastAPI + React) needs credentialed local data and a built `frontend/dist`, which is not built in the clone.
- Run commands: see README.md and prototype/README.md.
- The workbench currently covers Stream C and the legacy step-0 embeddings only. Streams A, B and D are not yet represented in it.
