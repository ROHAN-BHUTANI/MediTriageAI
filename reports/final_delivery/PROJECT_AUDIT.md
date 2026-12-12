# Project Audit: submitted report vs repository

Authority: the submitted report (`internship_report (3).pdf`) is left untouched. This audit only records where repository evidence agrees or not.
Initial state: branch `training-pipeline`, commit `f22047c`, 0 tracked modifications, 0 stashes, 18 untracked research paths (listed in `GIT_AND_FILE_HYGIENE.md`).
Baseline tests (before any change): 439 passed, 10 failed, 3 skipped, plus 5 collection errors, mostly `pyarrow` missing in `.venv` (see `TEST_AND_REPRODUCIBILITY_REPORT.md`).

| # | Topic | Report says | Code says | Data says | Supporting artifact | Resolved? | Disclose |
|---|---|---|---|---|---|---|---|
| 1 | Departments | 10 | `src/model.py` 13 classes; frozen spec 13; `scripts/infer.py` 13 | `dataset_improved` 13 codes; `clinical_triage_hinglish` 13 | `docs/specification/frozen/v1.0.0/SPECIFICATION.md` | **No.** No 10-class file/code found | State that the repository implements 13; the 10-class scheme is not recoverable here |
| 2 | 17,996 samples (15,996 / 2,000) | 17,996 | Superseded draft: 19,996 rows, split 15,996/2,000/2,000 | `dataset_improved` 16,030 (train 12,853 / val 1,587 / test 1,590) | `docs/PAPER_RESULTS_DRAFT.md`, `dataset_lineage.json` | **Partly (inference).** 19,996 - 2,000 test = 17,996, i.e. train+val of the draft split. The 19,996-row file itself was not located | Say the count is consistent with the draft lineage, but the file is not in the repo |
| 3 | MTSamples -> synthetic Hinglish | (report treats data as Hinglish logs) | `src/hinglish_perturbation.py` templated perturbation | 4,977 seed notes; 13,684 perturbed rows, text = Hinglish template + one English fragment | `dataset_lineage.json`, audit script | **Yes (confirmed).** Data is synthetic, derived from 4,999 MTSamples | Must be disclosed as synthetic, not real patient logs |
| 4 | Urgency labels | 5 levels (source not stated) | `src/severity_heuristic.py` `regex_heuristic_v0` | `severity_label_source` = regex for 16,030/16,030 rows | `LABEL_QUALITY_AND_BASELINE_AUDIT.md` | **Yes (confirmed).** Not clinician labels | Disclose as heuristic |
| 5 | 96.1% one urgency class | not mentioned | - | S4 = 96.1% (improved); 99.04% in `clinical_triage_hinglish` | audit results JSON | **Yes (confirmed)** | Majority baseline 0.9559; accuracy alone is uninformative |
| 6 | 7 tokens vs 3 anchors | 7 tokens (drd, bkar, shans, bhut, darad, tabiyat, shikayat); 3 anchors drd->pain, bkar->fever, shans->breath | `src/vocab_injection.py` adds **39** tokens from `_VARIANT_TABLE`; only **7 rows anchored** | `bhut, darad, tabiyat` are in the 39; `drd, bkar, shans, shikayat` are not. `generate_embeddings_proof.py` (commit b4d29b2) uses ["drd","bkar","shans","khasi","bht"] with anchor "dard" | `embedding_inspection/report.json` | **No.** Report's token set does not match any implementation | Disclose that the report's 7-token design is not what the repo implements |
| 7 | XLM-R variant | XLM-R base, 768-d | configs: `xlm-roberta-base`; checkpoint backbone `xlm-roberta-base` | checkpoint matrix 250,041x768 = base | `results/*/checkpoint.pt` | **Yes** for base | - |
| 8 | "large" vs base | base | `generate_embeddings_proof.py` loads `xlm-roberta-large`; `results/xlm_roberta_large/` holds a base-size checkpoint; superseded draft says large | 768-d (large would be 1024) | checkpoint shapes | **Yes (explained).** Naming is misleading | Rename in prose: "folder name 'large' holds base" |
| 9 | 89.9% / 88.0% | ~89.9% spec / ~88.0% sev val acc | - | no local run | `MODEL_RECOVERY_DECISION.md`; forensic report cites 0.9398-0.9478 / 0.8931-0.9019 on a different 8.2M-row DGX run | **No.** Not tied to any artifact | Report as unverified; on 96%-one-class labels 88.0% would be below majority |

## Other findings
- **Head architecture:** the report's Fig. 3.1 shows `768 -> 256 -> ReLU -> classes`; the repo's `MediTriageTransformer` uses CLS -> Dropout(0.1) -> a single `Linear(768,13)` and `Linear(768,5)`. The `emergent_path_triage` checkpoint is a third architecture (pooler + CTB + 64-d MLP heads).
- **Pooling:** CLS (`last_hidden_state[:,0,:]`) confirmed in code, matches the report.
- **Loss:** frozen spec and `src/model.py` use Masked Focal Loss (gamma 2.0) with alpha 1.0, beta 1.2; the report's `1.0 L_spec + 1.2 L_sev` matches the weights.
- **Report template residue:** the declaration still contains "Company Name" placeholder text.
