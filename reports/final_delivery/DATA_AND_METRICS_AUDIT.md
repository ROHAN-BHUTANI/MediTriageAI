# Data and Metrics Audit

Full tables: `LABEL_QUALITY_AND_BASELINE_AUDIT.md` and `label_audit_results.json` (script `scripts/final_delivery_label_audit.py`, seed 42).

## Identification
- Closest dataset to the report: `data/processed/improved/dataset_improved.csv` (16,030 rows; local, git-ignored), cleaned from 19,996 raw rows built from 4,999 MTSamples transcriptions (1 English + 3 Hinglish-perturbed variants each, per `docs/PAPER_RESULTS_DRAFT.md`).
- Provenance: public MTSamples (de-identified transcriptions) -> synthetic perturbation. No real patient messages. PII: MTSamples is public and de-identified; no personal identifiers were looked for or found by this audit beyond that statement (not independently verified).
- Real vs synthetic: department label = real (mapped specialty metadata); Hinglish text = synthetic; severity = regex heuristic.

## Metrics requested (validation split, majority / stratified / TF-IDF)
Department (13 classes): majority acc 0.3214, bal-acc 0.0769, macro-F1 0.0374; TF-IDF balanced acc 0.3516, bal-acc 0.2715, macro-F1 0.2482.
Severity (5 classes): **majority accuracy 0.9559** (balanced acc 0.2, macro-F1 0.1955); TF-IDF balanced accuracy 0.9748, bal-acc 0.6805, macro-F1 0.6626.
Per-class recall, weighted-F1 and confusion matrices are in `label_audit_results.json`.

## Metrics of the checkpoints that exist
- `emergent_path_triage` (25 steps): specialist 0.185 / severity 0.192 on 800 rows; predicts ~one class.
- `xlm_roberta_large` (step 0): specialist 0.035 / severity 0.269 on 800 rows (n small, severity classes 5-6 each).
- Neither is a trained model. **No checkpoint reproduces 89.9% / 88.0%.** The severity accuracy of this repo's data is dominated by the majority class (0.9559), **flagged prominently**.
- Leakage/overlap: none found in `dataset_improved` (seed groups, 0 shared texts). Duplicates: 0 in improved; 960 exact duplicate texts in `clinical_triage_hinglish.csv`.
- Split not changed; no checkpoint cherry-picked.
