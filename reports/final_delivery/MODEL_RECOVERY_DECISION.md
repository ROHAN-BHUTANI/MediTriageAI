# Model Recovery Decision

## Question
Which checkpoint, if any, produced the submitted report's ~89.9% (specialist) / ~88.0% (severity) validation accuracy?

## Search performed (local, read-only)
- Every `.pt/.pth/.safetensors/.ckpt/pytorch_model.bin` >1 MB under Desktop, Downloads, Documents.
- Checkpoint structure inspected with `torch.load(mmap=True)` (keys/shapes only).
- `results/**/metrics.json`, `forensic_correction_report.md`, git history of `results/`, `docs/`, `reports/`.
- Grep for 89.9 / 0.899 / 17,996 across md/json/txt/csv/yaml (matches were unrelated or viva documents written in this project).

## What exists

| Checkpoint | Evidence | Usable as the submitted model? |
|---|---|---|
| `results/emergent_path_triage/checkpoint.pt` (1.1 GB) | epoch 0, **step 25**, 800 rows; matrix 250,041x768 (39 added tokens); 13 specialist + 5 severity; spec acc 0.185 / sev acc 0.192, predicts ~one class | **No.** Smoke run. Its own forensic report marks local metrics invalid |
| `results/xlm_roberta_large/checkpoint.pt` (1.1 GB) | epoch 0 step 0; base-size 768-d despite name; specialist acc 0.035, severity acc 0.269 (n=800 smoke) | **No.** Untrained; folder name contradicts the architecture. SHA-256 verified = `4479b86d...cc` (matches its `.sha256` file) |
| `results/baseline_experiment_a`, `results/smoke_test` | 1,000-sample / 1-epoch runs, 250,002 rows (no added tokens) | **No.** MIMIC-IV-ED text baselines; credentialed data, not Hinglish |
| `results/mm/**`, `results/mm_agefree/**` (~100 `.pt`) | MC-MED multimodal research seeds | **No.** Different task and credentialed-data derivatives; must not be used in a public demo |
| DGX `best_model.pt` (epoch 8) / `checkpoint_latest.pt` (epoch 10) | Cited in `forensic_correction_report.md` (spec acc 0.9398-0.9478, sev acc 0.8931-0.9019 on 8,165,661 rows) | **Absent from this machine** ("UNRESOLVED ON LOCAL DISK"). Different dataset, 13 classes: still not the 10-department report model |

## Result
- **Branch C (original checkpoint recoverable): not satisfied.** Nothing local reproduces 10 departments, 7 tokens, 17,996 rows, or 89.9% / 88.0%.
- Even the DGX run described in-repo is 13-class on 8.1M rows, so retrieving it would not by itself reproduce the report.
- **Branch A (train a new labelled demo model): not justified.** See `LABEL_QUALITY_AND_BASELINE_AUDIT.md`: severity labels are regex-made and 96% one class; department labels are weakly learnable from the templated input (TF-IDF macro-F1 0.16-0.25). A model that "trains successfully" would still not be a meaningful classifier, and a high severity accuracy would only restate the majority baseline.
- **Branch B (research-demonstration mode): chosen.** The prototype shows real tokenizer, token IDs, anchors, embeddings, architecture, logits and softmax from the smoke checkpoint, labelled "mechanics only, NOT a trained classifier", plus clearly labelled illustrative examples.

## Still open (needs the user)
1. Retrieve the DGX checkpoints and `meditriage/data/processed/dataset.parquet` if they still exist, then re-evaluate with a fixed protocol.
2. Locate the exact 17,996-row file behind the submitted report (not in this repo).
3. Until then the report's 89.9% / 88.0% are **unverified and must be disclosed as such**.
