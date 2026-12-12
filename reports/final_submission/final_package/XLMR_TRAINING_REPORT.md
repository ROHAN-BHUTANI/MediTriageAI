# XLM-R-base Fine-tuning: Training Report (2026-12-12)

Status: **completed; exploratory single-seed result.** Details of feasibility: `XLMR_FEASIBILITY_REPORT.md`.

## Model
- **Pretrained** `xlm-roberta-base` (from the local Hugging Face cache) + `XLMRobertaForSequenceClassification` head (randomly initialised, 7 outputs). The result is a **fine-tuned** model; it is not trained from scratch.
- Existing tokenizer of the same model (SentencePiece), max length 64 tokens (0 train/dev texts truncated).
- The old checkpoint `results/xlm_roberta_large/checkpoint.pt` (untrained, step 0) was neither used nor modified. The TF-IDF artifacts were not modified.
- **Memory-driven choice (documented):** word-embedding matrix frozen; 85.65 M of about 278 M parameters trained (all encoder layers, layer norms, classification head). Reason: about 2.6 GB free RAM on a CPU-only machine. It is not the same as full fine-tuning and may change results.

## Task and policy
- Urgency only, **7 classes: U1–U5, INSUFF, OOS**, kept separate (nothing merged), exactly as the TF-IDF baseline. No specialist task.
- Labels are the existing lexicon-derived labels; unchanged. No new samples.
- Because the TF-IDF baseline used the same 7-class policy, comparisons use identical records. Rows with true INSUFF/OOS exist only in train and eval (dev has none).

## Data and leakage control
- v1.2 (`pilot_v1_2_style_balanced.jsonl`), split S2 (family-level). Train 2,532 documents / 45 families; dev 956 / 16; eval 1,404 / 25. Train class counts: U1 272, U2 488, U3 548, U4 528, U5 480, INSUFF 160, OOS 56.
- Training used train only. Checkpoint selection used dev macro-F1 only. S2 eval was scored **once**, after selection (`eval_xlmr.py` refuses a second run).
- All partitions were inspected during earlier dataset review: **exposed, not sealed.**

## Configuration
Seed 20261214; 3 epochs; AdamW, lr 2e-5, weight decay 0.01, linear schedule with 10% warm-up; batch 16 (no accumulation); gradient clipping 1.0; weighted cross-entropy with "balanced" class weights (same weighting idea as the TF-IDF baseline); CPU, fp32 (no CUDA, no mixed precision). torch 2.4.1+cpu, transformers 4.44.2, sklearn 1.8.0, Python 3.12.10. No hyper-parameter search; one configuration was run.

## Training log (dev macro-F1 over present classes)
| Epoch | Last-batch loss | Dev macro-F1 | Dev accuracy |
|---|---|---|---|
| 1 | 1.287 | 0.426 | 0.474 |
| 2 | 0.116 | 0.499 | 0.470 |
| 3 | 0.222 | **0.525** (selected) | 0.495 |
Wall time about 36 minutes on 12 CPU cores. Training loss falls far faster than dev F1 rises, which indicates strong fitting of the training families.

## Incident disclosed
Because of a launch mistake, two identical training processes (same seed and files) ran concurrently for part of the run. I stopped the later one; the earlier one finished. Both write the same output directory, so the log/checkpoint come from one process, but the concurrency also slowed the run. The result has not been re-run from a clean single launch; because CPU training is not bit-for-bit guaranteed, an exact re-run may differ slightly.

## Artifacts (`results/xlmr_base_hx_urgency/`, new directory)
`best_checkpoint.pt` (SHA-256 prefix be8086677b83), `config.json`, `manifest.json` (dataset/split hashes, versions), `train_log.json`, `train_stdout.log`, `selected.json`, `metrics_dev.json`, `metrics_eval.json`, and per-document predictions for both models and both partitions. Scripts: `scripts/xlmr/train_xlmr.py`, `scripts/xlmr/eval_xlmr.py`. A 10-step smoke-test directory `results/xlmr_base_hx_urgency_smoke/` is also left (config only).
Reproduce: `python scripts/xlmr/train_xlmr.py` then `python scripts/xlmr/eval_xlmr.py dev` and `... eval` (delete `metrics_eval.json` first to re-run, which would break the one-shot protocol).
