# XLM-R-base Feasibility Report (2026-12-12)

Verdict: **feasible as a small CPU experiment.** No blocker. Nothing substituted.

| Item | Finding |
|---|---|
| GPU / VRAM | **None.** `torch.cuda.is_available() == False`; no `nvidia-smi`. |
| PyTorch / CUDA | torch 2.4.1+cpu, transformers 4.44.2, sklearn 1.8.0, Python 3.12.10. CPU-only build; no mixed precision. |
| CPU / RAM / disk | 12 logical cores; 15.7 GB RAM total, but only about 2.6–3.4 GB free when checked; 56.7 GB disk free. |
| Pretrained weights | `xlm-roberta-base` cached locally (`~/.cache/huggingface/hub/models--xlm-roberta-base`, 1.1 GB: `model.safetensors`, `sentencepiece.bpe.model`, `tokenizer.json`, config). `xlm-roberta-large` also cached; not used. |
| Internet | Reachable (HTTP 200 from huggingface.co); not needed. |
| Existing checkpoint | `results/xlm_roberta_large/checkpoint.pt`: `epoch 0`, `global_step 0`, `model_cls XLMRobertaLargeModel` but the backbone verified earlier as `xlm-roberta-base`. **Untrained step-0 export. Not used, not overwritten.** The folder name is misleading. |
| Existing training scripts | `src/` multilingual dual-head trainer (department + S1–S5); not used because it targets a different label set and was never run to a trained state. This experiment uses a new minimal script. |
| Data | `data/meditriageai_hx/pilot_v1_2_style_balanced.jsonl` (v1.2) with `splits_S2_family_map.json`. Labels are lexicon-derived and unchanged. |
| TF-IDF baseline | `scripts/hx/exp_baselines_s2.py` (word 1–2-gram + logistic regression, `class_weight=balanced`, fixed config, seed 20261214). Reused, unchanged, to compare on identical records. |

## Class support (documents; S2 family-level split)
| Partition | Docs | Families | U1 | U2 | U3 | U4 | U5 | INSUFF | OOS |
|---|---|---|---|---|---|---|---|---|---|
| train | 2,532 | 45 | 272 | 488 | 548 | 528 | 480 | 160 | 56 |
| dev | 956 | 16 | 104 | 240 | 300 | 208 | 104 | **0** | **0** |
| eval | 1,404 | 25 | 156 | 284 | 324 | 212 | 216 | 160 | 52 |

Dev has no INSUFF/OOS family, so INSUFF/OOS cannot influence checkpoint selection. Support behind each urgent class is small (2–7 families), so results are noisy.

## Compute estimate and memory decision
- Smoke test: 10 optimiser steps at batch 16, max length 64 took 16 s on CPU (about 1.6 s/step). Full plan: 3 epochs × 159 steps = 477 steps, about 13 minutes plus dev scoring.
- Full fine-tuning of all 278 M parameters needs about 4.5 GB for weights, gradients and Adam state, which exceeds the free RAM. **Documented memory-driven choice: the word-embedding block (about 192 M parameters) is frozen; all 12 transformer layers, the pooler-free classification head and layer norms train (about 86 M trainable).** This is not an architectural substitution; the model is still `xlm-roberta-base` plus a sequence-classification head.
- Max sequence length 64 tokens; the script records how many train/dev texts exceed it.

Proceeding with the smallest defensible run.
