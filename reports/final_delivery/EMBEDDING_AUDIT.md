# Embedding Audit

Tool: `python scripts/inspect_embeddings.py [--checkpoint PATH]` (real tokenizer + real weights; output in `embedding_inspection/` for the prototype checkpoint and `embedding_inspection_emergent_smoke/` for the other).

| Item | Finding | Evidence |
|---|---|---|
| Variant | `xlm-roberta-base` (12 layers, 768-d, ~278M params) | checkpoint `backbone_name`; matrix width 768 |
| Tokenizer | HF `xlm-roberta-base` + `tokenizer.add_tokens` | `src/vocab_injection.py` |
| Vocab | 250,002 -> 250,041 (+39) | checkpoint matrix shape |
| Added tokens | 39 spelling variants from `_VARIANT_TABLE` (e.g. `bhut`=250014, `darad`=250017, `tabiyat`=250019) | inspector report |
| Report's 7 tokens | only `bhut, darad, tabiyat` are among the 39; `drd, bkar, shans, shikayat` are **not** added; 3 report anchors (pain/fever/breath) are not used | `report_tokens` table |
| Resize | `model.resize_token_embeddings` (in `inject_vocabulary_and_init_embeddings`) | source |
| Init | anchor-row clone, **only when the anchor is an original single token**: 7 of 39 rows anchored; 32 keep HF resize init (anchor is multi-piece or itself added) | inspector: `n_anchored=7` |
| Step-0 evidence | anchored rows have cosine 1.0000 to init in `xlm_roberta_large` checkpoint (nothing trained) | report.json |
| Trainability | embeddings in the same AdamW group as the encoder (config `encoder_lr 2e-5`, head lr 1e-4); no freezing found in `src/model.py` | config + source (not verified by a trained run) |
| Pooling | `[CLS]` = `last_hidden_state[:,0,:]` | `src/model.py:66` |
| Heads | `Dropout(0.1)` -> `Linear(768,13)` and `Linear(768,5)` (report shows 768->256->ReLU: mismatch) | source + state dict |
| Loss / optimizer | Masked Focal Loss gamma 2.0, alpha 1.0, beta 1.2, `ignore_index=-1`; AdamW, 10 epochs, early stop | frozen spec + `configs/production_xlm_roberta.yaml` |
| Frozen vs fine-tuned | cannot be established for the report's model (no trained checkpoint) | - |

Cosine similarity of added tokens to their anchors and norms are in `embedding_inspection/report.json`; PCA figure `embedding_inspection/pca.png`. At step 0 the PCA shows custom points sitting on their anchors, which is a property of initialisation, not learned semantics.
