# XLM-R-base Fine-tuned vs TF-IDF: Results (exploratory)

Same 7-class urgency task, same records, same S2 partitions. TF-IDF word model was recomputed with the fixed config (dev 0.489 / eval 0.537 reproduced exactly). Synthetic AI-authored data; labels lexicon-derived; **dev and eval are exposed, not sealed.** One seed, one configuration. Source: `results/xlmr_base_hx_urgency/metrics_{dev,eval}.json`.

## Headline
| Metric | Split | XLM-R-base (fine-tuned) | TF-IDF word + LR |
|---|---|---|---|
| Macro-F1 (present classes) | dev (n=956; 5 classes) | **0.525** [0.366–0.647] | 0.489 [0.333–0.599] |
| Macro-F1 | eval (n=1,404; 7 classes) | **0.625** [0.508–0.706] | 0.537 [0.415–0.609] |
| Macro-F1, U1–U5 rows only | eval | 0.572 | 0.521 |
| Balanced accuracy | dev / eval | 0.524 / 0.626 | 0.519 / 0.514 |
| Accuracy | dev / eval | 0.495 / 0.571 | 0.464 / 0.502 |
CIs: 300 family-level bootstrap resamples (16 dev, 25 eval families); they **overlap** between the two models. The dev gain (0.036) is well inside the noise; the eval gain (0.088) is suggestive, not established. No significance test, single seed.
Part of the eval gain comes from INSUFF/OOS (OOS recall 0.981 vs 0.519), which dev cannot test. On U1–U5 rows alone the gap is 0.051.

## Per-class eval (precision / recall)
| Class | XLM-R | TF-IDF |
|---|---|---|
| U1 | 0.379 / 0.519 | 0.630 / 0.481 |
| U2 | 0.482 / 0.567 | 0.447 / 0.486 |
| U3 | 0.504 / 0.373 | 0.401 / 0.380 |
| U4 | 0.563 / 0.741 | 0.478 / 0.557 |
| U5 | 0.755 / 0.699 | 0.528 / 0.648 |
| INSUFF | 0.964 / 0.500 | 0.646 / 0.525 |
| OOS | 0.944 / 0.981 | 1.000 / 0.519 |

XLM-R eval confusion (rows = true; U1 U2 U3 U4 U5 INSUFF OOS):
U1 81 41 6 4 24 0 0 · U2 25 161 83 14 1 0 0 · U3 36 101 121 52 11 3 0 · U4 4 13 27 157 11 0 0 · U5 2 10 0 52 151 0 1 · INSUFF 66 8 3 0 1 80 2 · OOS 0 0 0 0 1 0 51.
Notable failure: **66 of 160 INSUFF (insufficient-information) documents were predicted U1 (most urgent)**; that is a safe-side error for urgency but wrong information handling.

## Critical under-triage (project definition, not clinician-validated)
Urgent = true U1/U2. "Any" = predicted U3–U5. "Severe" = predicted U4/U5. Document-level; only 2–7 families behind each urgent class.
| Split | Model | n urgent | Any | Severe | Urgent predicted INSUFF/OOS |
|---|---|---|---|---|---|
| dev | XLM-R | 344 | 0.215 | 0.023 | 0.017 |
| dev | TF-IDF | 344 | 0.279 | 0.151 | 0.006 |
| eval | XLM-R | 440 | **0.300** | 0.098 | 0.000 |
| eval | TF-IDF | 440 | 0.357 | 0.155 | 0.030 |
Even the fine-tuned model rates **30% of truly urgent eval documents as less urgent (U3–U5)**. It is not a safe triage component. U1 precision is low (0.379) because 66 INSUFF and 36 U3 documents are called U1.

## By language (eval macro-F1 over present classes; about 351 documents each)
| Language | XLM-R | TF-IDF |
|---|---|---|
| English | 0.614 | 0.504 |
| Hindi | 0.660 | 0.477 |
| Romanized Hindi | 0.549 | 0.537 |
| Hinglish | 0.666 | 0.603 |
Dev: XLM-R 0.501 / 0.543 / 0.499 / 0.538, TF-IDF 0.583 / 0.384 / 0.542 / 0.438 (English, Hindi, Romanized, Hinglish). The language ordering is inconsistent between dev and eval, and XLM-R is not uniformly better (TF-IDF is better on English dev). Each language slice shares the same families, so slices are not independent evidence. No cross-language transfer test was run (all languages were in training), so **cross-language generalisation is not demonstrated.**

## What this does and does not show
- Shows: a pretrained multilingual encoder fine-tuned on 45 synthetic families reaches a macro-F1 comparable to or somewhat above bag-of-words on exposed partitions, with a lower under-triage rate.
- Does not show: clinical safety; understanding of symptoms; generalisation beyond the authored lexicon (labels are a function of concept family and wording); superiority over TF-IDF at any stated confidence; consistency-learning (H1) benefit (**H1 was not implemented**).
- The training loss reached about 0.1–0.2 while dev macro-F1 stayed about 0.5: overfitting to families is likely.
