# TriageSafe — Experiment Protocol

## Splits and roles
| Split | Rows | Used for |
|---|---|---|
| train | 292,652 | model fitting only |
| VAL-A (≈ half of val, patient-grouped) | 32,099 | early stopping, logit-adjust strength τ |
| VAL-B (other half) | 30,612 | conformal calibration + development reporting |
| test | 62,721 | **sealed**; scored once with `--final` |

## Experiment matrix (pod)
| Run | Flags | Question it answers |
|---|---|---|
| `fusion_la` (main) | defaults | full system |
| `text_only` | `--no-tabular` | do vitals help? |
| `plain_ce` | `--tau 0 --gamma 0` | does the imbalance/ordinal loss help? |
| `no_langaug` | `--lang-aug 0` | does multilingual augmentation help? |
| `fusion_la_s43`, `_s44` | `--seed` | seed variance → confidence intervals |

Then: `ts_conformal.py` on `fusion_la/probs_english` and `fusion_la/probs_mixed`; finally `--final` for every run.

## Primary metrics
Macro-F1, balanced accuracy, QWK, **critical under-triage rate** (S1/S2 predicted less urgent than S2),
flag rate/precision at each α. Accuracy is reported but never primary.

## Claims the paper may make (and may not)
May: guarantee holds on average over calibration draws; subgroup gaps exist and Mondrian calibration reduces the arrival-mode gap; language shift hurts English-only models.
May NOT: "clinically safe", "novel" without a systematic literature check, any multilingual claim about *real* patient speech, any number not produced by `ts_make_tables.py`.

## Pre-submission checklist
- [ ] Native Hindi speaker reviews `LEXICON`; set `LEXICON_REVIEWED = True`
- [ ] Pod runs done, seeds aggregated, `--final` run once
- [ ] Systematic novelty search (Google Scholar / PubMed / arXiv: "conformal risk control" + triage/ESI)
- [ ] Verify every `[verify]` reference in `paper/triagesafe.tex`
- [ ] Ask a clinician to sanity-check the S1/S2 "critical" definition and the α values
