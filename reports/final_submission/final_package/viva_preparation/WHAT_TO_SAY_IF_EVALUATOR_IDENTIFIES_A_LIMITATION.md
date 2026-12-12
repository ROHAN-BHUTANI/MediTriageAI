# What to say if the evaluator identifies a project limitation

**Rule:** agree first, state the fact, say what it does and does not affect, name the next step. Never defend a limitation as a strength, and never add a claim the report does not make.

| Limitation | What to say (2-3 sentences) | Do not say |
|---|---|---|
| **XLM-R training constraints** | "You are right. I trained on a CPU-only machine with limited free memory, for three epochs, about 36 minutes. It is an exploratory run, so I use it to compare against the baseline, not to claim a final model." | "It was fully optimised." |
| **Frozen embeddings** | "Yes, I froze the word-embedding matrix, about 192 million of 278 million parameters, so 85,650,439 were trained. That was a memory choice. I did not measure its effect, so I cannot say whether unfreezing would help Hinglish." | "Freezing improves stability." |
| **Single seed** | "Correct, one seed and one configuration. So I cannot separate the model's effect from training randomness. I treat the score as a single exploratory observation; several seeds are my first next step." | "The result is stable." |
| **Duplicate training process** | "I started two identical processes by mistake and stopped one; the other finished. Same seed and settings, but I did not re-run cleanly and cannot prove there was no interference, so I disclosed it in the report." | "It had no effect." |
| **Under-triage** | "Yes: 30.0% of urgent evaluation documents were predicted less urgent by XLM-R and 35.7% by TF-IDF. Neither is safe as a triage component. That is why the emergency warning is a separate rule and why I make no safety claim." | "30% is acceptable for a prototype." |
| **INSUFF predicted as U1** | "Yes, 66 of 160 insufficient-information documents were predicted U1. They come from three families, mostly third-person wording. My hypothesis is a data shortcut, but I did not test it. It shows a real failure mode of the model." | "That is a labelling artefact only." |
| **Exposed evaluation partitions** | "Correct. I inspected dev and eval during dataset review, so there is no sealed test. I did not tune on eval and scored it once, but the numbers are development diagnostics. A new independent sealed set is needed." | "Eval is a clean held-out test." |
| **No clinical or native-speaker validation** | "Right. Labels follow my lexicon, and Hindi and Hinglish text was checked only by automated rules. No clinician or native speaker has reviewed it, so I claim nothing about clinical correctness or natural language quality." | "The labels are clinically accurate." |
| **Two application tracks differ** | "They are separate. Track A, Streamlit, uses the Hindi-English synthetic data with a TF-IDF baseline and a rule-based warning; its XLM-R tabs use an untrained checkpoint. Track B, FastAPI and React, is an English emergency-department model with LightGBM whose Hindi output is lexicon re-rendering. Neither loads my fine-tuned XLM-R." | "The app uses the fine-tuned model." |

**If you do not know:** "I did not measure that. I would test it by ..." (one concrete experiment). Do not guess.
**Closing line for any limitation:** "That is why the report presents this as an exploratory research prototype, not a validated system."

## Addendum: Response Explanation layer
| Limitation | What to say | Do not say |
|---|---|---|
| **LLM part not tested live** | "Correct. I had no API key, so the optional provider call has not been run against a real service. The offline template path and the safety checks are tested, using a fake provider for the LLM step. I describe the LLM step as implemented but unverified." | "The generative AI works." |
| **Hindi/Hinglish templates unreviewed** | "Yes. I wrote those templates for the demo and no native speaker has reviewed them, so their wording may be unnatural. The warning meaning is copied from fixed text, not generated." | "The Hindi is accurate." |
| **"Is the explanation layer improving anything?"** | "I make no such claim. It is an interface feature outside the evaluated experiments. It changes no metric and I have not measured any user or clinical benefit." | "It makes the system safer or more accurate." |
