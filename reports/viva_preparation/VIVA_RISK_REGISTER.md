# Viva risk register

Ranked by (chance the committee asks) × (damage if you cannot answer). Scores 1-5. "Honest line" is what you can say without inventing anything.

**Read first.** The report is thin. The biggest risks are things it does not say, and one possible mismatch between the report and your own repository (Part 2 of `PERSONAL_IMPLEMENTATION_FACTS_TO_VERIFY.md`). Resolve R1-R4 before polishing slides.

| Rank | ID | Risk | Likelihood | Impact | Why it is a risk | What to do (before the viva) | Honest line (if asked) |
|---|---|---|---|---|---|---|---|
| 1 | R1 | **Data provenance and label source unknown in the report** | 5 | 5 | "17,996 medical case logs" suggests real data. Nothing says who labelled urgency or how. Repository files suggest synthetic Hinglish and rule-derived severity labels. | Settle A1-A6. Decide your exact wording. Never say "real patients" or "rural field data" without documents. | "The report does not document the source in detail. The data are [real / public corpus / synthetic, from ...]. Urgency labels came from [source]. That is a limitation because ..." |
| 2 | R2 | **Accuracy may not be meaningful (class imbalance, no baseline)** | 5 | 5 | 88.0% is meaningless if one severity class is ~88%+ of the data. No per-class results exist. | Compute class shares and the majority baseline. Produce a confusion matrix and macro-F1 from the same checkpoint. | "Accuracy alone is not enough. The majority-class rate is [x]; macro-F1 is [y]." |
| 3 | R3 | **Report and code may not match** (10 vs 13 departments, base vs large, tokens, anchors, heads, batch size) | 4 | 5 | Repository artefacts differ from the PDF. A committee member with code access, or a sharp question, exposes this. | Identify the exact run behind 89.9/88.0. Write down every difference. | "The report is a short summary. The run behind the numbers used [config]. Where the report differs, the code is the reference, and I should have documented it." |
| 4 | R4 | **Leakage in the validation split** | 4 | 5 | No split method stated; augmented/templated text can put near-copies on both sides. | Answer B1-B4. If unsure, run a duplicate check train vs validation and report it. | "The split was [method]. I [did / did not] check near-duplicates. If it was a random row split, validation accuracy may be optimistic." |
| 5 | R5 | **Only three of seven tokens anchored** | 5 | 3 | Visible on the page. | Answer C7, C8. | "The report shows three illustrative mappings; the other four were [handled as ...]. [or: I cannot confirm from the report; here is the code.]" |
| 6 | R6 | **"Warm start improves convergence / prevents loss spikes" without evidence** | 4 | 4 | It is a causal claim with no ablation or curve. | Find loss curves; if you have no ablation, say so. | "I believed anchoring would help; I did not run a controlled ablation, so I cannot claim it improved results." |
| 7 | R7 | **Text/figure inconsistency on heads (linear vs 768→256→ReLU)** | 4 | 3 | Two descriptions of the same component. | Answer D1. | "The figure is the more detailed description: [it is correct / the text is a simplification]." |
| 8 | R8 | **Loss weight 1.2 unjustified; loss type unstated** | 5 | 3 | Standard viva question. | Answer D3, D4. | "1.2 is a manually chosen modest emphasis on severity. I did not tune or ablate it." |
| 9 | R9 | **Dates inconsistent** | 4 | 3 | Three ranges, same document. Easy credibility hit. | Confirm real dates (F1). Prepare a one-sentence correction. | "That is an inconsistency in my write-up. The correct dates are ..." |
| 10 | R10 | **"Real-time dashboard" and "CPU-safe/low-latency" claims unsupported** | 4 | 4 | No numbers, no screenshots. "Mock simulation profiles". | Collect E1-E5 evidence, or retreat to what is true: training console monitor; no measured latency. | "The `rich` display was a training monitor. I did not benchmark production latency." |
| 11 | R11 | **Clinical safety and deployment questions** | 5 | 4 | A triage model with only accuracy and no false-low-urgency analysis. | Prepare the safety answer (question bank, Section K). | "Not deployable. Research prototype. No clinical validation. A false-low urgency prediction is the dangerous error and I have not measured it." |
| 12 | R12 | **"Multilingual" overstates scope** | 3 | 3 | Title says multilingual; work is Hinglish + English. | Say "Hinglish-English code-mixed". | "The base encoder is multilingual; my contribution and evaluation concern Hinglish-English only." |
| 13 | R13 | **Five urgency classes and ten departments undefined** | 5 | 3 | Basic factual gap. | Fill A5-A6 and keep a one-page label sheet. | Say the exact classes only if you can show the source. |
| 14 | R14 | **No baseline or uncertainty** | 5 | 3 | Standard evaluation question. | If time permits, a TF-IDF + LR baseline and a no-new-tokens run on the same split. If not, name it as future work. | "No baseline comparison was done in this report. That is the main weakness of the evaluation." |
| 15 | R15 | **"Industrial" interaction is with an internal research group; mentor = faculty guide** | 3 | 2 | Question about independence and industry exposure. | Prepare a factual description of MLRG's role. | Describe MLRG factually; do not embellish. |
| 16 | R16 | **Report hygiene: "Company Name" template residue, future tense in declaration, no references, no table of results** | 3 | 2 | Looks careless. | Ask whether a corrected copy is allowed; bring a one-page erratum. | "Template text was left in. I can submit a corrected page." |
| 17 | R17 | **"Phonetic" tokens never defined** | 3 | 2 | Term used loosely. | Prepare: tokens are Roman-script spellings of Hindi words; no phonetic algorithm unless you used one. | Say what you actually did. |
| 18 | R18 | **Catastrophic disruption of pretrained representations** | 3 | 2 | Likely question. | Know the parameter arithmetic (7 rows of 768 values). | "Only the new rows are new; the pretrained rows are unchanged at the start." |

## If you find the data are synthetic or the labels rule-derived
- This is a limitation, not the end of the project. Say: what the data are, why they were used (no access to labelled real Hinglish clinical text), what that means (results show the pipeline works on this data, not that it works on patients).
- Remove words like "case logs", "patient inputs", "rural" from your spoken description unless true.
- Do not hide it from the committee. A discovered omission costs far more than a disclosed limitation.

## If you find report and code differ
- Do not change the story to match whichever is more impressive.
- Present: "The report describes X. The code that produced the numbers does Y." Then explain which numbers come from which.
- Ask your mentor whether a corrected copy or a short erratum is permitted.

## If you cannot recover a fact before the viva
- Say: "I do not have that detail documented; I cannot answer reliably." Then say how you would find it. That is a credible answer. Guessing is not.
