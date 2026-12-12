# Viva question bank (58 questions)

**How to use.** For each question: say the short answer aloud; have the deeper answer ready; expect the follow-up; do the "Verify" step before the viva.

**Rules.**
- Text in `[square brackets]` is a blank you must fill from your own code or logs. If you cannot fill it, say "I did not record that" instead.
- I have not written any implementation fact that the report does not state. "Report:" means the submitted PDF says it; "General:" means standard ML knowledge, not a claim about your code.
- IDs like (C2) point to `PERSONAL_IMPLEMENTATION_FACTS_TO_VERIFY.md`.

---

## A. Project motivation and objectives

**Q1. What problem does MediTriageAI solve?**
- **Say:** "Patients often describe symptoms in informal Hindi-English Roman-script text, such as 'drd ho rha hai'. Standard tokenizers fragment such words. The project builds a model that reads this text and predicts two things at once: which specialist department and how urgent."
- **Deeper:** Report p.9: informal examples; two outputs (10 departments, 5 urgency levels); one shared encoder. Say it is a research prototype.
- **Follow-up:** "Who is the user and what decision does it support?"
- **Verify:** the intended user/setting you had in mind [A1, E4].

**Q2. What were your objectives, and which did you achieve?**
- **Say:** "Four: build the data pipeline, extend the tokenizer for Hinglish slang, anchor the new tokens to pretrained meanings, and build a dual-head model. The report shows these were implemented and gives validation accuracies of about 89.9% and 88.0%."
- **Deeper:** Report p.8 lists the five responsibilities (pipeline, tokenizer modification, semantic anchoring, dual-head architecture, live dashboard).
- **Follow-up:** "Which objective is the least evidenced?"
- **Verify:** be ready to say "the effect of anchoring and the evaluation depth".

**Q3. Why triage and why Hinglish?**
- **Say:** "Triage errors have consequences, and a large share of Indian users write in code-mixed Roman-script Hindi-English, which English-only tools handle poorly."
- **Deeper:** this is motivation, not a result; the report gives no usage statistics. Do not quote any.
- **Follow-up:** "Do you have evidence that real patients write like this?"
- **Verify:** where your examples came from (A1, A3, A9).

**Q4. What is novel about it?**
- **Say:** "I would not claim novelty. It combines known ideas: vocabulary expansion, embedding warm-start, a shared encoder with two heads. My contribution is applying them to Hinglish triage text and implementing the pipeline."
- **Deeper:** no comparison with prior work is in the report; there is no reference list. Name XLM-R (Conneau et al. 2020) as the base.
- **Follow-up:** "Then what did you actually learn or show?"
- **Verify:** which papers you read (F4).

---

## B. Dataset and preprocessing

**Q5. Where did the 17,996 logs come from?**
- **Say:** "[A1: exact source.] The report does not document provenance in detail; that is a gap in the report."
- **Deeper:** if real: consent/de-identification (A2). If synthetic or generated: say so and how (A3).
- **Follow-up:** "So are these real patients?"
- **Verify:** A1-A3. **Do not say "real patients" unless documented.**

**Q6. Who labelled the departments and urgency levels?**
- **Say:** "[A4.] The report does not state the labelling process."
- **Deeper:** possibilities (clinician, rule, source metadata, model) have different implications: only clinician labels support clinical claims; rule-derived labels make accuracy partly a measure of how well the model imitates the rule.
- **Follow-up:** "What was the inter-annotator agreement?"
- **Verify:** A4; if none, say "none measured".

**Q7. What are the five urgency levels?**
- **Say:** "[A6: list in order, say whether 1 is most urgent, say what they are based on.] The report names them only as Level 1 to Level 5 and does not define them."
- **Deeper:** do not say "ESI" unless your labels follow it and you can show the mapping.
- **Follow-up:** "What are the class counts?"
- **Verify:** A6, B6.

**Q8. List your ten departments.**
- **Say:** "[A5: the ten.] The report's figure shows GP, Cardio and Derm as examples."
- **Deeper:** counts per department; how the label was assigned.
- **Follow-up:** "Is it ten or thirteen?" (only if your code says otherwise; see Part 2 of the facts file).
- **Verify:** A5, C1.

**Q9. How did you split the data?**
- **Say:** "[B1.] 15,996 for training and 2,000 for validation, 11% held out. The report does not state the splitting method."
- **Deeper:** random row split vs grouped split; if the data contain several variants per source case, a row split can leak.
- **Follow-up:** "How do you know validation was not contaminated?"
- **Verify:** B1, B2, B4.

**Q10. What preprocessing did you apply?**
- **Say:** "[Describe from your code.] The report describes ingesting, cleaning and formatting the logs, and padding to 64 tokens (figure)."
- **Deeper:** lower-casing, whitespace, duplicates, empty rows; what "formatting" meant.
- **Follow-up:** "Did you remove duplicates?"
- **Verify:** data script (A7).

---

## C. Hinglish and multilingual NLP

**Q11. What is Hinglish?**
- **Say:** "Hindi and English mixed in one sentence, written in Roman letters, with informal spellings: 'bukhar' may appear as 'bkar'."
- **Deeper:** no standard spelling; many variants per word; code-switching inside a clause.
- **Follow-up:** "Why not transliterate to Devanagari?"
- **Verify:** be able to say why you kept Roman script [your reason].

**Q12. Does XLM-RoBERTa already understand Hinglish?**
- **Say:** "It is trained on many languages including Hindi, and its pre-training data include some romanised text, I believe, so it may know some of it. [Verify this claim before saying it.] My report assumes that informal spellings are poorly handled, and it shows no measurement of how well the unmodified model does."
- **Deeper:** this is the central weakness of the motivation: "Standard tokenizers fail" is asserted, not shown. The proper test is the same model without the added tokens.
- **Follow-up:** "Then how do you know your change helps?"
- **Verify:** C9, C12.

**Q13. Is the system "multilingual"?**
- **Say:** "The encoder is multilingual. My work and evaluation concern Hinglish plus English only; I did not test any other language."
- **Deeper:** the title overstates; "cross-lingual representation alignment" in the skills section is not measured.
- **Follow-up:** "Would it work for Tamil or Bengali?"
- **Verify:** nothing; just do not claim it.

**Q14. How did you handle spelling variants such as 'darad', 'dard', 'drd'?**
- **Say:** "Seven were added as tokens: drd, bkar, shans, bhut, darad, tabiyat, shikayat. Three were anchored to English meanings: drd→pain, bkar→fever, shans→breath. [C7: what about 'darad' and the other three?] Variants outside this list are not covered."
- **Deeper:** a seven-token list cannot cover the variation of real Roman-script Hindi; coverage should be measured.
- **Follow-up:** "How would you scale this?"
- **Verify:** C7, C8.

---

## D. XLM-RoBERTa architecture

**Q15. Describe XLM-RoBERTa.**
- **Say:** "A Transformer encoder pre-trained by masked language modelling on about a hundred languages. The base model has 12 layers and hidden size 768. A shared subword vocabulary of about 250,000 pieces is used."
- **Deeper:** self-attention, positions, masked LM objective; Concept guide 1.
- **Follow-up:** "How many parameters?"
- **Verify:** C1 (base or large).

**Q16. Base or large? How do you know?**
- **Say:** "The report's diagram says xlm-roberta-base, and d_model = 768 matches base. [C1: confirm from your code.]"
- **Deeper:** large is 1024-d.
- **Follow-up:** "Why base?"
- **Verify:** C1; [reason: compute, time].

**Q17. Why is the representation 768-dimensional?**
- **Say:** "That is the hidden size of XLM-RoBERTa-base. Each token position outputs a 768-number vector."
- **Deeper:** heads take 768 inputs; the figure shows 768→256→classes.
- **Follow-up:** "Where does the 256 come from?"
- **Verify:** D1.

**Q18. Did you fine-tune the whole encoder?**
- **Say:** "[D5.] The conclusion says 'fine-tuning'. The report does not say which layers were trained."
- **Deeper:** full fine-tuning vs frozen layers vs heads only; embedding rows for new tokens must be trainable for anchoring to matter.
- **Follow-up:** "What learning rate?"
- **Verify:** D5, D6, C10.

---

## E. Tokenizer expansion

**Q19. Why not use a standard multilingual model without changing its tokenizer?**
- **Say:** "Because informal spellings are cut into several small fragments, and I wanted common clinical words to be single pieces with a meaningful starting vector. I did not run the comparison without the change, so I cannot claim it is necessary."
- **Deeper:** possible benefits: shorter sequences, consistent representation. Possible costs: unseen-token training, brittleness to other spellings. The fair test is an ablation (C12).
- **Follow-up:** "Do you have that ablation?"
- **Verify:** C9 (tokenizer printout), C12.

**Q20. Were the tokens added to the tokenizer vocabulary or substituted in preprocessing?**
- **Say:** "[C2.] The report says they were injected into the dictionary lookup table (Eq. 3.1), i.e. added to the vocabulary."
- **Deeper:** if added: ids at the end, matched before subword splitting; if substituted: text-level replacement, no new embedding rows.
- **Follow-up:** "What is the new vocabulary size?"
- **Verify:** C2, C3.

**Q21. Did you resize the model's embedding matrix?**
- **Say:** "Yes; the figure shows a 'Resized Token Matrix'. [C4: when, and the exact resize call.]"
- **Deeper:** 250,002 × 768 for base; seven new rows add 5,376 numbers [verify row count].
- **Follow-up:** "What happens if you add tokens but do not resize?"
- **Verify:** C3, C4.

**Q22. How many tokens did you add and how were they chosen?**
- **Say:** "Seven. [C8: how chosen.]"
- **Deeper:** frequency-based selection, manual selection from the data, or from a list of common slang.
- **Follow-up:** "Why these seven and not seventy?"
- **Verify:** C8.

**Q23. How do added tokens behave inside longer words?**
- **Say:** "[C2 / tokenizer settings.] General: by default, added tokens are matched as substrings before the subword model, which can split words oddly unless configured to match whole words only."
- **Deeper:** test with 'drdnak' or 'bhutan'-like strings (do not claim results you did not run).
- **Follow-up:** "Did you test that?"
- **Verify:** run a quick test.

---

## F. Warm-start semantic anchoring

**Q24. How did you choose the semantic anchors?**
- **Say:** "[C8.] The report shows pain, fever and breath for three tokens."
- **Deeper:** meaning-equivalent English words with single-token embeddings are the simplest choice.
- **Follow-up:** "Why English anchors for a Hindi word?"
- **Verify:** C6, C8.

**Q25. How were the new embedding rows initialised?**
- **Say:** "[C5.] The report says new tokens default to random vectors; then three were overwritten with copies of anchor rows."
- **Deeper:** new rows are initialised, not uninitialised; the library default differs between versions.
- **Follow-up:** "And the other four?"
- **Verify:** C5, C7.

**Q26. What exactly does 'cloning' mean here?**
- **Say:** "Copying the 768-number vector of the anchor token into the new token's row, so at step 0 'drd' behaves like 'pain'."
- **Deeper:** it is a copy, not a link; after training steps the rows diverge. If an anchor word is several subwords, you must either copy one or average them [C6].
- **Follow-up:** "Does 'pain' map to a single token?"
- **Verify:** C6.

**Q27. How did you prevent catastrophic disruption of pretrained representations?**
- **Say:** "Existing rows are untouched; only seven new rows are new (7 × 768 = 5,376 numbers [check row count]), and they start from meaningful vectors rather than noise. Fine-tuning then adjusts everything. I did not measure disruption separately."
- **Deeper:** the inputs change for sentences containing the new words (different token sequence), which the encoder never saw in pre-training; fine-tuning adapts.
- **Follow-up:** "Did performance on other text change?"
- **Verify:** C10, C12.

**Q28. Did anchoring help? Show me.**
- **Say:** "[C12.] The report claims it helps prevent loss spikes and speed convergence. I do not have a controlled comparison in the report, so I cannot claim a measured benefit."
- **Deeper:** the right experiment: same seed and data, with and without anchoring, loss curves and final metrics.
- **Follow-up:** "So the claim is unsupported?"
- **Verify:** any loss curves (D9).

---

## G. Multitask learning

**Q29. Why two heads on one encoder instead of two models?**
- **Say:** "One forward pass gives both answers, parameters are shared, and both tasks depend on understanding the symptom text. I did not compare with two separate models."
- **Deeper:** potential for negative transfer; single-task baselines are the control.
- **Follow-up:** "Did multitask help either task?"
- **Verify:** none exists in the report.

**Q30. What happens if the tasks conflict?**
- **Say:** "The shared encoder receives opposing gradients, and one task can degrade. I did not measure conflict. I would check by comparing single-task and multitask results."
- **Deeper:** mitigations: loss weighting, uncertainty weighting, gradient projection.
- **Follow-up:** "Could department help urgency?"
- **Verify:** D9.

**Q31. Are the heads independent?**
- **Say:** "Yes: separate weights; only the encoder and input are shared."
- **Deeper:** the text says linear heads, the figure shows 768→256→ReLU→classes [D1].
- **Follow-up:** "Why a hidden layer?"
- **Verify:** D1.

**Q32. Why is the department head 10-way and the urgency head 5-way?**
- **Say:** "Ten departments and five urgency levels are the label sets of the data."
- **Deeper:** [A5, A6].
- **Follow-up:** "Is urgency ordinal? Did you use an ordinal loss?"
- **Verify:** D3, A6. General: plain cross-entropy ignores the order, so predicting Level 5 for a true Level 1 costs the same as Level 2.

---

## H. Loss function

**Q33. Write your loss and explain each term.**
- **Say:** "L_total = 1.0·L_spec + 1.2·L_sev; the first is the department loss, the second the urgency loss; each is [D3: cross-entropy?] over its head's logits."
- **Deeper:** Concept guide 11-12.
- **Follow-up:** "Why is severity weighted 1.2?"
- **Verify:** D3.

**Q34. Why is severity weighted 1.2?**
- **Say:** "[D4.] It is a modest manually chosen weight to emphasise urgency, since urgency errors matter more. I did not tune or ablate it."
- **Deeper:** it multiplies that task's gradient by 1.2 at the encoder; it is a hyperparameter.
- **Follow-up:** "What if you used 5.0?"
- **Verify:** D4.

**Q35. Why not learn the weights automatically?**
- **Say:** "Fixed weights are simple and reproducible. Learned weighting is a reasonable extension; I did not try it."
- **Deeper:** uncertainty weighting (Kendall et al.), GradNorm.
- **Follow-up:** "Would it change results?"
- **Verify:** none.

**Q36. What does 'custom gradient scalar weights' mean?**
- **Say:** "Scalars that multiply each task's loss, so they scale that task's gradient. They are loss weights."
- **Deeper:** wording is loose; the scalars are on the loss, not directly on gradients.
- **Follow-up:** "Do they sum to one?"
- **Verify:** none. (1.0 + 1.2 = 2.2; no normalisation is stated.)

---

## I. Training and validation

**Q37. What were your training settings?**
- **Say:** "[D6.] The report gives only the figure's batch size 8 and MAX_LEN 64; it does not state optimiser, learning rate, epochs or hardware."
- **Deeper:** fill in from your config of the run that produced the results [D7].
- **Follow-up:** "How long did it train, on what hardware?"
- **Verify:** D6, D7.

**Q38. How did you choose the best checkpoint?**
- **Say:** "[B3, B5.]"
- **Deeper:** if chosen on the validation set, validation accuracy is biased upward.
- **Follow-up:** "Is there an unseen test set?"
- **Verify:** B3, B4.

**Q39. How do you know the model did not overfit?**
- **Say:** "[D9: training vs validation loss.] The report shows no curves."
- **Deeper:** train/validation gap, early stopping, dropout.
- **Follow-up:** "How many seeds?"
- **Verify:** D9, B5.

**Q40. Was the result stable across runs?**
- **Say:** "[B5.] The report gives a single pair of numbers with '~'; I cannot state variability across seeds unless I have the runs."
- **Deeper:** with n = 2,000 the sampling error alone is about ±1.3 to 1.4 points (my arithmetic, ignoring seed variance).
- **Follow-up:** "Is a 1-point difference meaningful?"
- **Verify:** B5, B8.

---

## J. Evaluation and reported accuracy

**Q41. What does 89.9% / 88.0% mean?**
- **Say:** "Share of the 2,000 validation examples where the predicted department and the predicted urgency matched the label. The report gives these two numbers only."
- **Deeper:** need class balance, per-class recall, macro-F1.
- **Follow-up:** "What is the majority-class baseline?"
- **Verify:** B6, B7, B9.

**Q42. Is that good? Compared with what?**
- **Say:** "The report has no baseline, so I cannot say it is good. The first comparison I would add is the majority-class rate, then TF-IDF with logistic regression, then the same model without the added tokens."
- **Deeper:** "a robust baseline" in the conclusion refers to the model itself.
- **Follow-up:** "Then why did you write 'high validation performance'?"
- **Verify:** B6.

**Q43. How balanced are the classes?**
- **Say:** "[B6: give numbers.]"
- **Deeper:** if one urgency class dominates, accuracy is not informative.
- **Follow-up:** "What did you do about imbalance?"
- **Verify:** B6, D3.

**Q44. Where is your confusion matrix?**
- **Say:** "Not in the report. [If you have one, bring it.] The cell that matters is truly urgent predicted as less urgent."
- **Deeper:** Concept guide 15.
- **Follow-up:** "How many urgent cases were missed?"
- **Verify:** B7.

**Q45. How do you know the model generalises?**
- **Say:** "I do not have evidence of generalisation: the report evaluates on a single validation split from the same data. Generalisation would need a held-out test set from a different source."
- **Deeper:** distribution shift (other spellings, other hospitals, real patients).
- **Follow-up:** "What would convince you?"
- **Verify:** B4.

---

## K. Clinical relevance and safety

**Q46. Is 88% accuracy sufficient for emergency triage?**
- **Say:** "No. Accuracy does not measure the dangerous error. An emergency triage tool needs very high recall on urgent cases, which I have not measured. This is a prototype."
- **Deeper:** 12% error is large in a clinical setting; error type matters more than rate.
- **Follow-up:** "What recall would be acceptable?"
- **Verify:** nothing; do not quote a target you cannot justify.

**Q47. What is the cost of a false-low urgency prediction?**
- **Say:** "A genuinely urgent patient is placed lower in the queue and waits longer, with possible harm. It is the costliest error in triage; I have not measured how often it occurs."
- **Deeper:** over-triage wastes resources but is usually less harmful; hence severity weighting (1.2) is a modest nod to this.
- **Follow-up:** "Did you measure it?"
- **Verify:** B7.

**Q48. Can this system be deployed in a hospital today?**
- **Say:** "No. It has no clinical validation, no prospective evaluation, no safety analysis, and its labels and data provenance need documentation. It is a research prototype."
- **Deeper:** regulatory status, human oversight, auditability.
- **Follow-up:** "What would you need first?"
- **Verify:** none.

**Q49. Who is accountable for a wrong triage output?**
- **Say:** "A clinician must remain responsible. The model could at most support, not replace, a trained triage nurse or doctor."
- **Deeper:** human-in-the-loop design, logging.
- **Follow-up:** "How would the user see its confidence?"
- **Verify:** whether your code outputs probabilities.

**Q50. Does the model understand symptoms?**
- **Say:** "It learned statistical patterns between text and labels; it has no clinical reasoning. Missing context (vital signs, age, history) is not in the input described in the report."
- **Deeper:** the report mentions only text inputs.
- **Follow-up:** "Should vitals be added?"
- **Verify:** confirm the inputs [D6].

---

## L. Limitations and future work

**Q51. What are the main limitations of your work?**
- **Say:** "Five: undocumented data source and labelling; no baseline or ablation; accuracy-only evaluation; no test set or uncertainty; and no clinical validation."
- **Deeper:** plus the narrow seven-token vocabulary change, single split, and CPU/latency claims not measured.
- **Follow-up:** "Which would you fix first?"
- **Verify:** be consistent with your facts sheet.

**Q52. What would you do with another month?**
- **Say:** "Document the data and labels; compute class-wise metrics and a confusion matrix; add baselines and the no-new-token ablation; use a grouped test set; measure CPU latency."
- **Deeper:** [timeline].
- **Follow-up:** "In what order?"
- **Verify:** none.

**Q53. How would you validate with clinicians?**
- **Say:** "Have clinicians label a sample independently, measure agreement, compare model outputs with them and examine urgent-case errors."
- **Deeper:** inter-annotator agreement, error review.
- **Follow-up:** "How many cases?"
- **Verify:** none.

**Q54. How would you expand beyond seven tokens?**
- **Say:** "Build a frequency-based list of spelling variants from real text, group them by meaning, and evaluate coverage. A more robust alternative is training with spelling-noise augmentation."
- **Deeper:** character-level or subword-regularisation approaches.
- **Follow-up:** "Which would you try first?"
- **Verify:** none.

**Q55. What did you personally learn?**
- **Say:** "Tokenizer and embedding mechanics, multitask loss design, and, importantly, that a result needs baselines and class-wise metrics to be believable."
- **Deeper:** honest and specific.
- **Follow-up:** "What was hardest?"
- **Verify:** be genuine.

---

## M. Report and logistics

**Q56. Your report gives three different internship date ranges. Which is correct?**
- **Say:** "[F1.] That is an inconsistency in my write-up. The correct dates are [x], confirmed by [certificate/mentor]."
- **Deeper:** acknowledgement 1 Jun-15 Jul; responsibilities 15 Jun-30 Jul; certificate dated 30 Jul.
- **Follow-up:** "Why was it not caught?"
- **Verify:** F1.

**Q57. Tell me about the real-time dashboard.**
- **Say:** "[E1.] It used the Python `rich` library to show training progress in the terminal. It was a developer display for presentations, not a clinical interface."
- **Deeper:** report: "gradient convergence"; say what you actually displayed.
- **Follow-up:** "What overhead did it add?"
- **Verify:** E1.

**Q58. You claim CPU-safe and low-latency. Show the numbers.**
- **Say:** "[E2.] The report says 'mock simulation profiles'. I did not benchmark production latency." (Replace if you have measurements.)
- **Deeper:** needed: device, threads, batch, p50/p95, memory, model size.
- **Follow-up:** "Then why does the conclusion say low-latency?"
- **Verify:** E2, E3, E5.

---

## Difficult questions: one-line honesty reminders
- Never say "we validated" if you only evaluated.
- Never say "real patient data" unless documented.
- Never defend a number you cannot reproduce.
- If you disagree with the report's own wording, say so and correct it.
