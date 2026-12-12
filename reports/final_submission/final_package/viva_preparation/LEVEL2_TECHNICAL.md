# Level 2: Technical questions

Technical depth. Where a number appears it is taken from the saved metrics JSON or the report.

Every answer has: Spoken / Technical / Source / Follow-up. Report sections refer to `MediTriageAI_Final_Internship_Report.pdf`; code paths are relative to the repository root and were checked to exist.

## 1. Describe the XLM-R architecture you used.
- **Spoken:** A 12-layer multilingual transformer encoder, hidden size 768, with a small classification head on top for seven urgency classes. I started from the pretrained xlm-roberta-base weights.
- **Technical:** XLMRobertaForSequenceClassification: encoder, then dense layer, tanh, dropout and a 7-way linear output on the first-token representation. 278,049,031 parameters in total; 85,650,439 trainable because the word-embedding matrix is frozen.
- **Source:** `scripts/xlmr/train_xlmr.py`; `results/xlmr_base_hx_urgency/config.json`; report 3.5; Conneau et al. 2020.
- **Follow-up:** Why the first token? (It is the sequence-level position the pretrained head is designed to read; I did not test alternatives.)

## 2. How does tokenisation work and what goes wrong with Hinglish?
- **Spoken:** Text is cut into subword pieces from a fixed vocabulary. Informal Hinglish spellings get split into several meaningless pieces, which weakens the representation.
- **Technical:** Sentencepiece tokenizer, truncation at max length 64, dynamic padding. 'drd' splits into '▁dr' + 'd'. My vocabulary-extension code was a separate, earlier proposal; the reported fine-tuning run uses the standard tokenizer unchanged.
- **Source:** `scripts/xlmr/train_xlmr.py` (tokenisation, `--maxlen`); `src/vocab_injection.py`; report 3.2.
- **Follow-up:** What happens to a complaint longer than 64 tokens? (It is truncated; the app also limits input to 500 characters.)

## 3. What are embeddings, and which ones did you freeze?
- **Spoken:** An embedding turns each token id into a 768-number vector. I froze the word-embedding matrix, so those vectors stayed as pretrained.
- **Technical:** About 192 million parameters are frozen; all transformer layers and the head are trained (85,650,439 parameters). The parameters are frozen by setting requires_grad to False before building the optimiser.
- **Source:** `scripts/xlmr/train_xlmr.py` (requires_grad loop, optimiser built from trainable parameters); report 3.5.
- **Follow-up:** Does freezing change accuracy? (Not measured; it is a memory-driven choice.)

## 4. Why did you freeze them?
- **Spoken:** Memory. The machine was CPU-only with about 2.6 GB of free RAM, and training the full embedding matrix did not fit comfortably.
- **Technical:** A resource constraint, not a scientific design choice. It limits how much the model can adapt to Hinglish spellings. I did not run the unfrozen comparison.
- **Source:** `XLMR_FEASIBILITY_REPORT.md`; report 3.5.
- **Follow-up:** Would you expect unfreezing to help? (Possibly for Romanized and Hinglish text, but that is a guess, not a result.)

## 5. Explain your fine-tuning setup.
- **Spoken:** I trained the pretrained model for three epochs on the training families with a small learning rate, weighting rare classes more, and kept the best epoch by development score.
- **Technical:** AdamW, lr 2e-5, weight decay 0.01, 10% warm-up, batch 16, max length 64, class-weighted cross-entropy, seed 20261214, CPU, about 36 minutes. Dev macro-F1 by epoch 0.426, 0.499, 0.525; epoch 3 selected.
- **Source:** `scripts/xlmr/train_xlmr.py` (arguments and loop); `results/xlmr_base_hx_urgency/config.json`; report 3.5.
- **Follow-up:** Why class weights? (The classes are imbalanced, for example 56 OOS versus 548 U3 training documents.)

## 6. How did you choose the checkpoint, and is the evaluation clean?
- **Spoken:** I chose the epoch with the best development macro-F1 and scored the evaluation partition once. But I had inspected both partitions earlier, so the evaluation is not a sealed test.
- **Technical:** Selection used dev only; eval was scored once by a script that refuses a second run. Exposure of the partitions comes from earlier dataset review, not from training.
- **Source:** `scripts/xlmr/eval_xlmr.py`; `results/xlmr_base_hx_urgency/selected.json`; report 3.5, 3.7.
- **Follow-up:** What would a clean test look like? (New families authored independently and never inspected.)

## 7. Explain the TF-IDF baseline.
- **Spoken:** It counts weighted word and word-pair frequencies and trains a simple classifier on them. It is the yardstick the transformer has to beat.
- **Technical:** Word 1–2-gram TF-IDF into class-balanced logistic regression, fixed settings, seed 20261214, no tuning. Dev 0.489, eval 0.537 macro-F1.
- **Source:** `scripts/hx/exp_baselines_s2.py` (`fit_predict`); `reports/final_submission/experiments/results.json`; report 3.5.
- **Follow-up:** Why is a bag-of-words model this strong? (Synthetic text built from a lexicon has strong word cues; structure-only already scores 0.26–0.28.)

## 8. What is macro-F1 and why use it?
- **Spoken:** It averages the F1 score of each class, so a rare class counts as much as a common one. Plain accuracy can look good by always guessing the biggest class.
- **Technical:** F1 is the harmonic mean of precision and recall. I average over the classes present in the split, so dev (5 classes) and eval (7 classes) are not strictly comparable.
- **Source:** `scripts/hx/exp_baselines_s2.py` (`metrics`); report 3.5.
- **Follow-up:** Why are dev and eval not comparable? (Dev has no INSUFF or OOS documents.)

## 9. What does the confusion matrix show?
- **Spoken:** It counts, for each true class, what the model predicted. It shows where the model confuses classes, not just a single score.
- **Technical:** The largest XLM-R confusions on eval: U2 predicted U3 (83 of 284) and U3 predicted U2 (101 of 324). INSUFF predicted U1 in 66 of 160 cases.
- **Source:** `results/xlmr_base_hx_urgency/metrics_eval.json`; report 3.7.
- **Follow-up:** Which confusion matters most clinically? (Urgent predicted as non-urgent, i.e. under-triage.)

## 10. Define under-triage and how you computed it.
- **Spoken:** Under-triage is a truly urgent case, U1 or U2, predicted as less urgent, U3 to U5.
- **Technical:** Document-level, my own definition, not clinician-validated. XLM-R 21.5% dev and 30.0% eval; TF-IDF 27.9% and 35.7%. Dev has 344 urgent documents and eval 440.
- **Source:** `scripts/hx/exp_baselines_s2.py` (`under_triage`); `metrics_eval.json`; report Table 3.2 and 3.7.
- **Follow-up:** Is that definition standard? (No; it is a project definition.)

## 11. How were the splits made?
- **Spoken:** By family: all variants of one scenario stay in the same partition, so near-copies cannot leak between training and testing.
- **Technical:** Split S2: 45 / 16 / 25 families (2,532 / 956 / 1,404 documents). Related families were clustered with a manual grouping plus TF-IDF near-duplicate merging. Dev has no INSUFF or OOS; CARDIO has no eval family. There is no sealed partition.
- **Source:** `scripts/hx/build_splits_s2.py`; `data/meditriageai_hx/splits_S2_family_map.json`; report Table 3.1.
- **Follow-up:** Why not a random split? (Variants of one family would appear on both sides and inflate scores.)

## 12. What is the role of the synthetic data?
- **Spoken:** I had no real multilingual complaints, so I wrote a controlled dataset. It lets me test methods, but results on it say nothing about real patients.
- **Technical:** Authored lexicon of 86 concept families, rendered in four language forms; the label is fixed from the specification before wording, so labels follow the lexicon. Automated checks only; no clinician or native-speaker review.
- **Source:** `scripts/hx/lexicon.py`, `generate_pilot.py`; `DATA_CARD.md`; report 3.2.
- **Follow-up:** What is the main risk of synthetic labels? (The model can learn the generator's shortcuts, which the structure-only baseline shows.)

## 13. What do the confidence intervals tell you?
- **Spoken:** They show how uncertain the scores are. They are wide and overlap, so I cannot say XLM-R is better.
- **Technical:** Percentile 95% bootstrap over families (300 resamples), because the family is the independent unit. Eval: XLM-R 0.508–0.706, TF-IDF 0.415–0.609.
- **Source:** `scripts/hx/exp_baselines_s2.py` (`cluster_boot`); `metrics_eval.json`; report 3.5.
- **Follow-up:** How many families stand behind each interval? (16 dev, 25 eval.)

## 14. How does the Streamlit app work?
- **Spoken:** It validates the input, shows a rule-based red-flag warning, and shows the TF-IDF prediction, abstaining when confidence is low. It has eight tabs.
- **Technical:** `safety.validate` rejects empty, over-500-character input; `too_short` flags under 3 words; `red_flags` is keyword matching. `HXBaseline` abstains when top probability is below 0.35, an untuned a-priori threshold. The XLM-R tabs load the untrained step-0 checkpoint.
- **Source:** `prototype/app.py` (tabs), `prototype/safety.py`, `prototype/hx_demo.py` (`ABSTAIN_P`), `prototype/engine.py` (`CKPT`); report 3.6.
- **Follow-up:** Is the red-flag screen validated? (No; small, unvalidated keyword list.)

## 15. How does the FastAPI and React track work?
- **Spoken:** It is a separate English-only application. React calls FastAPI endpoints; the API runs a LightGBM model and a conformal threshold. It is not the same model as Track A.
- **Technical:** Endpoints: GET /api/health, /api/map, /api/search and POST /api/predict. Hindi and Hinglish output is lexicon re-rendering of English input, not multilingual inference. Needs local artifacts that are not in git.
- **Source:** `dashboard/api.py` (lines 58–81 define the endpoints); `triagesafe/multilingual.py`; `frontend/`; report 3.6.
- **Follow-up:** Why is Track B not in your main results? (Different data, English ED text; it is a separate study.)

## 16. Why did you use React at all?
- **Spoken:** Only for the English ED application's interface; it plays no part in the XLM-R or TF-IDF experiments.
- **Technical:** Vite-built single-page app served from `frontend/dist` by the same FastAPI process; no authentication or database.
- **Source:** `frontend/`; `dashboard/api.py` (static serving near the end of the file).
- **Follow-up:** Is that app deployable? (No; local research prototype only.)

## 17. Describe the evaluation design as a whole.
- **Spoken:** Same records for both models, fixed settings, family-level bootstrap, and reports per class, per language and for under-triage, not just one score.
- **Technical:** Language macro-F1 on eval, XLM-R / TF-IDF: English 0.614/0.504, Hindi 0.660/0.477, Romanized 0.549/0.537, Hinglish 0.666/0.603. Point estimates only.
- **Source:** `scripts/xlmr/eval_xlmr.py`; `metrics_eval.json`; report 3.5.
- **Follow-up:** Does that show better Hindi handling? (Only suggestive; no interval test and no cross-language transfer test.)

## 18. Explain the original dual-head model.
- **Spoken:** One encoder with two output heads: one for 13 specialist departments, one for five severity levels, trained together.
- **Technical:** Each head is a single linear layer on the 768-d representation; loss = 1.0 x specialist + 1.2 x severity. Only an untrained step-0 checkpoint exists, so it has no valid accuracy.
- **Source:** `src/model.py` (`classifier_specialist`, `classifier_severity`, alpha and beta weights); report 3.4.
- **Follow-up:** Then what is the checkpoint in the app? (That untrained step-0 file, used to show mechanics.)

## 19. What does the vocabulary extension do?
- **Spoken:** It adds Hinglish spelling variants to the tokenizer and starts each new vector from the vector of its standard spelling.
- **Technical:** 39 variants are added; `inject_vocabulary_and_init_embeddings` resizes the embedding matrix and copies the anchor embedding. Only three of the original seven listed tokens (bhut, darad, tabiyat) are among them. No experiment measured its benefit.
- **Source:** `src/vocab_injection.py` (`inject_vocabulary_and_init_embeddings`); `src/hinglish_perturbation.py` (`_VARIANT_TABLE`); report 3.2, 3.3.
- **Follow-up:** So is it part of your results? (No; the reported XLM-R run does not use it.)

## 20. Where does the response-explanation layer sit in the application?
- **Spoken:** In the Streamlit prototype, after the classifier and the red-flag screen. It receives their output and only explains it. The original prediction is displayed separately, above or beside it.
- **Technical:** `build_context` takes the complaint, detected script, red flags and the HX baseline's label, score and abstention. `enhance` then builds five sections. The app shows the original metric and red-flag list in a left column and the explanation in a right column.
- **Source:** `prototype/response_enhancer.py` (`build_context`, `enhance`); `prototype/app.py` (section headed AI-assisted Response Explanation, lines 67-99); diagram `diagrams/RESPONSE_ENHANCEMENT_ARCHITECTURE.png`.
- **Follow-up:** Can it change the prediction? (No: see the next answer.)

## 21. Is that layer a generative AI?
- **Spoken:** By default no. It is a deterministic offline template generator in English, Hindi and Hinglish. Only the optional step calls a generative model.
- **Technical:** `deterministic_response` fills fixed strings from the inputs. The mode caption in the app reads 'template (deterministic, offline; not an LLM)'. The optional path uses `_call_provider`, an Anthropic Messages API call over urllib, switched on by the user.
- **Source:** `prototype/response_enhancer.py` (`deterministic_response`, `MODE_TEMPLATE`, `_call_provider`, `MODE_LLM`).
- **Follow-up:** Which model does the optional call use? (Set by `MEDITRIAGE_AI_MODEL`, default `claude-haiku-5-5`; not tested live.)

## 22. What exactly can the optional LLM do?
- **Spoken:** It can add one plain-language restatement line of the complaint to section 1. It cannot change the urgency label, the red flags or the emergency warning.
- **Technical:** The label, abstention, red-flag list and emergency note are copied into a locked block before any optional step and are never sent to the model; sections 2-5 are produced only by the template. The restatement is validated: rejected if it has diagnosis, medicine, advice, reassurance or urgency words, urgency codes, or numbers not in the complaint. `invariants_hold` re-checks the final output.
- **Source:** `prototype/response_enhancer.py` (`enhance`, `validate_llm_text`, `_BANNED`, `invariants_hold`); `tests/test_response_enhancer.py` (`test_llm_good_restatement_is_added_but_locked_parts_unchanged`, `test_llm_unsafe_output_rejected`).
- **Follow-up:** Could the restatement still be wrong? (Yes; it is labelled unverified, and the validator is a keyword filter, not a guarantee.)

## 23. What must happen before an external call is made?
- **Spoken:** The user must have set an API key and must tick a consent box. Without both, nothing is sent.
- **Technical:** The app disables the AI checkbox unless `MEDITRIAGE_AI_API_KEY` is set, and a second consent checkbox is required. `enhance` calls the provider only if use_llm and consent are true and the input is valid and long enough. Only the complaint text is sent, and the key is read from the environment, never stored in code.
- **Source:** `prototype/response_enhancer.py` (`llm_available`, `enhance`); `prototype/app.py` (the checkboxes near lines 74-77); `tests/test_response_enhancer.py` (`test_llm_consent_required`, `test_9_missing_api_key`).
- **Follow-up:** What about patient privacy? (Real patient data must not be entered; no privacy review was done, so the demo is for synthetic text.)

## 24. Did you test the generative integration?
- **Spoken:** No, not live. I had no API key, so the real provider call has not been verified. The tests use a fake provider.
- **Technical:** Tested: no key, consent missing, simulated network failure, unsafe and empty fake outputs, a generation failure, and the unchanged-label invariant. Not tested: authentication, the actual response format and cost against the real Anthropic service.
- **Source:** `tests/test_response_enhancer.py` (24 collected tests, no network); `FINAL_FEATURE_INVENTORY.md`.
- **Follow-up:** So can you claim it works? (Only that the safe fallback works; the live call is implemented but unverified.)

## 25. What happens if the AI service fails?
- **Spoken:** The deterministic explanation is shown unchanged, with a short note that the AI step was unavailable.
- **Technical:** `enhance` builds the template response first; the optional step only appends a line on success. Network, authentication or rate-limit errors are caught and recorded in `llm_error`. If even the template step fails, a minimal response with the red-flag text and emergency note is returned.
- **Source:** `prototype/response_enhancer.py` (`enhance`); `tests/test_response_enhancer.py` (`test_8_ai_service_unavailable`, `test_10_generation_failure`).
- **Follow-up:** Does the red-flag warning still show? (Yes, in every tested failure case.)

## 26. Does this layer improve accuracy or safety?
- **Spoken:** No claim of that. It is a communication feature outside the evaluated experiments. It changes no reported metric and I measured no clinical or user benefit.
- **Technical:** The TF-IDF and XLM-R numbers come from the saved metrics files, which this feature does not touch. The explanation can restate only what the system already produced, so it cannot add information or correctness. Whether clearer wording helps users is untested.
- **Source:** `results/xlmr_base_hx_urgency/metrics_*.json` (unchanged); report 3.5 and 3.7; `FINAL_FEATURE_INVENTORY.md`.
- **Follow-up:** How would you test whether it helps? (A user study with clinicians or lay users, comparing comprehension with and without it.)

## 27. Are the Hindi and Hinglish explanations reliable?
- **Spoken:** Not verified. I wrote the templates for the demo and no native speaker has reviewed them.
- **Technical:** The warning meaning is carried by fixed strings with the English red-flag label kept in brackets, so a reader can check it, but wording naturalness and medical-term choice are unreviewed. The default language follows script: Hindi for Devanagari, English otherwise, because Romanized Hindi cannot be told from English by script.
- **Source:** `prototype/response_enhancer.py` (`T`, `NOTE`, `FLAG_HI`, `FLAG_HING`, `default_language`).
- **Follow-up:** What would you do about it? (Native-speaker and clinician review of every template string.)

## 28. What does the explanation say when the model abstains or the text is too short?
- **Spoken:** It says so plainly: insufficient information or an abstention, and it shows no estimate.
- **Technical:** `deterministic_response` chooses the insufficient-information text when the input is under three words or the label is INSUFF, the abstain text when the baseline abstains, and an estimate only otherwise. The raw score is shown with a statement that it is not a calibrated probability.
- **Source:** `prototype/response_enhancer.py` (`deterministic_response`); `tests/test_response_enhancer.py` (`test_6_insufficient_input`).
- **Follow-up:** Why not show confidence as a percentage? (The score is uncalibrated; showing a percentage would imply certainty I cannot support.)

## 29. What does the explanation do when a red flag and the model disagree?
- **Spoken:** It keeps the emergency warning and adds a line that says to follow the warning, not the model estimate.
- **Technical:** For 'I have severe chest pain and sweating' the baseline gives U3 while the keyword screen flags chest pain. Section 4 carries the warning, the disagreement line and the emergency note, and the left column still shows U3 unchanged.
- **Source:** `prototype/response_enhancer.py` (`deterministic_response`, section 4); `tests/test_response_enhancer.py` (`test_5_redflag_model_disagreement`).
- **Follow-up:** Does that fix the under-triage? (No; it only makes the existing rule more visible.)
