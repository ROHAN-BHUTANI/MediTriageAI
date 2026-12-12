# Level 2: Technical questions

Format: Spoken answer / Technical explanation / Source / Follow-up.

**XLM-R architecture.** Spoken: A 12-layer transformer encoder, hidden size 768, shared multilingual sentencepiece vocabulary. I add a classification head over the first token. Technical: 278,049,031 parameters including a ~192M-parameter embedding matrix. Source: `scripts/xlmr/train_xlmr.py`. Follow-up: What does the head do? (Dense + tanh + 7-way linear in `XLMRobertaForSequenceClassification`.)

**Tokenisation.** Spoken: Text is split into subword pieces from a fixed vocabulary; informal spellings fragment into several pieces. Technical: max length 64, padding to batch. Source: `prototype/engine.py` MAX_LEN. Follow-up: What happens to text over 64 tokens? (Truncated.)

**Embeddings.** Spoken: Each token id maps to a learned 768-d vector; transformer layers then make them contextual. Technical: I froze the word-embedding matrix. Follow-up: Why freeze?

**Why freeze the embedding matrix?** Spoken: Memory. Only about 2.6 GB RAM was free on CPU. Freezing about 192M parameters left 85,650,439 trainable. Technical: It is a resource choice, not a scientific one; effect on accuracy not measured. Source: `XLMR_*.md`. Follow-up: Would unfreezing help? (Unknown.)

**Fine-tuning.** Spoken: Start from pretrained weights and train all other layers on my labelled data for 3 epochs. Technical: lr 2e-5, weight decay 0.01, 10% warm-up, batch 16, class-weighted cross-entropy, seed 20261214. Follow-up: Why class weights? (Class imbalance.)

**Checkpoint selection.** Spoken: By development macro-F1 per epoch (0.426, 0.499, 0.525); epoch 3. Technical: Eval scored once after selection. Follow-up: Is dev then clean? (Dev was inspected; partitions are exposed.)

**TF-IDF.** Spoken: See Level 1 #9. Technical: fixed config, no tuning, class-balanced logistic regression. Source: `scripts/hx/exp_baselines_s2.py`. Follow-up: Why does it get 0.537?

**Why does TF-IDF do well?** Spoken: Synthetic text built from a lexicon has strong word cues; a bag of words exploits them. Structure-only already gets 0.26-0.28, which shows shortcuts. Follow-up: Does that mean the labels are easy? (Partly artifacts of generation.)

**Macro-F1 and confusion matrix.** Spoken: The confusion matrix counts true class against predicted class; macro-F1 summarises per-class F1. Technical: Largest confusion is U2 vs U3. Source: `metrics_eval.json`. Follow-up: Read a cell.

**Under-triage.** Spoken: See Level 1 #20. Technical: dev has 344 urgent docs, eval 440. Source: `scripts/xlmr/eval_xlmr.py`. Follow-up: Severe under-triage? (Urgent predicted U4/U5: 9.8% XLM-R eval.)

**Splits.** Spoken: Family-level split S2. Technical: dev has no INSUFF/OOS; CARDIO has no eval family. Source: `build_splits_s2.py`. Follow-up: Effect of missing classes? (Macro-F1 over present classes differs between dev and eval, so they are not strictly comparable.)

**Synthetic data.** Spoken: Written from a hand-authored lexicon and rendered in four language forms; labels fixed before wording. Technical: v1.0 367 scenarios; v1.2 adds style counterfactuals. Follow-up: Why synthetic? (No real data in these language forms was available to me; privacy.)

**Confidence intervals.** Spoken: A bootstrap over families, 300 resamples; with only 16-25 families the intervals are wide. Follow-up: What does overlap mean? (No significant difference shown.)

**FastAPI.** Spoken: A Python web API with typed request validation. Technical: `GET /api/health`, `GET /api/map`, `GET /api/search`, `POST /api/predict`. Source: `dashboard/api.py`. Follow-up: What happens on bad input? (HTTP 422/400.)

**Streamlit.** Spoken: A Python UI framework; my app has 8 tabs. Technical: binds to localhost, port 8791 in my runs. Source: `prototype/app.py`. Follow-up: Where is the red-flag rule? (`prototype/safety.py`.)

**React.** Spoken: The front end of the English ED app, built with Vite into `frontend/dist`. Follow-up: Does React run the model? (No, the API does.)

**Evaluation design.** Spoken: Same records for both models, fixed configs, family bootstrap, per-language and per-class reports. Technical: Language macro-F1 (XLM-R / TF-IDF): English 0.614/0.504, Hindi 0.660/0.477, Romanized 0.549/0.537, Hinglish 0.666/0.603. Follow-up: Does XLM-R handle Hindi better? (Point estimates only.)

**Dual-head model.** Spoken: Original proposal: one encoder, two linear heads (13 departments, 5 severity levels), loss 1.0 x spec + 1.2 x sev. Source: `src/model.py`. Follow-up: Was it trained? (Only an untrained step-0 checkpoint exists.)

**Vocabulary extension.** Spoken: 39 spelling variants added, each initialised from its canonical spelling's embedding. Source: `src/vocab_injection.py`. Follow-up: Did it help? (Not measured.)
