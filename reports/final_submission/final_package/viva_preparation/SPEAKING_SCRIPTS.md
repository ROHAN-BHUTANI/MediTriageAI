# Speaking scripts

## 30-second introduction
I am Rohan Bhutani. My project, MediTriageAI, studies how well text models understand short medical complaints in English, Hindi, Romanized Hindi and Hinglish. I built a documented synthetic dataset, compared a TF-IDF baseline with a fine-tuned XLM-RoBERTa model, and built a research prototype. The results are exploratory: XLM-R scores higher, but the intervals overlap and both models under-triage. It is not clinically validated.

## 2-minute explanation
The original proposal was a dual-head XLM-R model with an extended vocabulary. When I audited it, I found that several claims in my first report could not be verified: the 17,996-record dataset, the 7-token count, and the 89.9% and 88.0% accuracy. I corrected them. I then rebuilt the work on a new synthetic dataset, MEDiTRIAGEAI-HX, with 86 concept families in four language forms and a family-level split of 45, 16 and 25 families. A TF-IDF baseline reaches 0.489 development and 0.537 evaluation macro-F1. A fine-tuned xlm-roberta-base, trained on CPU with the word embeddings frozen, reaches 0.525 and 0.625. Under-triage is 35.7% and 30.0%. The intervals overlap, there is one seed, and the partitions are exposed, so I do not claim XLM-R is better. The Streamlit prototype shows the TF-IDF model with a rule-based emergency warning; the fine-tuned checkpoint is not integrated.

## 5-minute architecture explanation
1. Original proposal (diagram ORIGINAL_PROPOSED_ARCHITECTURE): tokenizer extension, warm-start anchoring, XLM-R-base, CLS pooling, two heads. Audit differences: 39 tokens, canonical-spelling anchors, linear heads, 13 classes.
2. Current research pipeline (MEDITRIAGEAI_HX_ACTUAL_ARCHITECTURE and XLMR_TRAINING_PIPELINE): HX v1.2, split S2, tokenisation, frozen word embeddings, pretrained backbone (85,650,439 trainable parameters), 3-epoch CPU fine-tune, dev checkpoint selection, one exploratory evaluation.
3. Prototype Track A (STREAMLIT_PROTOTYPE_ARCHITECTURE): validation, rule-based red-flag screen, TF-IDF with abstention, untrained XLM-R demonstration tabs, optional off-by-default AI layer.
4. Track B (FASTAPI_REACT_ARCHITECTURE): separate English ED system with LightGBM; Hindi/Hinglish is lexicon re-rendering.
5. Evidence boundary: what is implemented, what is exploratory, what is not claimed.

## 10-minute demo script
Start: `streamlit run prototype/app.py --server.address localhost --server.port 8791`.
1. (1 min) Open the app; point to the disclaimer banner.
2. (2 min) Research demo tab: enter 'I have severe chest pain and sweating'. Checked output: red-flag warning 'chest pain / pressure' is shown; the TF-IDF baseline predicts U3 (p 0.395), which is an honest under-triage example: say the rule-based warning, not the model, is what flags this.
3. (1 min) Enter 'seene mein dard aur saans nahi aa rahi': red flags for breathing difficulty and chest pain; the baseline predicts U4 but abstains (p 0.251 below 0.35).
4. (1 min) Enter "kuch theek nahi lag raha": checked output is INSUFF (p 0.846), no red flag.
5. (1 min) Enter an empty and a too-short text: show validation messages, no inference.
6. (1 min) Tokens & pipeline and Embeddings tabs: explain these use the UNTRAINED checkpoint, mechanics only.
7. (1 min) Experiment and Limitations tabs: show numbers and limits.
8. (2 min) Close with: the fine-tuned XLM-R is not in the app; it is a separate experiment.
Fallback if the app fails: `python scripts/pipeline_demo.py` shows the same stages in the terminal; slides 10-14 cover the results.
Never say the app "diagnoses" or "triages patients".

## Consistency check against the final report (done 12 December 2026)
| Statement in the scripts | Report location | Matches |
|---|---|---|
| 17,996, 7 tokens and 89.9% / 88.0% corrected as unverified | 3.1-3.4, Ch. 5 | yes |
| 86 families, split 45 / 16 / 25 | 3.2, Table 3.1 | yes |
| TF-IDF 0.489 / 0.537; XLM-R 0.525 / 0.625 | 3.5, Table 3.2 | yes |
| Under-triage 35.7% and 30.0% | Table 3.2, 3.7 | yes |
| 85,650,439 trainable, frozen word embeddings, CPU, one seed | 3.5 | yes |
| 66 of 160 INSUFF predicted U1 | 3.7 | yes |
| Two separate app tracks; fine-tuned model not integrated | 3.6 | yes |
| Demo tabs (Research demo, Tokens & pipeline, Embeddings, Experiment, Limitations) | `prototype/app.py` line 65 | yes |
Demo outputs were run on 12 December 2026: chest pain gives red flag plus baseline U3 (p 0.395); Hinglish chest pain/breathing gives two red flags and baseline abstains (p 0.251); vague text gives INSUFF (p 0.846).


## Addendum: AI-assisted Response Explanation (added 12 December 2026)
**Add to the 5-minute architecture walkthrough, after step 3 (Track A):** "In Track A, after the classifier and the red-flag screen, there is a response-explanation layer, `prototype/response_enhancer.py`. It receives their output and writes five sections: understanding, urgency estimate, how it was produced, safety warning and uncertainty. By default it is a deterministic offline template in English, Hindi or Hinglish; it is not a generative AI. Optionally, with an API key and the user's consent, an Anthropic model can add one restatement line of the complaint to section 1. It cannot change the urgency label, the red flags or the emergency warning. I had no API key, so the live provider call is unverified, and the Hindi and Hinglish templates have no native-speaker review. It is an interface feature outside my evaluated experiments: it changes no metric and shows no clinical benefit."
**Add to the 2-minute explanation, last sentence:** "The Streamlit prototype also has an explanation layer that only rewords the existing output; it is not part of the evaluation."
**30-second introduction:** unchanged.

**Demo step (1 minute, after step 2 of the 10-minute demo; take it from step 8's time):**
1. With "I have severe chest pain and sweating" still entered, scroll to the heading "AI-assisted Response Explanation".
2. Left column, "Original model output (unchanged)": baseline U3 with an uncalibrated score, and the red-flag screen showing "chest pain / pressure". Say: "This is the real classifier output and the rule-based screen. The right-hand side cannot alter it."
3. Right column: read the mode caption, "template (deterministic, offline; not an LLM)". Point to section 4: the emergency warning stands and the line "Follow the emergency warning, not the model estimate".
4. Switch the language radio to Hindi, then Hinglish: the same warning in the other language; the left column does not change.
5. Enter "dard hai": the left column says insufficient information and the explanation shows no estimate.
6. Say: "An optional AI restatement exists, but it needs an API key and consent. I did not test it live, so I am not enabling it here."
Do not tick the AI box or set the key during the viva.
