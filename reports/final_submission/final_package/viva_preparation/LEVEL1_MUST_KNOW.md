# Level 1: Must know (30 likely questions)

Format: **Spoken answer** (say this) / Technical note / Source / Likely follow-up.
Source paths are relative to the repository root.

**1. What is MediTriageAI?**
Spoken: A research prototype that studies how well text models understand short medical complaints written in English, Hindi, Romanized Hindi and Hinglish. It is not a clinical product.
Technical: Original proposal was a dual-head XLM-R model; the current work is a documented synthetic dataset, a TF-IDF baseline and one fine-tuned XLM-R run. Source: `FINAL_INTERNSHIP_PROJECT_REPORT.md`, Ch. 3. Follow-up: What changed from the proposal?

**2. What problem does it address?**
Spoken: People describe complaints in mixed languages, and standard tools handle this badly. The project asks what simple models can learn from such text and where they fail.
Technical: Under-triage is the costly error. Source: report Ch. 2-3. Follow-up: Who would use it?

**3. Who is the user?**
Spoken: Today, a researcher or evaluator. Not patients and not clinicians. No user study was done.
Technical: A clinician-facing tool would need validation first. Source: `prototype/app.py` disclaimers. Follow-up: Why is it better than existing triage?

**4. Is it better than existing triage tools?**
Spoken: I do not claim that. Triage scales are clinician instruments. My work is a study of text models, not a replacement.
Source: `HISTORICAL_CLAIMS_AUDIT.md`. Follow-up: What is your contribution then?

**5. What is your contribution?**
Spoken: An audited methodology: a documented dataset with a family-level split, honest baselines, one fine-tuned XLM-R run and a corrected record of earlier claims.
Source: `CLAIMS_AND_EVIDENCE_MATRIX.md`. Follow-up: Is it novel?

**6. What did you do during the internship?**
Spoken: Vocabulary extension with warm-start anchoring, a dual-head model, a dashboard, then later the dataset, baseline and fine-tuning experiments.
Source: report Ch. 2. Follow-up: Which parts did you write yourself?

**7. What is XLM-RoBERTa?**
Spoken: A multilingual transformer pretrained on text in about 100 languages. I use the base size to turn text into a representation and classify it.
Technical: 12 layers, 768 hidden size, 278M parameters. Source: Conneau et al., ACL 2020; `results/xlmr_base_hx_urgency/config.json`. Follow-up: Why not train from scratch?

**8. Why XLM-R and not BERT?**
Spoken: BERT is English-only; XLM-R covers Hindi and handles scripts and code-mixing better than an English model.
Follow-up: Did you compare with mBERT? (No.)

**9. What is TF-IDF?**
Spoken: It counts how often words appear in a document, down-weights words common everywhere, and feeds those weights to a classifier.
Technical: Word 1-2-grams + class-balanced logistic regression. Source: `scripts/hx/exp_baselines_s2.py`. Follow-up: Why use a baseline at all?

**10. Why a baseline?**
Spoken: To know whether the complex model adds anything. A transformer that does not beat TF-IDF has not shown its value.
Follow-up: Did XLM-R beat it? (Scores higher, intervals overlap, so no claim.)

**11. What is the dataset?**
Spoken: MEDiTRIAGEAI-HX, a synthetic dataset I built: 86 concept families in four language forms, 4,892 documents in the final version.
Source: `DATA_CARD.md`. Follow-up: Is it real patient data?

**12. Is it real patient data?**
Spoken: No. It is synthetic and AI-authored. Labels come from my lexicon. No clinician reviewed it.
Follow-up: Then what do the results mean? (They are exploratory and only about this synthetic data.)

**13. How was the data split?**
Spoken: By family: 45 train, 16 development, 25 evaluation families, so all variants of one scenario stay in one partition.
Technical: 2,532 / 956 / 1,404 documents. Source: `scripts/hx/build_splits_s2.py`. Follow-up: Why by family?

**14. Why split by family?**
Spoken: Variants of one scenario are near copies. A random split would leak them across partitions and inflate scores.
Follow-up: Is there a sealed test set? (No; partitions are exposed.)

**15. What are the classes?**
Spoken: Urgency U1 (most urgent) to U5, plus INSUFF for not enough information and OOS for out-of-scope text: seven classes.
Follow-up: Are they clinical levels? (No; project taxonomy, not validated.)

**16. What is macro-F1?**
Spoken: The average of the per-class F1 scores, so a rare class counts as much as a common one.
Technical: F1 = harmonic mean of precision and recall. Follow-up: Why not accuracy?

**17. Why not accuracy?**
Spoken: With imbalance, always guessing the biggest class looks good. The legacy data was 96% one class.
Source: `HISTORICAL_CLAIMS_AUDIT.md`. Follow-up: What does majority-class score? (0.096 dev macro-F1.)

**18. What are your results?**
Spoken: TF-IDF 0.489 dev and 0.537 eval macro-F1; XLM-R 0.525 and 0.625. Under-triage 35.7% and 30.0%.
Source: `results/xlmr_base_hx_urgency/metrics_*.json`. Follow-up: Is XLM-R better?

**19. Is XLM-R better?**
Spoken: Higher point estimate, but intervals overlap, one seed, exposed partitions. I do not claim it is better.
Technical: Eval CIs 0.508-0.706 vs 0.415-0.609. Follow-up: How would you test it?

**20. What is under-triage?**
Spoken: A truly urgent case (U1 or U2) predicted as less urgent (U3-U5).
Technical: Project definition, not clinician-validated. Follow-up: Is 30% acceptable? (No.)

**21. Is 30% under-triage acceptable?**
Spoken: No. Neither model is safe as a triage component. That is why the emergency warning is a separate rule.
Follow-up: What is the rule-based screen? 

**22. What does the app do?**
Spoken: The Streamlit prototype validates the input, shows a rule-based red-flag warning, and shows the TF-IDF prediction with abstention at low confidence.
Source: `prototype/app.py`, `safety.py`, `hx_demo.py`. Follow-up: Does it use XLM-R?

**23. Does the app use the fine-tuned XLM-R?**
Spoken: No. The XLM-R tabs load an untrained checkpoint to demonstrate tokenisation and shapes. The fine-tuned model is not integrated.
Source: `prototype/engine.py` (CKPT). Follow-up: Why not?

**24. Why not integrate it?**
Spoken: Under-triage and the weak evidence mean it should not be presented as a working predictor.
Follow-up: What would make it integrable?

**25. What is FastAPI/React?**
Spoken: A separate English-only emergency department application with a LightGBM model. Hindi and Hinglish output there is lexicon re-rendering, not multilingual inference.
Source: `dashboard/api.py`, `frontend/`. Follow-up: Are the two apps one system? (No.)

**26. What technology did you use?**
Spoken: Python, PyTorch and Hugging Face Transformers, scikit-learn, Streamlit, FastAPI, React.
Follow-up: Which part is yours?

**27. What are the main limitations?**
Spoken: Synthetic data, lexicon labels, no clinician review, exposed partitions, one seed, under-triage, not integrated.
Source: report 3.7. Follow-up: Which is the most serious?

**28. What would you do next?**
Spoken: Sealed test set, clinician and native-speaker review, multiple seeds, cross-language transfer test.
Follow-up: How long would it take?

**29. Is it safe for patients?**
Spoken: No. It is a research prototype, not a medical device, and must not be used for patient care.
Follow-up: What would clinical validation need?

**30. What did you learn?**
Spoken: To check claims against code and data, to report negative results, and that a higher score on exposed synthetic data is weak evidence.
Follow-up: Give an example.
