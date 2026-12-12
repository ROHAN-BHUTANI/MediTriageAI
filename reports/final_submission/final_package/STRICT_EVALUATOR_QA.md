# Strict Evaluator Q&A and Presentation Scripts

Preparation file for the viva. **Understand every answer in your own words**; the short answers are for speaking and the detail is for follow-up. Paths are relative to the repository root. Numbers are verified in `final_package/CLAIMS_AND_EVIDENCE_MATRIX.md`.

Format per question: **Say** (speakable) / **Detail** / **Evidence** / **Follow-ups** / **Never claim**.

---

## 1. Healthcare problem and motivation
**Say:** Triage decides who needs care first. In India people describe complaints in English, Hindi, Hinglish and romanised Hindi. I studied what a text model can and cannot learn from such complaints.
**Detail:** Published triage scales use trained clinicians, vitals and discriminators. A text-only tool would face spelling variation (no standard romanised Hindi) and code-mixing. The project is a research test-bed, not a product.
**Evidence:** paper §1–3.
**Follow-ups:** Who is the user? (No real user yet; research only.) Why not use an existing app? (None found that covers four forms; search incomplete.)
**Never claim:** that it triages patients or improves outcomes.

## 2. Research gap
**Say:** I did not find a triage text dataset with the same scenario written in four language forms. My search was limited, so this is an observation, not novelty.
**Detail:** Public code-mixed benchmarks (GLUECoS [2]) address other tasks; CoSDA-ML [3] is augmentation, not triage.
**Evidence:** paper §4–5; `FINAL_LITERATURE_REVIEW_AUDIT.md`.
**Follow-ups:** Show your search method. (It was undocumented in detail; say so.)
**Never claim:** "first", "novel", "no prior work exists".

## 3. Research objectives
**Say:** Build a traceable synthetic dataset, audit it for shortcuts, define a leakage-safe split, compare a lexical baseline and a fine-tuned multilingual transformer honestly, and ship a prototype with safety limits.
**Evidence:** paper §3. **Never claim:** that understanding was achieved.

## 4. Literature review
**Say:** Three groups: triage standards (ATS, ESI, WHO ETAT, CTAS, Indian guidance), triage validity studies (Manchester), and multilingual NLP (XLM-R, GLUECoS, CoSDA-ML).
**Detail:** Refs 1–4, 7–9 opened at primary records; 5–6 record pages only; 10 unverified.
**Evidence:** `FINAL_LITERATURE_REVIEW_AUDIT.md`.
**Follow-ups:** Which paper is the most relevant? (XLM-R [1] for the model.) What is missing? (Clinical NLP triage work, calibration literature.)
**Never claim:** a complete survey; that ref 10 is verified.

## 5. Existing triage systems and clinical standards
**Say:** ATS and CTAS and ESI have five levels; ETAT and the Indian guidance use three tiers. My five levels are a design choice, not equivalent to any of them.
**Detail:** ESI combines acuity with expected resources; ATS and CTAS use time-to-treatment targets and discriminators. None classify from free text alone.
**Evidence:** paper §4, §6. **Never claim:** my U1–U5 maps to ESI/ATS/CTAS.

## 6. Dataset provenance
**Say:** Fully synthetic. A lexicon I authored with AI help generates scenario specifications, labels come from the specification, then text is rendered in four forms.
**Detail:** v1.0 → v1.1 → v1.2, hash-checked; provenance recorded per record.
**Evidence:** `DATA_CARD.md`, `scripts/hx/`. **Follow-ups:** Is any real data in it? (No.)
**Never claim:** real patient data or real speech.

## 7. Synthetic-data generation
**Say:** Seeded generator; the label is assigned before wording, so text can't change the label.
**Detail:** The cost: labels are a function of the lexicon, so a model can recover authored cues instead of medical meaning.
**Evidence:** `scripts/hx/generate_pilot.py`, `build_v1_1.py`, `build_v1_2.py`. **Never claim:** clinical realism.

## 8. Urgency labels and specialist taxonomy
**Say:** U1 most urgent to U5, plus INSUFF, OOS and an uncertain flag; 13 specialist groups. The most urgent stated feature decides the level.
**Evidence:** paper §6; `TAXONOMY_PROPOSAL.md`. **Follow-ups:** Who validated it? (Nobody clinical.) Why separate INSUFF? (A system should ask for more information, not guess.)
**Never claim:** clinical validity.

## 9. Dataset quality and limitations
**Say:** Shortcuts were found and partly reduced; no clinician or native-speaker review; 86 families only.
**Detail:** observer wording marked U1 in 85% of v1.0 texts (43.6% in v1.2); structure-only classifier macro-F1 0.404 / 0.315 / 0.359 across versions; Cramér's V 0.607 → 0.177 pooled.
**Evidence:** `reports/dataset_rebuild/GATE4B_*.md`. **Never claim:** that shortcuts are gone.

## 10. Family-level splits and leakage
**Say:** All variants of a concept family, and related families, stay in one partition, so the model can't be tested on paraphrases of what it trained on.
**Detail:** S2: 45/16/25 families; near-duplicate check max cosine 0.271. Weaknesses: dev lacks INSUFF/OOS; eval lacks CARDIO; all partitions exposed.
**Evidence:** `scripts/hx/build_splits_s2.py`, `splits_S2_family_map.json`. **Follow-ups:** Is eval a test set? (No: exposed, scored once.) **Never claim:** a sealed test.

## 11. TF-IDF mathematics and architecture
**Say:** Each word gets weight = how often it appears in the text × how rare it is across documents; logistic regression then weighs those words per class.
**Detail:** tf-idf(t,d) = tf(t,d) · log(N/df(t)) (sklearn uses a smoothed, sublinear variant); word 1–2-grams, min_df 2; multinomial logistic regression with balanced class weights; a document is a sparse vector; no word order beyond bigrams, no semantics, no cross-script sharing (Hindi and Latin words share no features, so English→Hindi transfer is 0.080).
**Evidence:** `scripts/hx/exp_baselines_s2.py`. **Follow-ups:** Why balanced weights? (Class imbalance.) **Never claim:** it understands meaning.

## 12. XLM-R architecture and multilingual pretraining
**Say:** A 12-layer transformer encoder pretrained with masked-language modelling on text in 100 languages; I add a classification head.
**Detail:** xlm-roberta-base, about 278 M parameters (about 192 M in the 250k-token embedding matrix, about 86 M in the layers), hidden size 768, SentencePiece subwords, shared vocabulary across languages [1].
**Evidence:** `results/xlmr_base_hx_urgency/config.json`. **Follow-ups:** Is Romanized Hindi in pretraining? (Not established for noisy romanisation; cannot claim.) **Never claim:** that XLM-R "understands Hinglish".

## 13. Tokenisation and subword representations
**Say:** Words are split into subword pieces, so unseen spellings still map to known fragments.
**Detail:** max length 64; none of the train/dev texts were truncated; Devanagari and Latin text share one vocabulary but not one spelling, so romanised variants are broken into different pieces.
**Evidence:** `config.json` (`n_truncated_train_dev 0`). **Never claim:** that subwords equal semantic alignment.

## 14. Fine-tuning versus pretraining
**Say:** Pretraining taught the model general language from unlabelled text; I only fine-tuned it on my 2,532 labelled training documents.
**Detail:** weights start from `xlm-roberta-base`; head random; 3 epochs, lr 2e-5.
**Evidence:** `scripts/xlmr/train_xlmr.py`. **Never claim:** I pretrained it; the Streamlit checkpoint is *not* this model.

## 15. Frozen embeddings
**Say:** I froze the word-embedding matrix because the machine had about 2.6 GB free RAM; full fine-tuning needs about 4.5 GB.
**Detail:** 85,650,439 of 278,049,031 parameters trained. Effects: fewer adaptable parameters, possibly lower accuracy; also less overfitting capacity. Not a scientific design choice.
**Evidence:** `config.json`; `XLMR_FEASIBILITY_REPORT.md`. **Follow-ups:** Would full fine-tuning be better? (Unknown; not run.) **Never claim:** frozen embeddings are an improvement.

## 16. CPU training and memory constraints
**Say:** No GPU; torch 2.4.1 CPU, 12 cores, about 36 minutes for 3 epochs.
**Evidence:** `train_log.json`, `config.json`. **Consequence:** one seed, one configuration. **Never claim:** results are variance-controlled.

## 17. Hyperparameters and epoch selection
**Say:** lr 2e-5, batch 16, 3 epochs, max 64 tokens, weighted loss; no search. Epoch 3 had the best dev macro-F1 (0.426, 0.499, 0.525).
**Detail:** Epoch 3 was also the last, so the best epoch may be later; I didn't train longer. Training loss fell to about 0.1–0.2 while dev F1 rose slowly: overfitting to families is likely.
**Evidence:** `train_log.json`, `selected.json`. **Never claim:** the optimum was found.

## 18. Evaluation metrics
**Say:** Macro-F1 over classes present (equal weight per class), balanced accuracy, accuracy, per-class precision/recall, confusion matrix, under-triage.
**Detail:** macro-F1 = mean of per-class F1; "present classes" because dev has no INSUFF/OOS; family-level bootstrap (300 resamples) for 95% intervals.
**Evidence:** `metrics_{dev,eval}.json`. **Follow-ups:** why not accuracy? (Imbalance.) **Never claim:** that metrics show clinical performance.

## 19. Confusion matrices
**Say:** The biggest confusion is U2 versus U3 (83 of 284 U2 → U3; 101 of 324 U3 → U2), and INSUFF → U1.
**Evidence:** `metrics_eval.json` (`confusion_matrix`); `XLMR_EXPERIMENTAL_RESULTS.md`.

## 20. Under-triage versus over-triage
**Say:** Under-triage means an urgent case rated less urgent; it is the dangerous error. Over-triage inflates workload but is safer for the individual.
**Detail:** project definition: true U1/U2 predicted U3–U5. XLM-R: 21.5% dev, 30.0% eval; TF-IDF: 27.9%, 35.7%. Not clinician-validated; 2–7 families.
**Never claim:** these are clinically meaningful rates.

## 21. INSUFF behaviour (66 of 160 predicted U1)
**Say:** About 41% of insufficient-information evaluation documents were called most urgent; they come from only three families, and mostly third-person wording.
**Detail:** counts: INSUFF 80, U1 66, U2 8, U3 3, OOS 2, U5 1. By kind: 40 style counterfactuals, 10 phrasing C, 10 surface, 6 original. Example: "He says something is wrong with him but cannot explain what." Consistent with the observer-wording shortcut; no ablation proves it. It matters because INSUFF should prompt a request for information; labelling it critical defeats that and causes false alarms.
**Evidence:** `predictions_eval_xlmr_base_finetuned.json`. **Follow-ups:** how to fix? (More INSUFF families; balance observer wording across classes; test.) **Never claim:** it's "safe-side" and therefore fine.

## 22. Confidence intervals
**Say:** Intervals overlap, so I cannot claim XLM-R is better.
**Detail:** bootstrap over families, 16 dev / 25 eval; width about ±0.1. Dev difference 0.036; eval 0.088; single seed; no paired test. The TF-IDF interval values differ by up to about 0.02 between two runs because of different resampling seeds.
**Evidence:** `metrics_*.json`, `results.json`. **Never claim:** significance.

## 23. Cross-language consistency
**Say:** Not established. All four forms were in training, and per-language scores share families.
**Detail:** TF-IDF cross-language agreement 0.25–0.27 vs 1.0 for a constant predictor; cross-script transfer collapses. XLM-R per-language eval (English 0.614, Hindi 0.660, Romanized 0.549, Hinglish 0.666) is not a transfer test.
**Never claim:** cross-language generalisation.

## 24. Why H1 was not implemented
**Say:** It needs a matched multitask baseline, several seeds and a sealed set; none exist, and you did not approve it for this sprint.
**Evidence:** `GATE4B_EVALUATION_REPAIR.md` §7. **Never claim:** H1 results.

## 25. Why the two application tracks are separate
**Say:** Different data, labels and models: A is synthetic multilingual HX with TF-IDF; B is English ED with MIMIC-derived LightGBM. They aren't one system.
**Evidence:** `SYSTEM_ARCHITECTURE.md`. **Never claim:** Track B handles Hindi by inference (it re-renders English with a lexicon).

## 26. FastAPI and Streamlit architecture
**Say:** Streamlit is a single process re-running the script; FastAPI serves a React app and `POST /api/predict` with pydantic validation. No database, auth or cloud.
**Evidence:** `prototype/app.py`, `dashboard/api.py`. **Follow-ups:** why both? (Track B pre-existing; A built for the HX research.) **Never claim:** production readiness.

## 27. Safety, privacy and ethical considerations
**Say:** Emergency text (112), disclaimers, abstention, red-flag screen separate from the model; credentialed data stayed local.
**Detail:** risks: under-triage, false reassurance when no flag fires, language bias. External LLM layer off by default.
**Evidence:** paper §15; `prototype/safety.py`. **Never claim:** safe.

## 28. Clinical validation requirements
**Say:** Clinician-labelled real data, native-speaker review, a prospective sealed test, subgroup and language fairness analysis, calibration, and regulatory review.
**Never claim:** that any of these were done.

## 29. Research contribution and novelty
**Say:** The contribution is a documented methodology, a shortcut audit with negative results, a leakage-safe split and honest baselines; not a new model.
**Never claim:** novelty or state-of-the-art.

## 30. Negative results and future work
**Say:** Shortcuts persist, under-triage is 22–36%, INSUFF is mishandled, XLM-R's gain is not established. Next: new families, sealed set, reviews, multi-seed unfrozen XLM-R, transfer tests, then H1.
**Evidence:** paper §13–16.

---

## Hard "gotcha" questions
1. *"Your XLM-R is better, so why is the demo using TF-IDF?"* The app's transformer checkpoint is untrained; the research checkpoint was never integrated; the gain is not established and under-triage remains.
2. *"Is the 0.625 your test result?"* No: an exposed partition scored once; exploratory.
3. *"Why did you run two training processes?"* A launch mistake; I stopped one; it is disclosed; not re-run.
4. *"Is `xlm_roberta_large` a large model?"* No. Name is misleading; backbone is base, epoch 0.
5. *"Where is 89.9% from?"* A legacy, unreproduced number; I don't use it.
6. *"Did a doctor check the labels?"* No.
7. *"Did a native speaker check Hindi/Hinglish?"* No; automated checks only.

---

## Scripts

**30-second introduction.** "MediTriageAI studies whether text models can judge urgency from short health complaints written in English, Hindi, Romanized Hindi and Hinglish. I built a synthetic, traceable dataset, audited it for shortcuts, and compared a TF-IDF baseline with a fine-tuned XLM-R. The results are exploratory: the models beat trivial baselines, but they under-triage urgent cases and nothing here is clinically validated."

**2-minute explanation.** Problem: urgency from text, four language forms, no suitable public resource I found. Data: 367 synthetic scenarios, 86 concept families, labels set before wording; audits showed authoring shortcuts, which I reduced with style counterfactuals. Evaluation: family-level split S2, 45/16/25 families; all partitions are exposed. Models: TF-IDF + logistic regression, macro-F1 0.489 dev and 0.537 eval; XLM-R-base fine-tuned on CPU with frozen embeddings, 0.525 and 0.625; intervals overlap. Safety findings: 22–36% of urgent documents under-triaged; 66 of 160 insufficient-information texts predicted most urgent. Prototype: Streamlit with validation and a rule-based red-flag screen; the app's XLM-R tabs are untrained; Track B is a separate English ED model. Limits: synthetic, no clinician or native-speaker review, one seed, no cross-language test.

**5-minute technical walkthrough.** (1) Task and labels (7 classes). (2) Data construction and families; why family-level splits. (3) Shortcut audit numbers. (4) TF-IDF: formula, configuration, results, controls (majority 0.054, structure-only 0.282, permuted 0.120). (5) XLM-R: pretrained vs fine-tuned, 278 M vs 85.65 M trainable, CPU, hyperparameters, epoch selection. (6) Results table and interval overlap. (7) Under-triage definitions and numbers. (8) INSUFF→U1 analysis and hypothesis. (9) Integration status: not integrated. (10) Next steps.

**10-minute demonstration script.** Start Streamlit 10 minutes early (`SETUP_AND_RUN_GUIDE.md`). 1 min: disclaimer banner. 2 min: mild Hinglish (shows U2 over-triage, specialist abstains). 1.5 min: emergency sentence, red-flag banner. 1.5 min: Devanagari chest-pain disagreement. 1 min: "dard" and "Tabiyat theek nahi lag rahi" (INSUFF). 0.5 min: validation (empty, digits, 600 chars). 1 min: slide on XLM-R results and the INSUFF finding (not part of the app). 0.5 min: optional Track B (English). 1 min: limitations and closing. Presenter cautions: `DEMO_SCRIPT.md`.

**Closing statement.** "This project does not show that a model can triage patients. It shows a careful way to test, and fail to test, whether text models are using meaning or authoring shortcuts, with results, errors and limits reported as they are. The next step is data that clinicians and native speakers have reviewed, and an evaluation that has not been seen."
