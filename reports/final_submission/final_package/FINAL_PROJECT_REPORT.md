# Multilingual Complaint Triage from Short Text: A Synthetic English–Hindi–Hinglish Dataset, a Shortcut Audit, and Exploratory TF-IDF and XLM-R Baselines

**Document type:** preliminary project and methodology report with exploratory results. It is not a validated experimental study, and it makes no claim of clinical validity, clinical safety, deployment readiness or novelty.

**Writing and tool disclosure:** the experiments, code and analysis were produced in an AI-assisted development workflow. The student is responsible for understanding and defending every statement; the viva preparation file lists what must be understood personally. (The institution's own disclosure wording should be added where its rules require it.)

---

## Abstract

People in India describe health complaints in English, Devanagari Hindi, Romanized Hindi and Hinglish (Hindi–English code-mixing). Published triage systems rely on trained clinicians and vital signs, not on free text, so it is unclear what a text-only model can learn from such complaints. This report describes MEDiTRIAGEAI-HX, a synthetic dataset of 367 scenarios built from 86 hand-authored concept families (1,468 original texts, plus additional phrasings and style variants in later versions), with five urgency levels (U1 most urgent to U5), flags for insufficient information and out-of-scope text, and 13 specialist groups. All text and labels were authored by an AI system from a deterministic lexicon; no clinician and no native speaker has reviewed them.

An audit showed that authoring artefacts were a strong shortcut: third-person wording marked the most urgent class in 85% of the first-version texts, and a classifier that saw only surface structure reached macro-F1 0.404 on that version. A revision with style counterfactuals lowered the association between person style and urgency (Cramér's V 0.607 to 0.177 on pooled English texts) but did not remove structural cues. We then evaluated two baselines on a family-level split (45 training, 16 development and 25 evaluation families) using the same seven urgency classes: a fixed-configuration TF-IDF logistic-regression model and one run of a fine-tuned `xlm-roberta-base`. Macro-F1 was 0.489 (development) and 0.537 (evaluation) for TF-IDF, and 0.525 and 0.625 for XLM-R. The family-level 95% intervals overlap, the XLM-R result comes from one seed with the word-embedding layer frozen, and neither model is safe: 28–36% (TF-IDF) and 22–30% (XLM-R) of truly urgent documents were rated less urgent. XLM-R also labelled 66 of 160 insufficient-information evaluation documents as the most urgent class, almost all from three families and mostly from third-person wording. Development and evaluation partitions were inspected during review and are not a sealed test. We conclude that the resource currently supports methodology and shortcut analysis, not claims of clinical understanding or cross-language generalisation.

## 1. Introduction

Triage assigns urgency to a patient before full assessment. Established scales such as the Australasian Triage Scale, the Emergency Severity Index, WHO paediatric triage and the Canadian Triage and Acuity Scale combine presenting complaint with vital signs, clinical discriminators or expected resource use [4–6, 9]. A parallel literature evaluates how well such systems predict outcomes [7, 8]. None of them is designed for a model that sees only a short sentence typed or spoken in everyday language.

That sentence, in India, may be English, Hindi in Devanagari, Hindi in Latin letters, or a mixture of both. Romanized Hindi has no standard spelling, and code-mixing changes the vocabulary within a sentence. This report asks a narrow question: using a small, transparent, synthetic resource, how well can simple and pretrained-transformer text classifiers recover an urgency label, and how much of what they recover is genuine signal rather than an artefact of how the data were written?

The sections below document what was built, how it was audited, what the two baselines achieve and, as importantly, what they cannot show.

## 2. Problem statement

Given a short complaint in one of four language forms, predict (a) an urgency level, (b) a specialist group, and (c) whether the text carries too little information or is not a clinical complaint. The experiments reported here address urgency only; the specialist task is described for completeness and evaluated only with the TF-IDF baseline.

The labels in this study are *derived from the stated text*: the most urgent feature the sentence states fixes the level, and unstated information is never inferred. That is a different construct from a clinician's triage decision, which uses vital signs and examination.

## 3. Motivation and objectives

Code-mixed and romanised health text is common in India, yet public triage tools and public code-mixed benchmarks address different needs [2, 3]. The practical motivation is a research one: before any triage-support system could be considered, we need a transparent test-bed in which the label is known and every example is traceable.

Objectives:
1. Construct a reproducible synthetic dataset with scenario-linked variants in four language forms.
2. Audit it for shortcuts that would let a classifier succeed without understanding the complaint.
3. Define a family-level evaluation design that keeps related scenarios together.
4. Establish an honest lexical baseline (TF-IDF) and a pretrained multilingual transformer baseline (XLM-R), and compare them on identical records.
5. Build a research prototype with input validation and clear safety disclosures.

Understanding is not an objective that this study can claim to have reached; objectives 2–4 are how we test for its absence.

## 4. Related work

**Triage systems and standards.** The Australasian Triage Scale policy [4], the Emergency Severity Index handbook [5], the WHO paediatric emergency triage guideline and ETAT training material [6], the Canadian CTAS revision position statement [9] and Indian primary-care emergency guidance [10] all define urgency from clinical discriminators, vital signs or resource needs. Five levels are common to several scales, whereas ETAT and the Indian scheme use fewer tiers. The five levels used here are a design choice and are not equivalent to any of those scales. Empirical work on the Manchester Triage System [7] and a systematic review of triage-system performance [8] show that validity differs by setting and outcome measure, which is one reason this study avoids any clinical-agreement claim.

**Multilingual and code-mixed NLP.** XLM-R is a transformer pretrained by masked-language modelling on text in 100 languages [1]. GLUECoS is a benchmark for English–Hindi and English–Spanish code-switched tasks [2], and CoSDA-ML shows that synthetic code-switching can improve cross-lingual transfer [3]. These works motivate the choice of a multilingual encoder and the use of synthetic variants; they do not address triage.

**Prior art on Hinglish health text.** Our literature search was limited and undocumented in detail. Candidate prior work was not verified and is therefore not cited, and this section should not be read as a complete survey.

## 5. Research gap and carefully qualified contribution

In a limited search we did not find a triage-oriented resource with scenario-linked variants across English, Hindi, Romanized Hindi and Hinglish. This is an observation, not a novelty claim; the prior-art search is incomplete.

The contributions that the evidence supports are:
- a documented, seeded construction protocol with provenance and hash-checked dataset versions;
- a shortcut audit and counterfactual revision, with the negative findings kept;
- a family-level split and exploratory baselines, reported with intervals and with failure analysis;
- a research prototype whose limits are stated in its own interface.

## 6. Clinical standards and taxonomy

Urgency runs from U1 (most urgent) to U5. Three further labels describe the text rather than the patient: *insufficient information* (INSUFF), *out of scope* (OOS), and an `uncertain` flag with an adjacent alternative level where missing information could change the level. Thirteen specialist groups are used (general medicine, cardiology, respiratory, neurology, gastroenterology, general surgery, orthopaedics, ENT, ophthalmology, dermatology, obstetrics–gynaecology, psychiatry, urology–nephrology); paediatrics is treated as an age attribute rather than a group.

For this experiment INSUFF and OOS were kept as classes of their own, giving seven urgency-task classes. Merging them into the five urgency levels would have hidden a clinically relevant distinction: a model should say "I cannot tell" instead of assigning an urgency.

The rules were written from public triage principles. Official CTAS and Manchester text and the WHO adult triage tool were not available in verified form, and no clinician has reviewed the taxonomy.

## 7. Dataset development methodology

**Why synthetic data.** Real patient complaints in these language forms were not available to us, and credentialed hospital data (MIMIC-IV-ED, MC-MED) are English-only, restricted, and not to be transferred to external services. A synthetic resource lets every label be derived from a stated specification and every variant be traced to its scenario, which is the property needed to test for shortcuts. The cost is that the data are not real speech and may not resemble real complaints.

**Construction.** (1) Concept authoring: 86 concept families. (2) Seeded generation of scenario specifications (neutral duration, onset, associated symptoms, context). (3) Label assignment from the specification before wording. (4) Rendering into four language forms. (5) Provenance and quality checks with hashed versions.

**Versions.** v1.0: 367 scenarios, 1,468 original texts. v1.1: adds an independent phrasing per family. v1.2: adds style counterfactuals and surface variants. Scenario counts per class: U1 40, U2 76, U3 88, U4 71, U5 60, INSUFF 24, OOS 8.

**Language quality.** Review was automated only (script consistency, anchor terms): 2 of 1,032 worksheet rows were flagged and 50 rows carry uncertain terms. No native speaker has reviewed any Hindi, Romanized or Hinglish text, and no clinician reviewed labels.

**Shortcut audit.** In v1.0, observer wording ("my father…") marked U1 in 85% of texts; it fell to 43.6% in v1.2. Person-style association (Cramér's V) fell from 0.607 (v1.0 originals) to 0.177 (pooled v1.2 English texts). A structure-only classifier (length, punctuation, case, script share) scored macro-F1 0.404 on v1.0, 0.315 on v1.1 and 0.359 on v1.2. The style-counterfactual set on its own is reverse-confounded (0% observer wording in U1, 95–100% in U2–U5), so it must be pooled with the originals.

**Family-level split S2.** All variants of a concept family, and manually defined clusters of related families, stay in one partition. Partitions: 45 training, 16 development and 25 evaluation families (189, 72 and 106 scenarios; 2,532, 956 and 1,404 documents). A TF-IDF near-duplicate check found no cross-partition pair above 0.5 cosine similarity (maximum 0.271). Coverage limits: no evaluation family for CARDIO; no INSUFF or OOS family in development. **All partitions were inspected during dataset review. There is no sealed test set.** The earlier split S1 left seven of 13 specialist groups with no test family and was replaced.

## 8. System architecture

The repository holds two separate application tracks that share no trained model.

**Track A, MediTriageAI-HX (Streamlit, localhost).** Input validation (empty, digits only, over 500 characters, fewer than three words), script detection, a rule-based red-flag screen with emergency guidance (India: 112), and the TF-IDF logistic-regression baseline (it abstains below probability 0.35, an untuned threshold). Further tabs run an XLM-R dual-head inference path whose checkpoint (`results/xlm_roberta_large/checkpoint.pt`) is an **untrained step-0 export** with an `xlm-roberta-base` backbone, despite the folder name. Those tabs show tokenisation and tensor shapes only.

**Track B (FastAPI + React, localhost).** A separate English emergency-department application: a sentence-embedding encoder, TF-IDF and six vital signs feed a LightGBM model that outputs ESI-level probabilities with a conformal-risk threshold. Its model artefacts come from credentialed MIMIC-IV-ED data held locally. Its Hindi and Hinglish output is a hand-written lexicon re-rendering of the English input, not multilingual understanding.

**The fine-tuned XLM-R experiment (Section 10) is not part of either application.** It is a separate research run whose checkpoint is stored in `results/xlmr_base_hx_urgency/`; no application code loads it.

**Why the red-flag screen is separate from the classifier.** The classifier is weak and can under-triage, so emergency messaging must not depend on it. The screen is a transparent keyword rule, unvalidated and without measured sensitivity, whose only role is to show escalation text. When the two disagree (for example a Devanagari chest-pain complaint flagged by the screen and rated U3 by the baseline), the interface tells the user to follow the emergency warning, not the model.

There is no database, authentication layer or cloud deployment.

## 9. TF-IDF baseline

**Method.** TF-IDF represents a text as a sparse vector of word weights: term frequency, scaled by how rare the word is across the training documents. Word 1–2-grams (minimum document frequency 2, sublinear term frequency) feed a logistic-regression classifier with balanced class weights. We also report a character 2–5-gram variant, a structure-only model, a majority-class predictor and a label-permuted control. All configurations were fixed in advance; nothing was tuned or selected on the evaluation partition.

**Why TF-IDF.** It is transparent, cheap, reproducible, and sets the floor that any transformer has to beat. A transformer that does not clearly exceed it has not shown it uses more than word overlap.

**Results.** Urgency macro-F1 over present classes (95% family-level bootstrap interval):

| Model | Development | Evaluation |
|---|---|---|
| Majority class | 0.096 | 0.054 |
| Structure-only | 0.264 | 0.282 |
| TF-IDF word | 0.489 [0.339, 0.590] | 0.537 [0.417, 0.630] |
| TF-IDF character | 0.455 [0.313, 0.569] | 0.572 [0.451, 0.655] |
| Label-permuted control | 0.158 | 0.120 |

Specialist macro-F1 was 0.094 / 0.169 (word) and 0.168 / 0.239 (character). Cross-script transfer collapses (English to Hindi 0.080), and cross-language agreement of 0.25–0.27 compares with 1.0 for a constant predictor, so agreement alone is uninformative. Training on all text kinds rather than originals only raised evaluation macro-F1 from 0.453 to 0.537 (single run).

## 10. XLM-R-base fine-tuning methodology

**Model.** `xlm-roberta-base` (about 278 M parameters), pretrained on multilingual text [1], with a randomly initialised sequence-classification head for the seven urgency classes. *Pretraining* means the encoder had already learned from large unlabelled multilingual text; *fine-tuning* means we continued training the weights on our labelled training families. The model was not trained from scratch. It was chosen because it is a standard multilingual encoder covering Hindi and English, with a SentencePiece subword vocabulary that can represent Devanagari and Latin-script text without a separate language-specific tokeniser, and because the base size fits the available hardware.

**Setup.** Training partition: S2 train only (2,532 documents). Seed 20261214. Three epochs, AdamW, learning rate 2×10⁻⁵, weight decay 0.01, linear schedule with 10% warm-up, batch size 16, maximum 64 tokens (no training or development text was truncated), weighted cross-entropy with balanced class weights, gradient clipping 1.0. Checkpoint selection used development macro-F1 only. Evaluation partition scored once after selection. No hyper-parameter search; a single configuration was run.

**Why the embeddings were frozen.** The word-embedding matrix holds about 192 M of the 278 M parameters. Updating it requires gradients and optimiser state for all of them, which needs about 4.5 GB of memory; the machine had roughly 2.6 GB free. Freezing the embeddings left 85,650,439 trainable parameters (all encoder layers, layer norms and the classification head). This is a memory-driven compromise, not a scientific choice, and full fine-tuning may give different results.

**Why CPU.** No GPU was available (PyTorch 2.4.1 CPU build, no CUDA). Training took about 36 minutes on 12 cores, with no mixed precision. Because of this we could run one configuration and one seed only.

**Reproducibility incident.** A launch mistake started two identical training processes (same seed, same output folder) for part of the run. I stopped the later one and the earlier one finished. The saved log and checkpoint come from one process, the training metrics look internally consistent, and the run was not repeated from a clean single launch. CPU training is not guaranteed bit-for-bit repeatable, so a clean re-run may give slightly different numbers. Until it is repeated, the XLM-R result should be read as a single, slightly irregular run.

The dataset version, split map and checkpoint are recorded with SHA-256 hashes in `results/xlmr_base_hx_urgency/manifest.json`.

## 11. Experimental results

All figures below use the same records and labels for both models (checked document by document on the saved predictions: 956 development and 1,404 evaluation records identical). The TF-IDF model was re-fitted with its fixed configuration for this comparison and reproduced 0.489 and 0.537 exactly. The bootstrap intervals for TF-IDF in this table differ by up to about 0.02 (upper bound, evaluation) from those in Section 9 because the resampling was re-run with a different random state; the resampled quantity is the same.

| Metric | Split | XLM-R-base (fine-tuned) | TF-IDF word |
|---|---|---|---|
| Macro-F1, present classes | dev (n=956; 5 classes) | 0.525 [0.366, 0.647] | 0.489 [0.333, 0.599] |
| Macro-F1, present classes | eval (n=1,404; 7 classes) | 0.625 [0.508, 0.706] | 0.537 [0.415, 0.609] |
| Macro-F1, U1–U5 rows only | eval | 0.572 | 0.521 |
| Balanced accuracy | dev / eval | 0.524 / 0.626 | 0.519 / 0.514 |
| Accuracy | dev / eval | 0.495 / 0.571 | 0.464 / 0.502 |

Selected epoch: 3 (development macro-F1 0.426, 0.499, 0.525 for epochs 1–3). The training loss fell much faster than the development score rose, which points to strong fitting of the training families.

**Why the confidence intervals prevent a superiority claim.** The intervals come from resampling whole families, because documents within a family are near-paraphrases. With only 16 to 25 families the intervals are wide (about ±0.1), and the XLM-R and TF-IDF intervals overlap on both splits. The development difference (0.036) is well inside that noise; the evaluation difference (0.088) is suggestive but comes from one seed. We did not run a paired test. The defensible statement is that XLM-R is comparable to or modestly above TF-IDF on these exposed partitions, not that it is better.

Part of the evaluation advantage arises in INSUFF and OOS classes that the development partition cannot test (OOS recall 0.981 versus 0.519). Restricted to U1–U5 rows the gap is 0.051.

## 12. Error and under-triage analysis

**Definitions (project definitions, not clinician-validated).** *Urgent* means a true label of U1 or U2. *Under-triage (any)* means an urgent document predicted U3, U4 or U5. *Severe under-triage* means predicted U4 or U5. *Over-triage* means a less urgent document predicted as more urgent. Figures are at document level and rest on only 2–7 families per urgent class.

| Split | Model | Urgent docs | Any | Severe | Predicted INSUFF/OOS |
|---|---|---|---|---|---|
| dev | XLM-R | 344 | 0.215 | 0.023 | 0.017 |
| dev | TF-IDF | 344 | 0.279 | 0.151 | 0.006 |
| eval | XLM-R | 440 | 0.300 | 0.098 | 0.000 |
| eval | TF-IDF | 440 | 0.357 | 0.155 | 0.030 |

Even the fine-tuned model rates 30% of urgent evaluation documents as less urgent. The main confusion is between U2 and U3: for XLM-R, 83 of 284 U2 documents were predicted U3 and 101 of 324 U3 documents were predicted U2.

**Insufficient-information documents predicted as U1.** Of 160 INSUFF evaluation documents, XLM-R predicted INSUFF for 80, U1 for 66, U2 for 8, and other classes for 6; TF-IDF predicted INSUFF for 84 and U1 for 15.

Why this matters: a complaint such as "something is wrong, I cannot explain" carries no urgency information. A system that labels it most urgent produces over-triage, which is safer than under-triage for a single patient, but it also destroys the purpose of the INSUFF class: the user should be asked for more information, not told the situation is critical. At scale, such alerts would swamp real emergencies.

Inspecting the saved predictions shows where the errors are. All 66 come from the three INSUFF evaluation families, and 40 of them are style-counterfactual texts written in third-person wording, for example "He says something is wrong with him but cannot explain what" and "My neighbour is not okay, can someone help?". That matches the shortcut found in the audit, in which observer wording was associated with the most urgent class in the training data. This is a plausible explanation supported by the pattern of errors, but we did not run an ablation that proves it. It also means that only three families sit behind this headline count.

**Language.** Evaluation macro-F1 (XLM-R / TF-IDF): English 0.614 / 0.504, Hindi 0.660 / 0.477, Romanized 0.549 / 0.537, Hinglish 0.666 / 0.603. The ordering differs between development and evaluation, and each language slice shares the same families, so these are not independent tests. All four language forms were present in training, so no cross-language transfer was tested.

## 13. Discussion

TF-IDF is well above the majority, structure-only and permuted controls, and fine-tuned XLM-R is comparable to or somewhat above it. Because the labels follow the same lexicon that generated the text, much of the measured signal is recovery of authored cues. The structure-only score (0.26–0.28) shows that stylistic shortcuts remain, and the INSUFF-to-U1 errors show that a pretrained model can learn such a shortcut quickly.

The finding with the most practical consequence is under-triage: between 22% and 36% of urgent documents are rated less urgent, depending on model and split. Neither model could be used as a triage component, and the rule-based red-flag screen exists for that reason, although it too is unvalidated.

Cross-language generalisation has not been established. The collapse of cross-script TF-IDF transfer and the trivial agreement of a constant predictor show how easily agreement statistics mislead, and the XLM-R run, trained on all four forms together, cannot answer the question either. A fair test would train on some language forms and test on others, on families unseen in training.

The consistency-learning hypothesis (H1: encourage equal predictions across language variants of the same scenario) was not implemented and not tested. It requires a matched multitask baseline, several seeds and a sealed set, none of which exist yet.

## 14. Limitations

1. Data are synthetic and AI-authored; labels derive from the generating lexicon. Scores measure agreement with those rules, not clinical truth.
2. No clinician review of labels and no native-speaker review of language.
3. All partitions are exposed; there is no sealed test set. The XLM-R evaluation partition was scored once, but it had already been inspected.
4. Tiny family counts (45, 16 and 25) and 2–7 families behind each urgent class. Intervals are wide.
5. One seed and one configuration for XLM-R; no variance estimate; a duplicate-process launch incident.
6. Embedding layer frozen and maximum length 64 for memory reasons; CPU only.
7. The development partition has no INSUFF or OOS family, so checkpoint selection could not consider them; CARDIO has no evaluation family.
8. Under-triage is defined by the project and is not clinician-validated.
9. The red-flag screen is an unvalidated keyword list with unmeasured sensitivity and specificity.
10. The new XLM-R checkpoint is not integrated into any application; the Streamlit XLM-R tabs still use the untrained step-0 checkpoint.
11. No cross-language transfer experiment, no H1 experiment, no specialist-task transformer.
12. Two unharmonised taxonomies (HX urgency versus ESI in Track B).
13. Literature coverage is incomplete; some references are partly unverified (see References).

## 15. Ethical and safety considerations

The system is a research demonstration. It is not a medical device, must not inform care decisions, and does not replace a clinician or emergency assessment. The interface always shows emergency guidance (in India, 112), states that the absence of a red flag does not imply safety, warns when the rule-based screen and the model disagree, and abstains at low confidence (an untuned threshold). Under-triage is the principal hazard.

Credentialed patient data (MIMIC-IV-ED, MC-MED) remained on the local machine; no patient-level data, notes or embeddings were uploaded to any external service. An optional external-language-model note in the prototype is off by default and is intended for synthetic text only. Synthetic data must not be presented as real patient data. Any real deployment would require clinical validation, native-speaker review, a prospectively collected sealed test set, bias and fairness assessment across language groups, and regulatory review.

## 16. Conclusion

This work produced a documented synthetic multilingual triage-text resource, an audit that found and partly reduced its shortcuts, and two exploratory baselines on a family-level split. A fine-tuned XLM-R-base reached macro-F1 0.525 (development) and 0.625 (evaluation) against 0.489 and 0.537 for TF-IDF, but the intervals overlap, only one seed was run, and both models under-triage a substantial share of urgent documents. XLM-R also treated many insufficient-information texts, mostly in third-person wording, as the most urgent class.

The results do not show clinical understanding, cross-language generalisation or safety. The next steps that would change that are: author new concept families, build a sealed evaluation set, obtain native-speaker and clinician review, repeat the XLM-R run with several seeds and without frozen embeddings if hardware allows, test transfer across language forms, and then compare a consistency-learning method with a matched baseline.

## References

1. Conneau A, et al. Unsupervised Cross-lingual Representation Learning at Scale. Proc. ACL 2020, pp. 8440–8451. DOI 10.18653/v1/2020.acl-main.747. *(Primary research; supports the description of XLM-R pretraining on 100 languages.)*
2. Khanuja S, Dandapat S, Srinivasan A, Sitaram S, Choudhury M. GLUECoS: An Evaluation Benchmark for Code-Switched NLP. Proc. ACL 2020, pp. 3575–3585. DOI 10.18653/v1/2020.acl-main.329. *(Benchmark; supports the code-switching benchmark statements.)*
3. Qin L, Ni M, Zhang Y, Che W. CoSDA-ML: Multi-Lingual Code-Switching Data Augmentation for Zero-Shot Cross-Lingual NLP. Proc. IJCAI 2020, pp. 3853–3860. DOI 10.24963/ijcai.2020/533. *(Primary research; supports the statement about code-switching augmentation.)*
4. Australasian College for Emergency Medicine. Policy on the Australasian Triage Scale (P06), version 5, November 2023. https://policy.acem.org.au/index.php/policies-menu/p06-policy-on-the-australasian-triage-scale . *(Standard; primary page opened. The companion G24 guideline's current version is unverified and is not cited as a source of any claim.)*
5. Gilboy N, et al. Emergency Severity Index: Implementation Handbook, Version 4. AHRQ Publication No. 12-0014, 2012 ed. Agency for Healthcare Research and Quality. GovInfo record: https://www.govinfo.gov/app/details/GOVPUB-HE20_6500-PURL-gpo23161 . *(Standard; record opened, full text not read here; the record lists one personal author, further authors unverified.)*
6. World Health Organization. Paediatric emergency triage, assessment and treatment: care of critically-ill children (updated guideline), 2016, ISBN 9789241510219; and WHO, Emergency Triage Assessment and Treatment (ETAT) course: manual for participants, 2005. *(Guideline and training material; WHO record pages opened.)*
7. Zachariasse JM, Seiger N, Rood PPM, Alves CF, Freitas P, Smit FJ, Roukema GR, Moll HA. Validity of the Manchester Triage System in emergency care: A prospective observational study. PLoS ONE 2017;12(2):e0170811. DOI 10.1371/journal.pone.0170811. *(Primary research; supports the statement that validity varies by setting.)*
8. Zachariasse JM, van der Hagen V, Seiger N, Mackway-Jones K, van Veen M, Moll HA. Performance of triage systems in emergency care: a systematic review and meta-analysis. BMJ Open 2019;9(5):e026471. DOI 10.1136/bmjopen-2018-026471. *(Systematic review; same supported statement.)*
9. Bullard MJ, Musgrave E, Warren D, Unger B, Skeldon T, Grierson R, van der Linde E, Swain J. Revisions to the Canadian Emergency Department Triage and Acuity Scale (CTAS) Guidelines 2016 [CAEP Position Statement]. Canadian Journal of Emergency Medicine 2017;19(Suppl 2):S18–S27. DOI 10.1017/cem.2017.365. *(Position statement; the official CTAS text itself is unverified.)*
10. National Health Systems Resource Centre / Ministry of Health and Family Welfare, Government of India. Operational Guidelines for Management of Common Emergencies, Burns and Trauma at Primary Care Level. *(**Unverified:** the PDF could not be read; year and edition unconfirmed. Cited only for the general statement that Indian primary-care guidance uses fewer tiers.)*

Reference status: refs 1–3, 4, 7, 8 and 9 were checked on primary or publisher records; refs 5 and 6 on record pages only; ref 10 and the G24 version remain unverified. Details: `FINAL_LITERATURE_REVIEW_AUDIT.md`.
