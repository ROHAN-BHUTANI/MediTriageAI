# MediTriageAI: Multilingual Emergency Triage Framework
### Final Internship and Project Report (revised and extended edition)

> **How to use this file.** Part 0 reproduces the official front matter of the original report as printed (text transcribed from the PDF without editing; the certificate and signature images are unmodified extracts kept in `original_extract/`). When this report is typeset for submission, insert the original PDF pages 1–6 (title page, declaration, contents, certificate, personnel details, acknowledgment) in place of Part 0. Nothing in Part 0 was rewritten, corrected or recreated. Everything after Part 0 is new or revised technical content. The original PDF is unchanged.

---

# PART 0: OFFICIAL FRONT MATTER (preserved from the original report)

## Title page (original page 1)
Industrial Interaction Report on
**MediTriageAI: Multilingual Emergency Triage Framework**

Submitted in partial fulfilment of the requirement for the award of the degree of BACHELOR OF TECHNOLOGY IN COMPUTER SCIENCE & ENGINEERING

Submitted by: Student Name: Rohan Bhutani  University Roll No.: 2023571
Department of Computer Science and Engineering, Graphic Era (Deemed to be University), Dehradun, Uttarakhand, 2026-27

## Candidate's declaration (original page 2)
I hereby certify that the work which is being presented in the Industrial Interaction report entitled "MediTriageAI: Multilingual Emergency Triage Framework" in partial fulfillment of the requirements for the award of the Degree of Bachelor of Technology in Computer Science and Engineering in the Department of Computer Science and Engineering of the Graphic Era (Deemed to be University), Dehradun shall be carried out by the undersigned under the supervision of Mr. Chitransh Bose, Department of Computer Science, Company Name Machine Learning Research Group (MLRG).

Student Signature *(signature image: `original_extract/page02_img0_Image1.jpg`)*
Student Name: Rohan Bhutani · University Roll Number: 2023571 · Branch: CSE

## Copy of certificate (original page 4)
*Internship Completion Certificate, Certificate No.: MLRG/2026/CB/09, dated July 30, 2026, issued to Rohan Bhutani for the internship under the Machine Learning Research Group (MLRG), project title "MediTriageAI: Multilingual Emergency Triage Framework", project mentor Mr. Chitransh Bose, signed.* Unmodified image: `original_extract/page04_img0_Im6.png`.

## Organizational personnel details (original page 5)
Table 1. Contact information of project authorities and mentors

| Role / Position | Name & Designation | Contact Information |
|---|---|---|
| Project Mentor | Mr. Chitransh Bose (Lead Researcher) | +91 7302608468 |
| Faculty Guide | Mr. Chitransh Bose (Department of CSE) | mlrg.cse@geu.ac.in |
| Organization Unit | Machine Learning Research Group (MLRG) | mlrg.cse@geu.ac.in |
| Host Department | Dept. of Computer Science & Engineering, Graphic Era University | |
| University Address | Dehradun, Uttarakhand, India | www.geu.ac.in |

## Acknowledgment (original page 6)
I express my deepest gratitude to my project mentor and faculty guide, Mr. Chitransh Bose, and the entire team at the Machine Learning Research Group (MLRG) for providing an exceptional environment to execute my industrial training from 1st June 2026 to 15th July 2026. His constant technical guidance, insightful feedback, and deep architectural domain knowledge were fundamental in bringing the MediTriageAI framework to fruition.

I extend my sincere thanks to the Department of Computer Science and Engineering, Graphic Era (Deemed to be University), Dehradun, for supporting this research internship and fostering an environment conducive to cutting-edge research.

Finally, I express my appreciation to my family and peers whose support enabled the successful completion of this internship project.

> **Notes for the student, outside the preserved text (not edits):** the original contains an internal date mismatch (Acknowledgment: 1 June – 15 July 2026; Chapter 2: 15 June – 30 July 2026; certificate dated 30 July 2026) and placeholder wording in the declaration ("Company Name"). Confirm the correct dates and wording with your mentor and department before final submission. See `HISTORICAL_CLAIMS_AUDIT.md` §A. An additional acknowledgement of the AI-assisted development workflow, if your institution requires one, should be added by you in your own words.

---

# PART 1: ABSTRACT AND READER'S GUIDE

## Abstract
MediTriageAI began as an attempt to classify short Hinglish health complaints into a medical department and an urgency level using a multilingual transformer with an extended vocabulary. The original report described this design and quoted validation accuracies of about 89.9% (department) and 88.0% (severity). A later audit of the repository could not reproduce those figures: the only transformer checkpoint is an untrained step-0 export, the training data were synthetic perturbations of public transcriptions with severity labels from a regex heuristic that are about 96% one class, and several architectural details in the original report differ from the code.

The work was therefore redirected towards a transparent research test-bed. It built MEDiTRIAGEAI-HX, a synthetic dataset of 367 scenarios from 86 hand-authored concept families in four language forms (English, Devanagari Hindi, Romanized Hindi, Hinglish), audited it for authoring shortcuts, and evaluated two baselines on a family-level split (45 training, 16 development, 25 evaluation families): a fixed TF-IDF logistic-regression model (urgency macro-F1 0.489 development, 0.537 evaluation) and one run of `xlm-roberta-base` fine-tuned on CPU with frozen word embeddings (85.65 million of 278.05 million parameters trained; epoch 3 selected; macro-F1 0.525 and 0.625). Intervals overlap, the XLM-R result comes from one seed, a duplicate training process was started by mistake during the run, 22–36% of urgent documents are under-triaged by either model, and XLM-R labelled 66 of 160 insufficient-information evaluation documents as the most urgent class (three families, mostly third-person wording).

Two application tracks exist: a Streamlit research prototype (synthetic multilingual data, TF-IDF model, rule-based red-flag screen, an untrained XLM-R inference path) and a separate English FastAPI + React emergency-department application. The fine-tuned XLM-R checkpoint is not part of either. The work demonstrates a documented methodology with negative results. It does not demonstrate clinical validity, cross-language generalisation or deployment readiness.

## How this report relates to the original
| Original report | This report |
|---|---|
| 12 pages; claims of a trained dual-head model with ~89.9% / ~88.0% accuracy | Same project, re-audited. Each historical claim carries a status (Table 3.1) |
| Single architecture | Proposed, implemented, experimental and current components are separated (Chapter 3) |
| No evaluation detail | Methodology, baselines, error analysis, limitations (Chapters 5–10) |

---

# PART 2: ORGANISATION AND ROLE (original content, qualified)

## 2.1 About the organisation (original Chapter 1)
The original report describes the Machine Learning Research Group (MLRG) as a research group within Graphic Era (Deemed to be University), Dehradun, working on machine learning, deep learning and natural language processing for healthcare and societal problems, with a focus on transformer architectures, multilingual representations, low-overhead inference, multi-task learning and CPU-safe optimisation. (Organisational statements are the original author's and were not audited here.)

## 2.2 Work responsibilities (original Chapter 2) with verification status
The original lists five responsibilities. They are kept, with what the repository now supports.

| Original responsibility | Status today |
|---|---|
| Data pipeline engineering: ingesting and formatting "17,996 medical case logs (15,996 train / 2,000 validation)" | The pipeline exists, but no 17,996-row file exists. The legacy data were synthetic perturbations of public MTSamples transcriptions. See Table 3.1 |
| Tokenizer lookup-table modification for Hinglish slang | Implemented in `src/vocab_injection.py`: 39 variant tokens initialised (not 7), as spelling variants of the same word |
| Semantic weight anchoring with PyTorch warm-start copying | Mechanism implemented; anchors are canonical Hinglish spellings, not English words such as "pain" |
| Dual-head multi-task architecture (department + severity) | Implemented with 13 departments and 5 severity levels; heads are single linear layers |
| Live dashboard using the Python `rich` library | Component exists (`src/dashboard.py`); not exercised in a completed training run |

---

# PART 3: PROJECT HISTORY AND STATUS OF EACH COMPONENT

The project had three lineages. They are described separately because the original report merged them.

| Lineage | Description | Status |
|---|---|---|
| **A. Legacy MediTriageAI (original report)** | XLM-R-base with vocabulary extension and two linear heads (13 departments, S1–S5) on synthetic Hinglish perturbations of MTSamples | **Implemented as code; never trained to a reportable result.** The checkpoint is an untrained step-0 export (epoch 0, global step 0). The directory name `xlm_roberta_large` is misleading; the backbone is `xlm-roberta-base` |
| **B. TriageSafe** | English emergency-department urgency model (ESI) with LightGBM, retrieval features and conformal risk control; FastAPI + React app | **Implemented; separate system.** Local artefacts from credentialed MIMIC-IV-ED |
| **C. MEDiTRIAGEAI-HX** | Synthetic multilingual complaint dataset, shortcut audits, family-level split, TF-IDF and XLM-R baselines, Streamlit research prototype | **Current implementation** |

## Table 3.1 Historical claims audit (summary of `HISTORICAL_CLAIMS_AUDIT.md`)
| Original statement | Corrected or qualified statement | Status |
|---|---|---|
| 17,996 case logs, 15,996 / 2,000 | No such file. Legacy files hold 4,593 + 13,779 rows (15,141 unique texts); the closest processed file has 16,030 rows (12,853 / 1,587 / 1,590). Text is synthetic (Hinglish perturbation of public MTSamples transcriptions); severity labels come from a regex heuristic, 96.1% one class | Unverified count; data nature corrected |
| 7 custom tokens (drd, bkar, shans, bhut, darad, tabiyat, shikayat) | The code initialises 39 variant tokens (42 chunks). Only bhut, darad and tabiyat appear among the seven; drd, bkar, shans and shikayat do not | Contradicted |
| Warm-start anchoring drd←pain, bkar←fever, shans←breath | Anchors are canonical Hinglish spellings of the same word (for example nahin→nahi); the mechanism (embedding clone) is real | Partly verified |
| Dual-head network on XLM-R, d_model 768, [CLS] pooling | As described | Verified |
| Heads "768→256→ReLU" | Single linear layers | Contradicted |
| 10 departments | 13 department classes | Contradicted |
| 5 severity levels | S1–S5 | Verified |
| Loss 1.0·L_spec + 1.2·L_sev | Default weights in `src/model.py`; no completed run shows their effect | Defaults verified |
| ~89.9% specialist, ~88.0% severity accuracy | No checkpoint reproduces them. On the legacy validation split, a majority-class predictor gets severity accuracy 0.9559 and department accuracy 0.3214; a class-balanced TF-IDF baseline gets 0.9748 (macro-F1 0.6626) and 0.3516 (macro-F1 0.2482). An 88% severity accuracy would be below the trivial majority score | Unverified; not used in this report |
| "Robust baseline for low-latency emergency routing" | No latency measurement; no trained model | Unsupported |

The numbers 89.9% and 88.0% are **not** used anywhere else in this report as results.

---

# PART 4: PROBLEM, MOTIVATION AND LITERATURE REVIEW

## 4.1 Problem
People in India describe symptoms in English, Devanagari Hindi, Romanized Hindi and Hinglish. Romanized Hindi has no standard spelling ("dard", "drd", "darad"), and code-mixing mixes vocabularies within a sentence. Subword tokenizers fragment unfamiliar spellings; for example the base XLM-R tokenizer splits "drd" into "▁dr" + "d" and "bkar" into "▁b" + "kar" (checked). The question studied is narrower than the title of the original report suggests: how much urgency information can simple and pretrained-transformer classifiers recover from short complaints, and how much of that is real signal rather than an authoring artefact?

## 4.2 Objectives
1. Document honestly what the original MediTriageAI implemented and what it did not.
2. Build a traceable synthetic multilingual dataset and audit it for shortcuts.
3. Use a family-level evaluation design and report baselines with intervals.
4. Compare a TF-IDF baseline with a fine-tuned multilingual transformer on identical records.
5. Provide a research prototype with input validation and clear safety limits.

## 4.3 Literature review
**Triage standards.** The Australasian Triage Scale policy [4], the Emergency Severity Index handbook [5], WHO paediatric emergency triage and ETAT material [6], the Canadian Triage and Acuity Scale revision statement [9] and Indian primary-care emergency guidance [10] define urgency from clinical discriminators, vital signs or expected resources. They are used by trained staff and are not designed for text-only classification. Five levels are common to several of them, but ETAT and the Indian scheme use fewer tiers; the five levels used here are a design choice and are not equivalent to any of those scales. Empirical studies of the Manchester Triage System [7] and a systematic review of triage-system performance [8] show that validity depends on setting and outcome definition, which is why no clinical-agreement claim is made.

**Multilingual and code-mixed NLP.** XLM-R is a transformer pretrained with masked-language modelling on text in 100 languages [1]. GLUECoS provides English–Hindi and English–Spanish code-switching benchmarks [2], and CoSDA-ML shows that code-switching augmentation can help cross-lingual transfer [3]. These motivate the model choice and the use of synthetic variants but do not address triage.

**Gap.** In a limited search we did not find a triage-oriented resource with scenario-linked variants in these four forms. This is an observation, not a novelty claim; the search was not systematic. Candidate prior work on Hinglish health text was not verified and is not cited.

---

# PART 5: METHODOLOGY

## 5.1 Legacy dataset (lineage A), as audited
Source: 4,999 public, de-identified MTSamples transcriptions, expanded to 19,996 raw rows (one English and three synthetic Hinglish-perturbed variants each), cleaned to 16,030 rows in `data/processed/improved/`. Department labels derive from mapped specialty metadata. Severity labels come from a regex heuristic (`regex_heuristic_v0`, confidence "low" for all rows) and 15,411 of 16,030 rows (96.1%) are S4. No real patient messages are involved. Consequence: severity accuracy on this data is dominated by the majority class and cannot show triage skill.

## 5.2 MEDiTRIAGEAI-HX dataset (lineage C)
*Why synthetic.* Real complaints in these four forms were not available, and credentialed hospital data are English-only, restricted and must stay local. A synthetic resource lets each label be derived from a stated specification and each variant be traced to its scenario, which is what a shortcut audit needs. The price is that the text is not real speech.

*Construction.* Concept authoring (86 families) → seeded generation of scenario specifications (neutral duration, onset, associated symptoms, context) → label assignment from the specification before wording → rendering into four language forms → provenance and quality checks with hash-verified versions.

*Versions.* v1.0: 367 scenarios, 1,468 original texts. v1.1 adds an independent phrasing per family. v1.2 adds style counterfactuals and surface variants. Scenarios per class: U1 40, U2 76, U3 88, U4 71, U5 60, INSUFF 24, OOS 8.

*Taxonomy.* Urgency U1 (most urgent) to U5; flags for insufficient information (INSUFF), out-of-scope text (OOS) and uncertainty; 13 specialist groups. The most urgent *stated* feature fixes the level and unstated information is never inferred, so labels are a different construct from a clinician's triage decision.

*Quality limits.* Review was automated only (script consistency, anchor terms; 2 of 1,032 worksheet rows flagged; 50 rows with uncertain terms). No clinician reviewed labels and no native speaker reviewed Hindi, Romanized or Hinglish text. Labels are a function of the concept family (82 of 86 families have a single urgency).

*Shortcut audit.* In v1.0 observer wording ("my father…") marked U1 in 85% of texts; it fell to 43.6% in v1.2. The association between person style and urgency (Cramér's V) fell from 0.607 to 0.177 on pooled English texts. A structure-only classifier (length, punctuation, case, script share) scored macro-F1 0.404, 0.315 and 0.359 on v1.0, v1.1 and v1.2, so structural shortcuts remain.

*Split S2.* All variants of a family, and manually grouped related families, stay in one partition: 45 training, 16 development and 25 evaluation families (2,532, 956 and 1,404 documents). A TF-IDF near-duplicate check found no cross-partition pair above 0.5 cosine (maximum 0.271). Dev has no INSUFF/OOS family; CARDIO has no evaluation family. **All partitions were inspected during review and are exposed; there is no sealed test set.**

## 5.3 TF-IDF baseline
TF-IDF weights each word by how often it occurs in a document and how rare it is across the training documents. Word 1–2-grams (minimum document frequency 2, sublinear term frequency) feed a class-balanced logistic regression. Majority, structure-only and label-permuted controls and a character 2–5-gram variant were run with fixed configurations and no tuning. TF-IDF sets a floor and is transparent; a transformer that does not clearly exceed it has not shown it uses more than word overlap.

## 5.4 XLM-R-base fine-tuning
*Model.* Pretrained `xlm-roberta-base` (278,049,031 parameters) with a newly initialised sequence-classification head for seven classes: U1–U5, INSUFF, OOS (none merged). *Pretraining* means the encoder had already learned from large unlabelled multilingual text [1]; *fine-tuning* means its weights were then trained on our labelled families. It was not trained from scratch.

*Setup.* Train on S2 train only (2,532 documents); seed 20261214; three epochs; AdamW, learning rate 2×10⁻⁵, weight decay 0.01, warm-up 10%, batch 16, maximum 64 tokens (no train or development text truncated), weighted cross-entropy with balanced class weights; checkpoint chosen by development macro-F1; evaluation partition scored once, after selection. No hyper-parameter search.

*Why embeddings were frozen.* The word-embedding matrix holds about 192 million parameters. Full fine-tuning needs about 4.5 GB for weights, gradients and optimiser state; about 2.6 GB of RAM was free. Freezing the embeddings left **85,650,439 trainable parameters** (all encoder layers, layer norms and the head). This is a hardware compromise, not a scientific choice.

*Why CPU.* No GPU was available (PyTorch 2.4.1 CPU build). Training took about 36 minutes on 12 cores. One configuration and one seed were possible.

*Duplicate-process incident.* By mistake, two identical training processes (same seed and output folder) ran at the same time for part of the run. The later one was stopped and the earlier one finished. The log and checkpoint come from one process and look internally consistent, but a clean single-launch re-run was not done, and CPU training is not guaranteed to be bit-for-bit repeatable. Read the XLM-R result as a single, slightly irregular run.

Dataset, split and checkpoint hashes are in `results/xlmr_base_hx_urgency/manifest.json`.

---

# PART 6: ARCHITECTURE (as implemented)

Diagrams are in Mermaid; they render in most Markdown viewers, and the text boxes give the same information. A figure of the original proposed pipeline is `original_extract/page09_img0_Im7.png` (original Fig. 3.1); it differs from the implementation in the head design (MLP versus single linear), class count (10 versus 13) and token count (7 versus 39).

## Figure 6.1 Two application tracks and the research experiment
```mermaid
flowchart LR
  subgraph A[Track A: Streamlit research prototype, localhost:8791]
    U1[Browser input] --> S[prototype/safety.py: validation, script detection, RULE-BASED red-flag screen]
    S --> H[prototype/hx_demo.py: TF-IDF + logistic regression, abstain if p<0.35]
    S --> E[prototype/engine.py: XLM-R dual-head path, UNTRAINED step-0 checkpoint, mechanics only]
    S --> AI[prototype/ai_layer.py: optional external note, off by default]
  end
  subgraph B[Track B: FastAPI + React, localhost:8000]
    R[React SPA] --> API[POST /api/predict, pydantic validation]
    API --> M[MiniLM embeddings + TF-IDF + vitals -> LightGBM -> ESI probabilities, conformal threshold]
    API --> L[Hindi/Hinglish lexicon re-rendering of the English input]
  end
  subgraph X[Separate research experiment, not integrated into A or B]
    T[scripts/xlmr/train_xlmr.py] --> C[results/xlmr_base_hx_urgency/ checkpoint, metrics, predictions]
    V[scripts/xlmr/eval_xlmr.py] --> C
  end
```

## Figure 6.2 Dataset and evaluation pipeline
```mermaid
flowchart TD
  LX[Authored lexicon: 86 concept families] --> G[Seeded scenario generator]
  G --> LB[Label assigned from specification before wording]
  LB --> R4[Render: English, Hindi, Romanized, Hinglish]
  R4 --> V12[HX v1.0 -> v1.1 -> v1.2, hash-checked]
  V12 --> S2[Split S2 by family: 45 / 16 / 25]
  S2 --> TR[Train: 2,532 docs]
  S2 --> DV[Dev: 956 docs; model/checkpoint selection]
  S2 --> EV[Eval: 1,404 docs; scored once; EXPOSED, not sealed]
  TR --> TF[TF-IDF + LR baseline]
  TR --> XL[xlm-roberta-base fine-tuning, embeddings frozen]
  TF --> MET[Macro-F1, under-triage, per-class, per-language]
  XL --> MET
```

## Figure 6.3 XLM-R classification model used in the experiment
```mermaid
flowchart LR
  T[Text, max 64 tokens] --> TK[SentencePiece tokenizer, xlm-roberta-base]
  TK --> EM[Word embeddings: FROZEN, ~192 M parameters]
  EM --> ENC[12 transformer layers: trainable]
  ENC --> HD[Classification head: 7 outputs]
  HD --> O[U1 U2 U3 U4 U5 INSUFF OOS]
```
Trainable parameters 85,650,439 of 278,049,031.

## Table 6.1 What differs from the original Fig. 3.1
| Element | Original figure | Implementation |
|---|---|---|
| Custom tokens | +7 | 39 variant tokens (`src/vocab_injection.py`) |
| Heads | MLP 768→256→ReLU | single `nn.Linear` |
| Specialist classes | 10 | 13 |
| Batch size | 8 | 32 in `configs/production_xlm_roberta.yaml`; 8 not found |
| Data | dataset.csv 15,996 / 2,000 | not found; see Table 3.1 |

**Red-flag screen versus classifier.** The classifier is weak and can under-triage, so emergency messaging does not depend on it. The screen is a transparent keyword rule, unvalidated and with no measured sensitivity, whose only role is to show escalation text. When it fires and the classifier disagrees (for example a Devanagari chest-pain complaint flagged by the screen and rated U3), the interface tells the user to follow the emergency warning.

There is no database, authentication layer or cloud deployment in either track.

---

# PART 7: RESULTS

All results are exploratory, on synthetic data, with exposed partitions. TF-IDF and XLM-R were compared on the same records and labels (956 development and 1,404 evaluation documents, matched row by row). The TF-IDF figures were reproduced exactly when re-fitted for the comparison.

## 7.1 TF-IDF controls and variants (urgency macro-F1 over present classes)
| Model | Development | Evaluation |
|---|---|---|
| Majority class | 0.096 | 0.054 |
| Structure-only | 0.264 | 0.282 |
| TF-IDF word | 0.489 | 0.537 |
| TF-IDF character | 0.455 | 0.572 |
| Label-permuted control | 0.158 | 0.120 |

Specialist macro-F1 (word / character): 0.094 / 0.169 and 0.168 / 0.239 (development / evaluation). Cross-script transfer collapses (English to Hindi 0.080), and cross-language agreement of 0.25–0.27 compares with 1.0 for a constant predictor, so agreement alone is uninformative.

## 7.2 XLM-R-base versus TF-IDF word (95% family-level bootstrap intervals)
| Metric | Split | XLM-R-base | TF-IDF word |
|---|---|---|---|
| Macro-F1, present classes | dev (5 classes) | 0.525 [0.366, 0.647] | 0.489 [0.333, 0.599] |
| Macro-F1, present classes | eval (7 classes) | 0.625 [0.508, 0.706] | 0.537 [0.415, 0.609] |
| Macro-F1, U1–U5 rows only | eval | 0.572 | 0.521 |
| Balanced accuracy | dev / eval | 0.524 / 0.626 | 0.519 / 0.514 |
| Accuracy | dev / eval | 0.495 / 0.571 | 0.464 / 0.502 |

Selected epoch 3 (development macro-F1 0.426, 0.499, 0.525 for epochs 1–3; training loss fell much faster than development F1 rose, suggesting fitting of training families). Bootstrap intervals for TF-IDF differ by up to about 0.02 from the first TF-IDF run because the resampling used a different random state; point estimates are identical.

**Why no superiority claim.** Intervals resample whole families (documents inside a family are near-paraphrases). With 16 to 25 families they are wide (about ±0.1) and the two models' intervals overlap on both splits. The development difference (0.036) is well inside that noise; the evaluation difference (0.088) comes from one seed, without a paired test. Part of it comes from INSUFF and OOS classes absent from development (OOS recall 0.981 versus 0.519).

## 7.3 Under-triage (project definition, not clinician-validated)
*Urgent* = true U1 or U2. *Under-triage (any)* = urgent predicted U3–U5; *severe* = predicted U4 or U5. Document-level; 2–7 families behind each urgent class.

| Split | Model | Urgent docs | Any | Severe | Predicted INSUFF/OOS |
|---|---|---|---|---|---|
| dev | XLM-R | 344 | 0.215 | 0.023 | 0.017 |
| dev | TF-IDF | 344 | 0.279 | 0.151 | 0.006 |
| eval | XLM-R | 440 | 0.300 | 0.098 | 0.000 |
| eval | TF-IDF | 440 | 0.357 | 0.155 | 0.030 |

The main confusion is between U2 and U3 (XLM-R: 83 of 284 U2 predicted U3; 101 of 324 U3 predicted U2).

## 7.4 Insufficient-information (INSUFF) behaviour
Of 160 INSUFF evaluation documents, XLM-R predicted INSUFF for 80, U1 for **66**, U2 for 8 and other classes for 6; TF-IDF predicted INSUFF for 84 and U1 for 15. All 66 come from the three INSUFF evaluation families, and 40 are third-person style-counterfactual texts such as "He says something is wrong with him but cannot explain what". This matches the observer-wording shortcut found in the dataset audit; that explanation is a hypothesis supported by the error pattern and was not tested by an ablation.

*Why it matters.* A complaint with no usable information should prompt a request for more detail. Labelling it most urgent over-triages (safer for one patient than under-triage) but defeats the purpose of the INSUFF class and, at scale, would flood real emergencies with false alarms. Only three families sit behind this count.

## 7.5 By language (eval macro-F1, XLM-R / TF-IDF)
English 0.614 / 0.504; Hindi 0.660 / 0.477; Romanized 0.549 / 0.537; Hinglish 0.666 / 0.603. The ordering differs between development and evaluation and all four forms were in training; this is not a transfer test.

## 7.6 Prototype demonstration cases (Track A)
Mild Hinglish ("Mera bhut dard ho raha hai aur bukhar bhi hai") → no red flag, urgency U2 (over-triage), specialist abstains. Emergency-style English text → red-flag banner (rule-based) and U1. Devanagari chest pain → red-flag banner and baseline U3 with a disagreement warning. "dard" → insufficient-information message (fewer than three words). Empty, digits-only and over-500-character inputs → validation message, no inference.

---

# PART 8: DISCUSSION
The TF-IDF baseline is well above the majority, structure-only and permuted controls, and fine-tuned XLM-R is comparable to or somewhat above it. Because labels follow the same lexicon that generated the text, much of the signal is recovery of authored cues, and the structure-only score (0.26–0.28) shows that stylistic shortcuts remain. The INSUFF-to-U1 errors show that a pretrained model can pick up such a shortcut quickly.

The most consequential result is under-triage: 22% to 36% of urgent documents, depending on model and split, were rated less urgent. Neither model is a safe triage component. The rule-based red-flag screen exists for that reason, but it is also unvalidated.

Cross-language generalisation is not established: TF-IDF transfer across scripts collapses, and the XLM-R run was trained on all four forms together. A fair test would train on some language forms and evaluate on others, on families not seen in training.

The consistency-learning hypothesis (H1: encourage equal predictions across language variants of a scenario) was **not implemented or tested**; it needs a matched multitask baseline, several seeds and a sealed set.

In hindsight, the original report's headline accuracies are the main lesson of the project: on data where one class makes up 96% of the labels, high accuracy says almost nothing, so every later result here is reported with controls, class-level metrics and intervals.

---

# PART 9: LIMITATIONS
1. Synthetic, AI-authored data; labels derive from the generating lexicon. Scores measure agreement with those rules.
2. No clinician review of labels; no native-speaker review of language.
3. All partitions exposed; there is no sealed test set. XLM-R's evaluation partition was scored once but had already been inspected.
4. Few families (45/16/25) and 2–7 behind each urgent class; wide intervals.
5. XLM-R: one seed, one configuration, no variance estimate, a duplicate-process launch incident, frozen embeddings, maximum length 64, CPU only.
6. Development has no INSUFF/OOS family; CARDIO has no evaluation family.
7. The under-triage definition is the project's own.
8. The red-flag screen is a keyword list with unmeasured sensitivity and specificity.
9. The fine-tuned checkpoint is not integrated into any app; the Streamlit XLM-R tabs use the untrained step-0 checkpoint.
10. No cross-language transfer test, no H1 experiment, no specialist-task transformer.
11. Two unharmonised taxonomies (HX urgency versus ESI in Track B).
12. Legacy results (89.9% / 88.0%) are not reproducible and are not used.
13. Literature coverage is incomplete; three reference details are unverified (below).

# PART 10: ETHICS AND SAFETY
The system is a research demonstration, not a medical device; it must not inform care decisions or replace a clinician or emergency assessment. The prototype always shows emergency guidance (in India, 112), states that the absence of a red flag does not imply safety, warns when the screen and the model disagree, and abstains at low confidence (untuned threshold). Under-triage is the principal hazard. Credentialed patient data (MIMIC-IV-ED, MC-MED) stayed local and no patient-level data were sent to external services; the optional external language-model note is off by default. Synthetic data must never be presented as real patient data. Any real use would require clinician-labelled data, native-speaker review, a prospective sealed test, fairness assessment across language groups, calibration and regulatory review.

# PART 11: FUTURE WORK
Author new concept families and build a sealed evaluation set; obtain native-speaker and clinician review; repeat the XLM-R run cleanly with several seeds, with unfrozen embeddings if hardware allows; add INSUFF families and balance observer wording across classes, then test whether the INSUFF-to-U1 errors disappear; run a cross-language transfer experiment; only then compare a consistency-learning method with a matched baseline; measure the red-flag screen's sensitivity and specificity; integrate a validated model into the prototype only after these steps.

---

# PART 12: SKILLS LEARNED (original Chapter 4, with the current evidence)
The original lists PyTorch multi-task network construction, vocabulary expansion and embedding warm-starting, CPU-conscious deployment profiles, exposure to research-paper workflows and communication of architectural decisions. The repository supports the first two. Additional competences evidenced by the work reported here: auditing a dataset for shortcuts and label leakage, designing family-level splits, reporting family-level bootstrap intervals, running a CPU-constrained fine-tuning experiment with a one-shot evaluation protocol, and correcting earlier claims against evidence. (Statements about personal experience beyond these were not added.)

# PART 13: CONCLUSION
The original MediTriageAI report described a trained Hinglish dual-head model with high accuracy. An audit showed that the code is real but the trained result is not reproducible, and that the data it used could not support such a claim. The project was rebuilt as a documented research test-bed: a synthetic four-form dataset with a shortcut audit, a family-level split, a TF-IDF baseline (macro-F1 0.489 / 0.537) and an exploratory fine-tuned XLM-R-base (0.525 / 0.625; overlapping intervals; one seed; frozen embeddings; CPU; duplicate-process incident). Both models under-triage urgent cases and XLM-R mishandles insufficient-information text. The work contributes a methodology and negative results, not a deployable or clinically validated system.

---

# REFERENCES
1. Conneau A, et al. Unsupervised Cross-lingual Representation Learning at Scale. Proc. ACL 2020, pp. 8440–8451. DOI 10.18653/v1/2020.acl-main.747.
2. Khanuja S, Dandapat S, Srinivasan A, Sitaram S, Choudhury M. GLUECoS: An Evaluation Benchmark for Code-Switched NLP. Proc. ACL 2020, pp. 3575–3585. DOI 10.18653/v1/2020.acl-main.329.
3. Qin L, Ni M, Zhang Y, Che W. CoSDA-ML: Multi-Lingual Code-Switching Data Augmentation for Zero-Shot Cross-Lingual NLP. Proc. IJCAI 2020, pp. 3853–3860. DOI 10.24963/ijcai.2020/533.
4. Australasian College for Emergency Medicine. Policy on the Australasian Triage Scale (P06), version 5, November 2023. https://policy.acem.org.au/index.php/policies-menu/p06-policy-on-the-australasian-triage-scale . (Companion guideline G24: current version unverified; not cited for any claim.)
5. Gilboy N, et al. Emergency Severity Index: Implementation Handbook, Version 4. AHRQ Publication No. 12-0014, 2012 ed. Agency for Healthcare Research and Quality. https://www.govinfo.gov/app/details/GOVPUB-HE20_6500-PURL-gpo23161 . (GovInfo record verified; further authors unverified.)
6. World Health Organization. Paediatric emergency triage, assessment and treatment: care of critically-ill children (updated guideline), 2016, ISBN 9789241510219; and Emergency Triage Assessment and Treatment (ETAT) course: manual for participants, 2005.
7. Zachariasse JM, Seiger N, Rood PPM, Alves CF, Freitas P, Smit FJ, Roukema GR, Moll HA. Validity of the Manchester Triage System in emergency care: A prospective observational study. PLoS ONE 2017;12(2):e0170811. DOI 10.1371/journal.pone.0170811.
8. Zachariasse JM, van der Hagen V, Seiger N, Mackway-Jones K, van Veen M, Moll HA. Performance of triage systems in emergency care: a systematic review and meta-analysis. BMJ Open 2019;9(5):e026471. DOI 10.1136/bmjopen-2018-026471.
9. Bullard MJ, Musgrave E, Warren D, Unger B, Skeldon T, Grierson R, van der Linde E, Swain J. Revisions to the Canadian Emergency Department Triage and Acuity Scale (CTAS) Guidelines 2016 [CAEP Position Statement]. CJEM 2017;19(Suppl 2):S18–S27. DOI 10.1017/cem.2017.365.
10. National Health Systems Resource Centre / Ministry of Health and Family Welfare, Government of India. Operational Guidelines for Management of Common Emergencies, Burns and Trauma at Primary Care Level. **Unverified:** the PDF could not be read; year and edition unconfirmed.

Verification status of each reference: `FINAL_LITERATURE_REVIEW_AUDIT.md`.

---

# APPENDIX A: Evidence index
| Claim area | Where to check |
|---|---|
| Historical claims | `HISTORICAL_CLAIMS_AUDIT.md`, `reports/final_delivery/DATA_AND_METRICS_AUDIT.md`, `src/vocab_injection.py`, `src/model.py` |
| HX dataset and split | `data/meditriageai_hx/`, `DATA_CARD.md`, `scripts/hx/` |
| TF-IDF results | `reports/final_submission/experiments/results.json` |
| XLM-R experiment | `results/xlmr_base_hx_urgency/` (config, manifest, metrics, predictions), `scripts/xlmr/`, `XLMR_*.md` |
| Claim-by-claim evidence | `CLAIMS_AND_EVIDENCE_MATRIX.md` |
| Viva preparation | `reports/final_submission/STRICT_EVALUATOR_QA.md` |

# APPENDIX B: Items for the student to complete personally
1. Resolve the internship-date inconsistency and the declaration wording with your department.
2. Add any institutional AI-assistance declaration, in your words.
3. Resolve or flag reference 10, the G24 version and the ESI authors.
4. State in your own words what you personally implemented, observed and decided; this report does not and cannot supply personal experiences.
5. If you have training logs for the original 89.9% / 88.0% claim, add them; otherwise do not state those figures.
