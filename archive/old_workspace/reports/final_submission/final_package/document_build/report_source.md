# 1. Abstract and reader's guide

## Abstract
MediTriageAI began as an attempt to classify short Hinglish health complaints into a medical department and an urgency level using a multilingual transformer with an extended vocabulary. The original report described this design and quoted validation accuracies of about 89.9% (department) and 88.0% (severity). A later audit of the repository could not reproduce those figures: the only transformer checkpoint is an untrained step-0 export, the training data were synthetic perturbations of public transcriptions with severity labels from a regex heuristic that are about 96% one class, and several architectural details in the original report differ from the code.

The work was therefore redirected towards a transparent research test-bed. It built MEDiTRIAGEAI-HX, a synthetic dataset of 367 scenarios from 86 hand-authored concept families in four language forms (English, Devanagari Hindi, Romanized Hindi, Hinglish), audited it for authoring shortcuts, and evaluated two baselines on a family-level split (45 training, 16 development, 25 evaluation families): a fixed TF-IDF logistic-regression model (urgency macro-F1 0.489 development, 0.537 evaluation) and one run of `xlm-roberta-base` fine-tuned on CPU with frozen word embeddings (85.65 million of 278.05 million parameters trained; epoch 3 selected; macro-F1 0.525 and 0.625). Intervals overlap, the XLM-R result comes from one seed, a duplicate training process was started by mistake during the run, 22–36% of urgent documents are under-triaged by either model, and XLM-R labelled 66 of 160 insufficient-information evaluation documents as the most urgent class (three families, mostly third-person wording).

Two application tracks exist: a Streamlit research prototype (synthetic multilingual data, TF-IDF model, rule-based red-flag screen, an untrained XLM-R inference path) and a separate English FastAPI + React emergency-department application. The fine-tuned XLM-R checkpoint is not part of either. The work demonstrates a documented methodology with negative results. It does not demonstrate clinical validity, cross-language generalisation or deployment readiness.

## How this report relates to the original
| Original report | This report |
|---|---|
| 12 pages; claims of a trained dual-head model with ~89.9% / ~88.0% accuracy | Same project, re-audited. Each historical claim carries a status (Table 3.3) |
| Single architecture | Proposed, implemented, experimental and current components are separated (Chapter 3) |
| No evaluation detail | Methodology, baselines, error analysis, limitations (Chapters 5–10) |

# 2. Organisation and role (original content, qualified)

## 2.1 About the organisation (original Chapter 1)
The original report describes the Machine Learning Research Group (MLRG) as a research group within Graphic Era (Deemed to be University), Dehradun, working on machine learning, deep learning and natural language processing for healthcare and societal problems, with a focus on transformer architectures, multilingual representations, low-overhead inference, multi-task learning and CPU-safe optimisation. (Organisational statements are the original author's and were not audited here.)

## 2.2 Work responsibilities (original Chapter 2) with verification status
The original lists five responsibilities. They are kept, with what the repository now supports.

| Original responsibility | Status today |
|---|---|
| Data pipeline engineering: ingesting and formatting "17,996 medical case logs (15,996 train / 2,000 validation)" | The pipeline exists, but no 17,996-row file exists. The legacy data were synthetic perturbations of public MTSamples transcriptions. See Table 3.3 |
| Tokenizer lookup-table modification for Hinglish slang | Implemented in `src/vocab_injection.py`: 39 variant tokens initialised (not 7), as spelling variants of the same word |
| Semantic weight anchoring with PyTorch warm-start copying | Mechanism implemented; anchors are canonical Hinglish spellings, not English words such as "pain" |
| Dual-head multi-task architecture (department + severity) | Implemented with 13 departments and 5 severity levels; heads are single linear layers |
| Live dashboard using the Python `rich` library | Component exists (`src/dashboard.py`); not exercised in a completed training run |

# 3. Project history, evolution and status of each component

## 3.1 Three lineages and the status of each component
The project had three lineages. They are described separately because the original report merged them.

CAPTION: Table 3.1 Lineages of the project and the status of each

| Lineage | Description | Status |
|---|---|---|
| **A. Legacy MediTriageAI (original report)** | XLM-R-base with vocabulary extension and two linear heads (13 departments, S1–S5) on synthetic Hinglish perturbations of MTSamples | **Implemented as code; never trained to a reportable result.** The checkpoint is an untrained step-0 export (epoch 0, global step 0). The directory name `xlm_roberta_large` is misleading; the backbone is `xlm-roberta-base` |
| **B. TriageSafe** | English emergency-department urgency model (ESI) with LightGBM, retrieval features and conformal risk control; FastAPI + React app | **Implemented; separate system.** Local artefacts from credentialed MIMIC-IV-ED |
| **C. MEDiTRIAGEAI-HX** | Synthetic multilingual complaint dataset, shortcut audits, family-level split, TF-IDF and XLM-R baselines, Streamlit research prototype | **Current implementation** |

## 3.2 Project evolution: from the initial architecture to the final prototype
The work went through six stages. They are listed in logical order; calendar dates are deliberately not given, because they were not independently verified and the original report's own dates are inconsistent (see the document-status page).

IMG: assets/fig_3_2_evolution.png | Figure 3.2 Project evolution in six stages (logical order, no calendar dates)

CAPTION: Table 3.2 Project evolution, evidence and outcome of each stage
| Stage | What was done | Where the evidence is | Outcome and status |
|---|---|---|---|
| 1. Initial architecture | Dual-head XLM-R-base design with extended Hinglish vocabulary and warm-start embedding initialisation, as described in the original report | `src/model.py`, `src/vocab_injection.py`, original Fig. 3.1 | Implemented as code; proposed details partly differ (Section 6.2). Never trained to a reportable result |
| 2. Historical audit | Each technical claim of the original report was checked against code, data files, checkpoints and earlier audit reports | Appendix C; `HISTORICAL_CLAIMS_AUDIT.md` | Record count, token list, head design and class count not confirmed; 89.9% / 88.0% not reproducible and not used |
| 3. Dataset reconstruction | MEDiTRIAGEAI-HX: 86 hand-authored concept families rendered in four language forms; label rules fixed before wording; shortcut audit; family-level split S2 | `data/meditriageai_hx/`, `scripts/hx/`, `DATA_CARD.md` | Synthetic, AI-authored, automated review only; all partitions exposed, no sealed test set |
| 4. TF-IDF baseline | Word and character TF-IDF with logistic regression, plus majority, structure-only and label-permuted controls, on split S2 | `reports/final_submission/experiments/results.json` | Urgency macro-F1 0.489 (development) and 0.537 (evaluation); transparent floor for any later model |
| 5. XLM-R experiment | One CPU fine-tuning run of `xlm-roberta-base` (word embeddings frozen, 85,650,439 trainable parameters), selection on development, evaluation scored once | `results/xlmr_base_hx_urgency/`, `scripts/xlmr/` | Macro-F1 0.525 / 0.625 with overlapping intervals; one seed; duplicate-process incident; under-triage and INSUFF errors remain |
| 6. Final prototype | Streamlit research prototype (Track A) with input validation, rule-based red-flag screen, TF-IDF model and abstention; separate English ED application (Track B) | `prototype/`, `dashboard/`, `frontend/` | Demonstrator only. The fine-tuned XLM-R checkpoint is not integrated into either track |

## 3.3 Historical claims audit (summary; the full audit is Appendix C)
CAPTION: Table 3.3 Historical claims audit (summary)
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

The numbers 89.9% and 88.0% are **not** used anywhere else in this report as results. They appear only where the original claim is quoted, and are marked there as unverified.

# 4. Problem, motivation and literature review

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

# 5. Methodology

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

## 5.5 Metric definitions
Five formulas are used repeatedly (Equations 5.1 to 5.5). The TF-IDF weight of term t in document d, with N training documents and document frequency df(t), is the sublinear term frequency times a smoothed inverse document frequency, and each document vector is then scaled to unit length:

EQ: tfidf(t, d) = (1 + ln tf(t, d)) · [ ln((1 + N) / (1 + df(t))) + 1 ] @@ (5.1)

Macro-F1 averages the per-class F1 score over the set C of classes present in the true labels of the split being scored, so a class with no true documents does not enter the average:

EQ: F1_c = 2 · P_c · R_c / (P_c + R_c) @@ (5.2)

where P and R with subscript c are the precision and recall of class c, and

EQ: macro-F1 = (1 / |C|) · Σ_(c∈C) F1_c @@ (5.3)

The XLM-R model was trained with cross-entropy in which each training document is weighted by the weight of its true class, set inversely proportional to the class frequency n(c) in the training partition (in the formula, y with subscript i is the true class of document i, and p with subscript i of c is the predicted probability of class c):

EQ: L = −(1 / N) · Σ_i w(y_i) · ln p_i(y_i),   w(c) ∝ 1 / n(c) @@ (5.4)

Under-triage is the project's own safety-oriented definition. A document is urgent when its true level is U1 or U2; it is under-triaged when it is predicted U3, U4 or U5 (severe under-triage: U4 or U5):

EQ: under-triage = #{ i : y_i ∈ {U1, U2} and ŷ_i ∈ {U3, U4, U5} } / #{ i : y_i ∈ {U1, U2} } @@ (5.5)

# 6. Architecture: proposed versus implemented
The architectures are described as drawn from the code and artifacts, not as originally proposed. The proposed design of the original report is reproduced in Section 6.2 and compared with the implementation component by component. The diagrams were redrawn for this report; their text is the same as the Mermaid sources kept with the build files.

## 6.1 Implemented architecture
Figure 6.1 shows the two application tracks and the separate research experiment. Figure 6.2 shows how the dataset and the evaluation were produced. Figure 6.3 shows the XLM-R classification model as trained in the experiment.

IMG: assets/fig_6_1_tracks.png | Figure 6.1 Two application tracks and the research experiment (as implemented)

IMG: assets/fig_6_2_dataset_pipeline.png | Figure 6.2 Dataset and evaluation pipeline (MEDiTRIAGEAI-HX, split S2)

IMG: assets/fig_6_3_xlmr_model.png | Figure 6.3 XLM-R classification model used in the experiment

## 6.2 Proposed versus implemented architecture: technical comparison
Figure 6.4 reproduces, unmodified, the architecture figure of the original report (its Fig. 3.1). It shows the **proposed** design. Table 6.1 compares it with what the code implements (lineage A) and with the model used in the current experiment (lineage C).

IMG: ../original_extract/page09_img0_Im7.png | Figure 6.4 Original Fig. 3.1 of the report, reproduced unmodified. It shows the proposed design, not the implementation

CAPTION: Table 6.1 Proposed (original report), implemented (legacy code) and experimental (current) architecture
| Component | Proposed in the original report | Implemented in the code (lineage A) | Current experiment (lineage C) |
|---|---|---|---|
| Backbone | XLM-RoBERTa-base, d_model 768 | `xlm-roberta-base` (checkpoint metadata); verified | Pretrained `xlm-roberta-base`, 278,049,031 parameters |
| Vocabulary extension | 7 custom tokens | 39 variant tokens initialised (42 chunks planned) | None; tokenizer and vocabulary unchanged |
| Embedding initialisation | drd←pain, bkar←fever, shans←breath | Clone of the embedding of a canonical Hinglish spelling (for example nahin→nahi); mechanism verified, mappings differ | Not used; the word-embedding matrix is frozen |
| Pooling | [CLS] token | [CLS] token | Standard sequence-classification head on the first-token representation |
| Output heads | Two MLPs, Linear 768→256, ReLU | Two single `nn.Linear` layers | One 7-way classification head |
| Tasks and classes | 10 departments and 5 severity levels | 13 departments and S1–S5 | Urgency only: U1–U5, INSUFF, OOS (7 classes); no transformer specialist task |
| Loss | 1.0·L_spec + 1.2·L_sev | Defaults α = 1.0, β = 1.2 in `src/model.py`; no completed run | Class-weighted cross-entropy, Eq. (5.4) |
| Data | dataset.csv, 15,996 train / 2,000 validation | 16,030-row processed file (12,853 / 1,587 / 1,590); synthetic perturbation of public transcriptions | MEDiTRIAGEAI-HX split S2: 2,532 / 956 / 1,404 documents |
| Labels | Not described | Department from mapped specialty; severity from a regex heuristic, 96.1% S4 | Urgency fixed by the concept-family specification; not clinician-reviewed |
| Batch size and length | 8 and 64 | 32 in `configs/production_xlm_roberta.yaml` (8 not found); length 64 | 16 and 64 |
| Evidence of training | About 89.9% and 88.0% accuracy | None reproducible: only an untrained step-0 checkpoint and a 25-step checkpoint | One CPU run, epoch 3 selected; macro-F1 0.525 (development), 0.625 (evaluation) |
| Monitoring | Live `rich` dashboard | `src/dashboard.py` exists; not exercised in a completed run | Training log (JSON and text); no live dashboard |
| Integration | Not described | `prototype/engine.py` loads the untrained step-0 checkpoint | Checkpoint not loaded by any application |

Three points matter most. First, the proposed model and the implemented model agree on the backbone, the pooling and the idea of two heads, so the original design was real but was not trained. Second, the numeric details (7 tokens, 10 classes, 256-unit heads) differ from the code and should not be quoted. Third, the experiment of Chapter 7 is a different, simpler model that does not use the vocabulary extension at all; it does not test the original proposal.

## 6.3 Red-flag screen versus classifier
The classifier is weak and can under-triage, so emergency messaging does not depend on it. The screen is a transparent keyword rule, unvalidated and with no measured sensitivity, whose only role is to show escalation text. When it fires and the classifier disagrees (for example a Devanagari chest-pain complaint flagged by the screen and rated U3), the interface tells the user to follow the emergency warning.

There is no database, authentication layer or cloud deployment in either track.

# 7. Results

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

# 8. Discussion
The TF-IDF baseline is well above the majority, structure-only and permuted controls, and fine-tuned XLM-R is comparable to or somewhat above it. Because labels follow the same lexicon that generated the text, much of the signal is recovery of authored cues, and the structure-only score (0.26–0.28) shows that stylistic shortcuts remain. The INSUFF-to-U1 errors show that a pretrained model can pick up such a shortcut quickly.

The most consequential result is under-triage: 22% to 36% of urgent documents, depending on model and split, were rated less urgent. Neither model is a safe triage component. The rule-based red-flag screen exists for that reason, but it is also unvalidated.

Cross-language generalisation is not established: TF-IDF transfer across scripts collapses, and the XLM-R run was trained on all four forms together. A fair test would train on some language forms and evaluate on others, on families not seen in training.

The consistency-learning hypothesis (H1: encourage equal predictions across language variants of a scenario) was **not implemented or tested**; it needs a matched multitask baseline, several seeds and a sealed set.

In hindsight, the original report's headline accuracies are the main lesson of the project: on data where one class makes up 96% of the labels, high accuracy says almost nothing, so every later result here is reported with controls, class-level metrics and intervals.

# 9. Limitations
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

# 10. Ethics and safety
The system is a research demonstration, not a medical device; it must not inform care decisions or replace a clinician or emergency assessment. The prototype always shows emergency guidance (in India, 112), states that the absence of a red flag does not imply safety, warns when the screen and the model disagree, and abstains at low confidence (untuned threshold). Under-triage is the principal hazard. Credentialed patient data (MIMIC-IV-ED, MC-MED) stayed local and no patient-level data were sent to external services; the optional external language-model note is off by default. Synthetic data must never be presented as real patient data. Any real use would require clinician-labelled data, native-speaker review, a prospective sealed test, fairness assessment across language groups, calibration and regulatory review.

# 11. Future work
Author new concept families and build a sealed evaluation set; obtain native-speaker and clinician review; repeat the XLM-R run cleanly with several seeds, with unfrozen embeddings if hardware allows; add INSUFF families and balance observer wording across classes, then test whether the INSUFF-to-U1 errors disappear; run a cross-language transfer experiment; only then compare a consistency-learning method with a matched baseline; measure the red-flag screen's sensitivity and specificity; integrate a validated model into the prototype only after these steps.

# 12. Skills learned (original Chapter 4, with the current evidence)
The original lists PyTorch multi-task network construction, vocabulary expansion and embedding warm-starting, CPU-conscious deployment profiles, exposure to research-paper workflows and communication of architectural decisions. The repository supports the first two. Additional competences evidenced by the work reported here: auditing a dataset for shortcuts and label leakage, designing family-level splits, reporting family-level bootstrap intervals, running a CPU-constrained fine-tuning experiment with a one-shot evaluation protocol, and correcting earlier claims against evidence. (Statements about personal experience beyond these were not added.)

# 13. Conclusion
The original MediTriageAI report described a trained Hinglish dual-head model with high accuracy. An audit showed that the code is real but the trained result is not reproducible, and that the data it used could not support such a claim. The project was rebuilt as a documented research test-bed: a synthetic four-form dataset with a shortcut audit, a family-level split, a TF-IDF baseline (macro-F1 0.489 / 0.537) and an exploratory fine-tuned XLM-R-base (0.525 / 0.625; overlapping intervals; one seed; frozen embeddings; CPU; duplicate-process incident). Both models under-triage urgent cases and XLM-R mishandles insufficient-information text. The work contributes a methodology and negative results, not a deployable or clinically validated system.

# References
[1] Conneau A, et al. Unsupervised Cross-lingual Representation Learning at Scale. Proc. ACL 2020, pp. 8440–8451. DOI 10.18653/v1/2020.acl-main.747. **[Verified at the primary record.]**
[2] Khanuja S, Dandapat S, Srinivasan A, Sitaram S, Choudhury M. GLUECoS: An Evaluation Benchmark for Code-Switched NLP. Proc. ACL 2020, pp. 3575–3585. DOI 10.18653/v1/2020.acl-main.329. **[Verified at the primary record.]**
[3] Qin L, Ni M, Zhang Y, Che W. CoSDA-ML: Multi-Lingual Code-Switching Data Augmentation for Zero-Shot Cross-Lingual NLP. Proc. IJCAI 2020, pp. 3853–3860. DOI 10.24963/ijcai.2020/533. **[Verified at the primary record.]**
[4] Australasian College for Emergency Medicine. Policy on the Australasian Triage Scale (P06), version 5, November 2023. https://policy.acem.org.au/index.php/policies-menu/p06-policy-on-the-australasian-triage-scale . (Companion guideline G24: current version unverified; not cited for any claim.) **[Policy P06 verified at the primary record. Companion guideline G24: current version UNVERIFIED.]**
[5] Gilboy N, et al. Emergency Severity Index: Implementation Handbook, Version 4. AHRQ Publication No. 12-0014, 2012 ed. Agency for Healthcare Research and Quality. https://www.govinfo.gov/app/details/GOVPUB-HE20_6500-PURL-gpo23161 . (GovInfo record verified; further authors unverified.) **[Record page verified; additional authors UNVERIFIED.]**
[6] World Health Organization. Paediatric emergency triage, assessment and treatment: care of critically-ill children (updated guideline), 2016, ISBN 9789241510219; and Emergency Triage Assessment and Treatment (ETAT) course: manual for participants, 2005. **[Record pages verified only; contents not re-read.]**
[7] Zachariasse JM, Seiger N, Rood PPM, Alves CF, Freitas P, Smit FJ, Roukema GR, Moll HA. Validity of the Manchester Triage System in emergency care: A prospective observational study. PLoS ONE 2017;12(2):e0170811. DOI 10.1371/journal.pone.0170811. **[Verified at the primary record.]**
[8] Zachariasse JM, van der Hagen V, Seiger N, Mackway-Jones K, van Veen M, Moll HA. Performance of triage systems in emergency care: a systematic review and meta-analysis. BMJ Open 2019;9(5):e026471. DOI 10.1136/bmjopen-2018-026471. **[Verified at the primary record.]**
[9] Bullard MJ, Musgrave E, Warren D, Unger B, Skeldon T, Grierson R, van der Linde E, Swain J. Revisions to the Canadian Emergency Department Triage and Acuity Scale (CTAS) Guidelines 2016 [CAEP Position Statement]. CJEM 2017;19(Suppl 2):S18–S27. DOI 10.1017/cem.2017.365. **[Verified at the primary record.]**
[10] National Health Systems Resource Centre / Ministry of Health and Family Welfare, Government of India. Operational Guidelines for Management of Common Emergencies, Burns and Trauma at Primary Care Level. **[UNVERIFIED: document could not be read; year and edition unconfirmed.]**

The bold tag after each entry states how far the bibliographic details were verified. "Verified at the primary record" means the publisher, DOI or issuing-body page was opened and the title, authors, venue and year were compared; it does not mean that every claim in the source was re-checked. Entries tagged UNVERIFIED must be confirmed by the student before submission. Full status: `FINAL_LITERATURE_REVIEW_AUDIT.md`.

# Appendix A. Evidence index
| Claim area | Where to check |
|---|---|
| Historical claims | `HISTORICAL_CLAIMS_AUDIT.md`, `reports/final_delivery/DATA_AND_METRICS_AUDIT.md`, `src/vocab_injection.py`, `src/model.py` |
| HX dataset and split | `data/meditriageai_hx/`, `DATA_CARD.md`, `scripts/hx/` |
| TF-IDF results | `reports/final_submission/experiments/results.json` |
| XLM-R experiment | `results/xlmr_base_hx_urgency/` (config, manifest, metrics, predictions), `scripts/xlmr/`, `XLMR_*.md` |
| Claim-by-claim evidence | `CLAIMS_AND_EVIDENCE_MATRIX.md` |
| Viva preparation | `reports/final_submission/STRICT_EVALUATOR_QA.md` |

# Appendix B. Items for the student to complete personally
1. Resolve the internship-date inconsistency and the declaration wording with your department.
2. Add any institutional AI-assistance declaration, in your words.
3. Resolve or flag reference 10, the G24 version and the ESI authors.
4. State in your own words what you personally implemented, observed and decided; this report does not and cannot supply personal experiences.
5. If you have training logs for the original 89.9% / 88.0% claim, add them; otherwise do not state those figures.

# Appendix C. Historical claims audit (supporting document)
This appendix reproduces `HISTORICAL_CLAIMS_AUDIT.md`, the claim-by-claim audit of the original 12-page report. Source: the original PDF (SHA-256 prefix `6f4a2654871f6841`), which was not modified, moved or deleted. References to sections A to E of the audit file appear here as C.1 to C.5.

Source: `C:\Users\bhuta\Downloads\internship_report (3).pdf` (12 pages, SHA-256 prefix `6f4a2654871f6841`). Not modified, moved or deleted. A text extract and copies of its embedded images (certificate, signature, Fig. 3.1) are in `original_extract/` for reference only.

Verdict key: **VERIFIED** (code/artifact confirms) · **PARTLY** (exists but differs) · **UNVERIFIED** (no artifact found; not reproducible) · **CONTRADICTED** (current evidence says otherwise) · **OFFICIAL** (institutional content; not audited, preserved).

## C.1 Official / institutional content (preserved exactly, not audited)
| Item (page) | Original content | Status |
|---|---|---|
| Title page (1) | "Industrial Interaction Report on MediTriageAI: Multilingual Emergency Triage Framework"; B.Tech CSE; Rohan Bhutani, Roll No. 2023571; Graphic Era (Deemed to be University), Dehradun; 2026-27 | OFFICIAL |
| Candidate's declaration and signature (2) | Text as printed, signature image | OFFICIAL |
| Certificate (4) | Internship Completion Certificate, No. MLRG/2026/CB/09, dated July 30, 2026, signed by Mr. Chitransh Bose, project mentor, MLRG | OFFICIAL |
| Organizational personnel details (5), Acknowledgment (6) | As printed | OFFICIAL |

**Inconsistencies inside the official content. They were not changed and need confirmation from the student, the mentor or the department:**
1. Internship dates: the Acknowledgment (p. 6) says **1 June 2026 to 15 July 2026**; Chapter 2 (p. 8) says **15 June 2026 to 30 July 2026**; the certificate is dated **30 July 2026**. Only one can be right.
2. The Declaration (p. 2) contains the placeholder wording "Company Name Machine Learning Research Group (MLRG)" and the tense "shall be carried out".
3. The report is titled an "Industrial Interaction Report" while the certificate is an internship completion certificate.
4. The Contents page lists section numbers for subsections without page numbers (cosmetic).
5. Chapter 1 describes MLRG as "an advanced research hub"; organisational claims were not verified.

## C.2 Technical claims
| # | Original claim (page) | What the code/artifacts show | Status |
|---|---|---|---|
| 1 | 17,996 medical case logs (15,996 train / 2,000 validation), colloquial Hinglish and English (pp. 8, Fig. 3.1) | No file with 17,996 rows exists (final delivery audit: "17,996-row file not on disk"). Legacy files: `data/clinical_triage_clean.csv` 4,593 rows, `data/clinical_triage_hinglish.csv` 13,779 rows (union 18,372; 15,141 unique texts); closest processed file `data/processed/improved/dataset_improved.csv` 16,030 rows (audit split 12,853 train / 1,587 validation / 1,590 test; 13,684 Hinglish and 2,346 English rows; severity source `regex_heuristic_v0`, confidence "low" for every row), derived from 19,996 raw rows built from 4,999 public, de-identified MTSamples transcriptions (1 English + 3 synthetic Hinglish-perturbed variants each). The Hinglish text is **synthetic**; department labels come from mapped MTSamples specialty metadata; **severity labels come from a regex heuristic** and are about 96% one class. They are not "medical case logs" from patients | **UNVERIFIED (count), CONTRADICTED (nature of data)** |
| 2 | 7 custom phonetic tokens injected: drd, bkar, shans, bhut, darad, tabiyat, shikayat (p. 9, Eq. 3.1, Fig. 3.1) | `src/vocab_injection.py` builds its list from a variant table: **39 variant tokens are initialised (42 chunks planned)**, e.g. nahin→nahi, nhi→nahi. Of the seven named words, only "bhut" (from bahut/bohot), "darad" (from dard) and "tabiyat/tabiyyat" appear; **"drd", "bkar", "shans", "shikayat" do not**. The base tokenizer does split "drd" into "▁dr","d" and "bkar" into "▁b","kar" (verified), which matches the problem described | **CONTRADICTED (count and list); motivation VERIFIED** |
| 3 | Warm-start anchoring: v_drd←v_pain, v_bkar←v_fever, v_shans←v_breath (Eqs. 3.2–3.4) | The mechanism exists (`inject_vocabulary_and_init_embeddings` clones an anchor token's embedding into the new token). But the anchors are **canonical Hinglish spellings of the same word** (variant→canonical), **not English translations** such as pain/fever/breath | **PARTLY (mechanism verified; mappings contradicted)** |
| 4 | Dual-head multi-task network on XLM-RoBERTa-base, d_model 768, [CLS] pooling | `src/model.py`: encoder + dropout + two heads, [CLS] pooling, backbone `xlm-roberta-base` (checkpoint metadata) | **VERIFIED** |
| 5 | Heads described as MLPs "Linear 768→256 → ReLU" (Fig. 3.1) | `src/model.py` heads are **single `nn.Linear(hidden_size, …)`**, no 256-d layer, no ReLU | **CONTRADICTED** |
| 6 | Specialist head predicts **10** departments (p. 9, Fig. 3.1) | Code defines **13** specialist classes (CARDIO_PULM, ED, ENT_OPHTHALMO, GEN_MED, GI, NEURO, OBGYN, ONCOLOGY_HEME, ORTHO, PEDS, PSYCH, RENAL_URO, SURGERY) | **CONTRADICTED** |
| 7 | Severity head predicts 5 urgency levels | `SEVERITY_LABELS = S1..S5` | **VERIFIED** |
| 8 | Joint loss L = 1.0·L_spec + 1.2·L_sev | `DEFAULT_ALPHA = 1.0`, `DEFAULT_BETA = 1.2` in `src/model.py` | **VERIFIED (defaults exist); effect UNVERIFIED because no run completed** |
| 9 | Pipeline: MAX_LEN 64, batch size 8 (Fig. 3.1) | MAX_LEN 64 is used in the prototype; `configs/production_xlm_roberta.yaml` has batch_size 32; batch 8 not found | **PARTLY / UNVERIFIED** |
| 10 | Real-time dashboard with Python `rich` showing gradient convergence (p. 8) | `src/dashboard.py` uses `rich` progress and tables; never exercised in a completed training run | **PARTLY (component exists)** |
| 11 | "Validation performance ∼89.9% specialist accuracy and ∼88.0% severity accuracy" (p. 12) | **No checkpoint reproduces these.** The only XLM-R checkpoint is untrained (epoch 0, step 0); a 25-step checkpoint scores specialist 0.185 / severity 0.192 on 800 rows. On the legacy data the majority class alone gives severity accuracy **0.9559** and specialist accuracy 0.3214, so an "88% severity accuracy" would be uninformative even if reproduced; a TF-IDF baseline gives severity accuracy 0.9748 (macro-F1 0.6626) and specialist accuracy 0.3516 (macro-F1 0.2482) | **UNVERIFIED and not reproducible; misleading as a headline** |
| 12 | "Establishing a robust baseline for low-latency emergency healthcare routing" (p. 12) | No latency measurement, no trained model, no routing validation | **CONTRADICTED / unsupported** |
| 13 | "Bridges the semantic gap between raw conversational Hinglish patient inputs and accurate dual-head triage classification" | No evidence of accuracy; input was synthetic perturbation of English transcriptions | **CONTRADICTED / unsupported** |
| 14 | "Modifying the structural vocabulary matrix of XLM-RoBERTa to support unsegmented rural Hinglish clinical slang" | The code resizes the embedding matrix for the variant list; "rural slang" is not evidenced (variants are hand-written spelling alternatives) | **PARTLY** |
| 15 | Skills: "mock simulation profiles for CPU-constrained live deployment" (p. 10) | Not audited; no such component identified in this review | **UNVERIFIED** |
| 16 | Fig. 3.1 architecture diagram | Matches the *proposed* design in part; differs from the implementation at points 5, 6, 9 | **PARTLY** |

## C.3 Claims in the original that remain true in spirit
- A real problem: informal Hinglish spelling fragments in the XLM-R tokenizer.
- A vocabulary-extension and embedding-initialisation mechanism was implemented in PyTorch.
- A dual-head, joint-loss architecture was implemented and loads a checkpoint (untrained).

## C.4 How the new report handles each class
- Official items: reproduced as unmodified images of original pages 1, 2, 4, 5 and 6 in the front matter of this document.
- Proposed / implemented / experimental / current: each historical component is labelled in Chapter 3 with its status above.
- Contradicted or unverified numbers (17,996; 89.9%; 88.0%; 10 classes; 7 tokens; 256-d heads; drd←pain): stated once with the corrected value or "not reproducible"; they are not used as results.

## C.5 What I could not check
Whether an earlier training run existed on another machine (for example the DGX audit mentioned in `docs/DGX_TRAINING_AUDIT.md`) and produced those percentages; if you hold logs, they would change items 1, 9 and 11 from UNVERIFIED to verifiable. Do not state those figures without such a log.
