# Towards Multilingual Clinical Complaint Understanding: Synthetic Dataset Development and a Research-Oriented Triage Support Framework for English, Hindi, and Hinglish

**Type: preliminary methodology and project report.** Not a validated experimental study. No claim of novelty, clinical validity or deployment readiness is made.

## Abstract
Patients in India describe complaints in English, Hindi (Devanagari), Romanized Hindi and Hinglish, but we found no triage-oriented text resource with scenario-linked variants across these four forms (a gap observation from a limited, undocumented search, not a novelty claim). We describe the development and audit of MEDiTRIAGEAI-HX, a synthetic pilot dataset of 367 scenarios from 86 authored concept families (1,468 original texts, plus additional phrasings and style counterfactuals in later versions), labelled with a five-level urgency scale (U1–U5), flags for insufficient information and out-of-scope text, and 13 specialist groups. All text and labels are AI-authored from a deterministic lexicon; no clinician or native speaker has reviewed them. Audits found strong authoring shortcuts: third-person wording marked the most urgent class in 85% of texts, and a structure-only classifier reached macro-F1 0.40 on the original data. A style-counterfactual revision reduced the person-style association (Cramér's V 0.607 → 0.177 when pooled) but not structural shortcuts. On a family-level split (45/16/25 families), a fixed-configuration TF-IDF logistic-regression baseline reached urgency macro-F1 0.49 (dev) and 0.54 (eval) against 0.05–0.10 for the majority class, with 28–36% of truly urgent synthetic documents predicted as less urgent; specialist macro-F1 was 0.09–0.17. Dev and eval partitions were inspected during review and are treated as exposed. We also describe a research prototype (a Streamlit demonstration with a rule-based red-flag screen, a weak baseline, and an untrained transformer used only to demonstrate inference mechanics). The results show that lexical signal and authoring artefacts, not clinical understanding, dominate the current resource. We list the steps required before any model claim.

## 1. Introduction
Triage support for Indian users must handle code-mixed and romanised text. Public triage scales are built for trained clinicians using vital signs and discriminators, not for free-text classification [4–6, 9, 10]. Public code-mixed benchmarks cover other tasks [2], and code-switching augmentation is established [3]. This report documents what was built, how it was audited, and what it can and cannot support.

## 2. Problem statement
Given a short complaint in one of four linguistic forms, produce (a) an urgency level, (b) a specialist group, and (c) an explicit indication when information is insufficient or the text is not a clinical complaint — and evaluate whether performance reflects semantic understanding rather than superficial correlations. Labels in this work derive from *stated text only* and are a different construct from clinician triage.

## 3. Related work
- **Triage systems.** The Australasian Triage Scale policy and guidelines [4], the Emergency Severity Index handbook [5], WHO paediatric ETAT [6], validity studies of the Manchester Triage System and a review of paediatric triage validity [7, 8], the CAEP position statement on CTAS revisions [9], and Indian primary-care emergency guidance [10]. These use vital signs, clinical discriminators or resource estimates; none classifies from free text alone. The five-level shape is common to several, while ETAT and the Indian primary-care scheme use three tiers; our five levels are a design choice and are not equivalent to any of them.
- **Multilingual and code-mixed NLP.** XLM-R is a multilingual masked language model trained on 100 languages [1]; GLUECoS is an English–Hindi and English–Spanish code-switching benchmark [2]; CoSDA-ML augments training with code-switched data [3].
- **Prior art on Hinglish health text** was identified only in a limited search (`NOVELTY_AND_PRIOR_ART_REVIEW.md`); its bibliographic details are **not verified** and are therefore not cited here. Literature coverage is incomplete.

## 4. Research gap and contribution (stated cautiously)
We did not find, in a limited search, a scenario-linked four-form triage-text resource. This is an observation, not a novelty claim; the prior-art review is incomplete. The defensible contributions are: (i) a documented, reproducible, seeded dataset-construction protocol with provenance and hash-verified versions; (ii) an honest shortcut audit and counterfactual revision, including negative results; (iii) a family-level evaluation design and exploratory baselines; (iv) a research prototype with explicit safety disclosures.

## 5. Dataset development methodology
Concept authoring → seeded generation of scenario specifications (neutral duration, onset, associated symptoms, context) → label assignment from the specification before wording → rendering into four forms → provenance and QA. Versions: v1.0 (367 scenarios, 86 families), v1.1 (+ independent phrasing per family), v1.2 (+ style counterfactuals, surface variants). Class distribution (scenarios): U1 40, U2 76, U3 88, U4 71, U5 60, INSUFF 24, OOS 8. Language review is limited to automated checks (script consistency, anchor terms); 50 of 1,032 worksheet rows contain terms flagged as uncertain, and 2 rows were flagged by automated checks. Splits are by concept family. Original split S1 left 7 of 13 specialists without a test family; the proposed split S2 (45/16/25 families) places every urgency class in evaluation and 13 of 14 specialist groups (not CARDIO), with 0 related-family clusters spanning partitions (clusters defined manually; the TF-IDF near-duplicate check found no pair ≥ 0.5). **All partitions are exposed**; no sealed test set exists.

## 6. Urgency and specialist taxonomy
Urgency U1 (most urgent) to U5; flags `insufficient_information`, `uncertain` (with an adjacent alternative level), `out_of_scope`. Specialists: GEN_MED, CARDIO, RESP, NEURO, GI, GEN_SURG, ORTHO, ENT, OPHTH, DERM, OBGYN, PSYCH, URO_NEPH; paediatrics is an age attribute. The most urgent *stated* feature determines the level; unstated information is never inferred. The taxonomy has not been reviewed by a clinician.

## 7. System architecture
Prototype A (Streamlit, localhost): input validation, script detection, rule-based red-flag screen with emergency messaging, a TF-IDF/logistic-regression demonstration model trained on the S2 train families, and an XLM-R dual-head inference path whose checkpoint is **untrained** (step 0) and is shown for mechanics only. Prototype B (FastAPI + React) is a separate English emergency-department ESI model with conformal risk control, trained on credentialed data held locally; its Hindi/Hinglish renderings are lexicon re-renderings of English input and are not evidence of multilingual understanding. There is no database or authentication. Details: `SYSTEM_ARCHITECTURE.md`.

## 8. Experimental methodology and results (exploratory)
Fixed configurations (word and character TF-IDF with logistic regression, structure-only logistic regression, majority), no tuning or selection; training on S2 train (2,532 documents, 45 families); reporting on S2 dev (956 documents, 16 families) and eval (1,404 documents, 25 families); 95% percentile bootstrap over families (300 resamples).

| Urgency macro-F1 (present classes) | dev | eval |
|---|---|---|
| Majority class | 0.096 | 0.054 |
| Structure-only | 0.264 | 0.282 |
| TF-IDF word | 0.489 [0.339, 0.590] | 0.537 [0.417, 0.630] |
| TF-IDF char | 0.455 [0.313, 0.569] | 0.572 [0.451, 0.655] |
| Label-permuted control | 0.158 | 0.120 |

Under-triage (project definition, true U1/U2 predicted U3–U5): word TF-IDF 27.9% (dev), 35.7% (eval); predicted U4/U5: 15.1%, 15.5%. Specialist macro-F1: word 0.094 / 0.169; char 0.168 / 0.239. Language-wise macro-F1 varies without a consistent ordering (eval: English 0.504, Hindi 0.477, Romanized 0.537, Hinglish 0.603). Cross-script transfer of a bag-of-words model collapses (e.g. English→Hindi 0.080), and cross-language agreement is 0.25–0.27 versus 1.0 for a majority predictor, which shows agreement alone is uninformative. Training on all text kinds rather than originals only raised eval macro-F1 from 0.453 to 0.537 (single run). Transformer and consistency-learning experiments were **not run**; the protocol (family-level partitions, ≥ 10 families per reported cell, matched multitask baseline, ≥ 5 seeds, Holm correction, trivial-agreement control, success defined as gains on unseen families) is specified in `GATE4B_EVALUATION_REPAIR.md`.

## 9. Discussion
The lexical baseline is well above majority, structure-only and permuted controls, but the data are synthetic and labels follow the same lexicon that produced the text, so the measured signal is largely recovery of authored cues. The structure-only classifier's non-trivial score shows that residual stylistic shortcuts exist. Style counterfactuals fix person-style only when pooled with original texts and add no new concepts. Per-class conclusions are unsafe because they rest on 2–7 families.

## 10. Limitations
See `RESEARCH_LIMITATIONS.md`: synthetic AI-authored data; 86 families; no clinician or native-speaker review; exposed partitions; wide intervals; remaining shortcuts; own (unvalidated) under-triage definition; no trained multilingual transformer; red-flag keyword list unvalidated; two unharmonised taxonomies.

## 11. Ethical and clinical safety considerations
The system is a research demonstration, not a medical device; it must not be used for care decisions and does not replace a clinician or emergency assessment. The demonstration always displays emergency guidance (in India, 112), states that an absent red flag does not imply safety, shows a warning when the rule-based screen and the model disagree, and abstains when confidence is low (untuned threshold). Under-triage is the principal hazard; the baseline under-triages a substantial fraction of urgent synthetic cases. Credentialed patient data (MIMIC-IV-ED, MC-MED) stayed local and no patient-level data were uploaded; the optional external AI layer is off by default and must receive only synthetic text. Synthetic data must not be presented as real patient data.

## 12. Conclusion
We built and audited a reproducible synthetic multilingual triage-text resource and found that authoring shortcuts and tiny family counts limit what it can support. The honest outcome is a documented methodology, negative results and a concrete path: author new families, obtain a sealed set, perform native-speaker and clinician review, select a validated encoder, and then test the consistency hypothesis against a matched baseline.

## References
All entries below were checked against the cited record this session (ACL Anthology, IJCAI proceedings, arXiv/ACL/IJCAI search results) or the project's Source Register (`reports/dataset_rebuild/SOURCE_REGISTER.md`, documents opened 2026-12-11). Entries marked † carry only the details recorded in the register; exact titles/pages must be re-checked before submission.
1. Conneau A, et al. Unsupervised Cross-lingual Representation Learning at Scale. Proc. ACL 2020, pp. 8440–8451. DOI 10.18653/v1/2020.acl-main.747.
2. Khanuja S, Dandapat S, Srinivasan A, Sitaram S, Choudhury M. GLUECoS: An Evaluation Benchmark for Code-Switched NLP. Proc. ACL 2020, pp. 3575–3585. DOI 10.18653/v1/2020.acl-main.329.
3. Qin L, Ni M, Zhang Y, Che W. CoSDA-ML: Multi-Lingual Code-Switching Data Augmentation for Zero-Shot Cross-Lingual NLP. Proc. IJCAI 2020, pp. 3853–3860. DOI 10.24963/ijcai.2020/533.
4. Australasian College for Emergency Medicine. Policy on the Australasian Triage Scale (P06), v5, Nov 2023; and Guidelines on the Implementation of the Australasian Triage Scale in Emergency Departments (G24), V6, Nov 2023.
5. Agency for Healthcare Research and Quality / ESI Triage Research Team. Emergency Severity Index (ESI) Implementation Handbook, 2012 ed., AHRQ Pub. 12-0014.
6. World Health Organization. Emergency Triage Assessment and Treatment (ETAT): Manual for participants (2005); paediatric ETAT guideline page (2016, ISBN 978 92 4 1510219).
7. † Zachariasse JM, et al. Validity of the Manchester Triage System (paediatric ED). PLoS ONE 2017 (PMC5289484).
8. † Zachariasse JM, et al. Validity of triage systems for paediatric emergency care: systematic review. BMJ Open 2019 (PMC6549628).
9. Canadian Association of Emergency Physicians. Position statement on the 2016 CTAS revisions. CJEM 19 (Suppl 2), S18–S27, 2017. DOI 10.1017/cem.2017.365. (Official CTAS guideline text not verified.)
10. † National Health Systems Resource Centre / MoHFW India. Operational Guidelines for Management of Common Emergencies, Burns and Trauma at Primary Care Level, Annexure 4 (year not confirmed).

## Submission-readiness note
Defensible as a **preliminary methodology/project report with negative results**. Not defensible as a validated model or clinical study. Before submission: re-verify † references, complete the literature search, and keep all "exposed/synthetic/unreviewed" statements.
