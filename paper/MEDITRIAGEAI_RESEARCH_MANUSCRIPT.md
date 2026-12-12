# MediTriageAI: A Multitask Multilingual NLP Framework for Hinglish Clinical Complaint Classification

**Status: unpublished working draft for supervisor review. Not peer reviewed. No model performance claim is made.**

## 1. Abstract
MediTriageAI is a dual-head multitask framework that routes a free-text complaint, possibly Hinglish, to a clinical department and an urgency level using a shared XLM-RoBERTa encoder. We describe the architecture, a vocabulary-expansion step for transliteration variants, and an audit of the available data. The audit finds that Hinglish text is synthetic (templated perturbation of public English transcriptions), urgency labels are regex-generated and about 96% one class, and department labels are mapped specialty metadata that a TF-IDF baseline predicts with macro-F1 0.25. Consequently we report no clinical performance and instead document baselines, failure modes and a reproducible inspection toolchain.

## 2. Introduction
Patients in India often write in romanised Hindi mixed with English. Spelling varies (bohot, bahut, bhut), which fragments subword tokenisation. We study whether a multitask encoder with extended vocabulary can support routing, and what evidence is needed before such a claim is meaningful.

## 3. Related Work
Multilingual pretrained encoders (Conneau et al., 2020) and code-mixed benchmarks (Khanuja et al., 2020) motivate the setting. Multitask learning (Caruana, 1997) motivates shared encoders. Triage acuity commonly follows the Emergency Severity Index (Gilboy et al.). We do not claim novelty over these; the contribution is an auditable implementation and a negative-evidence analysis.

## 4. Problem Formulation
Input x (text). Outputs: department y_d in 13 classes, urgency y_u in {S1..S5}. Both are predicted jointly.

## 5. Dataset
Source: public MTSamples transcriptions (4,999) expanded to 19,996 rows (one English plus three Hinglish-perturbed variants), cleaned to 16,030 (`dataset_improved.csv`, split train 12,853 / val 1,587 / test 1,590, grouped by source note, 0 overlap). Hinglish rows are a templated phrase plus one fragment of the English note (median 103 characters).

## 6. Labels
Department: mapped from the transcription's `medical_specialty` (71-entry table; unmapped to GEN_MED). Urgency: `regex_heuristic_v0` for all rows. No clinician annotation exists.

## 7. Method
Tokenizer: xlm-roberta-base plus 39 spelling-variant tokens; 7 of them initialised by cloning an anchor embedding (those whose anchor is an original single token). Encoder: XLM-R base. Representation: [CLS]. Heads: Dropout(0.1) then Linear(768,13) and Linear(768,5).

## 8. Loss and Optimisation
Masked focal loss (gamma 2.0) with weights 1.0 (department) and 1.2 (urgency); AdamW with encoder learning rate 2e-5 and head 1e-4 (configuration `configs/production_xlm_roberta.yaml`).

## 9. Experimental Protocol
Seed-grouped fixed split; baselines: majority, stratified random, TF-IDF + logistic regression (with and without class balancing). Metrics: accuracy, balanced accuracy, macro-F1, per-class recall, confusion matrices.

## 10. Results
Validation, `dataset_improved`. Urgency: majority accuracy 0.9559 (macro-F1 0.1955); TF-IDF 0.9792 (macro-F1 0.5612), balanced 0.9748 (0.6626). Department: majority 0.3214 (macro-F1 0.0374); TF-IDF 0.3440 (0.1588), balanced 0.3516 (0.2482). A deterministic normalisation of spelling variants lowered department macro-F1 from 0.2482 to 0.2395. No transformer result is reported: the only local checkpoints are 25-step or step-0 smoke runs.

## 11. Ablations
Only the normalisation ablation above. Earlier ablation numbers in repository drafts are placeholders and are not used.

## 12. Error Analysis
English-subset macro-F1 is 0.51 versus 0.20 for Hinglish: the model has little signal in the templated Hinglish input. Urgency accuracy is dominated by the majority class.

## 13. Embedding Analysis
At initialisation each anchored token has cosine 1.0 with its anchor; 32 of 39 tokens keep the default resize initialisation. No claim about learned semantics is made.

## 14. Limitations
Synthetic text; heuristic urgency labels; weak department signal; no clinician validation; no trained transformer evaluated; the submitted report's 89.9% / 88.0% could not be reproduced and its 10-department, 7-token design differs from the implementation.

## 15. Ethics and Safety
Research prototype, not a medical device; must not guide care. No patient data were used; MTSamples is public. Any real deployment would require clinician-labelled data, prospective validation and regulatory review.

## 16. Conclusion
The framework is implemented and inspectable, but the available data cannot support a clinical performance claim. The next step is clinician-labelled Hinglish data and a reproduced training run.

## 17. References
- Conneau, A. et al. (2020). Unsupervised Cross-lingual Representation Learning at Scale. ACL 2020.
- Devlin, J. et al. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. NAACL 2019.
- Lin, T.-Y. et al. (2017). Focal Loss for Dense Object Detection. ICCV 2017.
- Loshchilov, I. and Hutter, F. (2019). Decoupled Weight Decay Regularization. ICLR 2019.
- Caruana, R. (1997). Multitask Learning. Machine Learning 28.
- Khanuja, S. et al. (2020). GLUECoS: An Evaluation Benchmark for Code-Switched NLP. ACL 2020.
- Gilboy, N. et al. Emergency Severity Index (ESI): A Triage Tool for Emergency Department Care, Implementation Handbook (AHRQ).
- MTSamples: Transcribed medical transcription sample reports (mtsamples.com).
