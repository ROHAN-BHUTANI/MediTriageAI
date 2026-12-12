# Cross-Hospital Transfer of Text-and-Vitals Emergency Triage Models: An Exploratory Two-Site Study of Fusion, Threshold Recalibration and High-Acuity Safety Trade-offs

**DRAFT 1.2 (Phase 7G corrected copy of Draft 1.1; corrections M-1 to M-4 and minor items are logged in `M1_M4_CORRECTION_REGISTER.md` and `MINOR_CORRECTIONS_REGISTER.md`; Draft 1.1 (Phase 7D) and the original Draft 1 are unchanged). For supervisor review. Not submission-ready.** Exploratory, retrospective, two-site study. Research use only; no clinical deployment claim. Bracketed markers: `[CITE-PENDING: ...]` = a citation is needed but its bibliographic details are not yet verified (see `CITATION_VERIFICATION_REGISTER.md`); `[UNRESOLVED: ...]` = an evidence conflict that is not settled (see `CONFLICT_RESOLUTION_REGISTER.md`); `[DERIVED]` = computed from stored aggregate confusion matrices; `[no CI]` = no interval exists in the evidence base. Every number is traced in `MANUSCRIPT_EVIDENCE_TRACEABILITY.md`. Author list, affiliations, funding, ethics and data-use statements: to be completed by the authors.

---

## Abstract

**Background.** Models that predict emergency department (ED) triage acuity are usually trained and evaluated at one hospital. How they behave when moved to another hospital, what simple recalibration repairs, and what it leaves unsafe, are less often reported together.

**Objective.** To describe, in an exploratory two-site study, (i) the within-hospital value of fusing chief-complaint text with triage vital signs, (ii) the performance lost when models are applied to the other hospital, (iii) how much of that loss is recovered by label-light threshold recalibration, and (iv) what recalibration does to high-acuity sensitivity and false escalation.

**Methods.** Retrospective analysis of two credentialed public ED datasets, MC-MED (Stanford) and MIMIC-IV-ED (Beth Israel Deaconess), with ESI levels mapped to four classes (Low, Medium, High, Critical). Models used a frozen multilingual sentence embedding of the chief complaint and six triage vital signs, without age. Eight architectures (text-only, vitals-only, concatenation, gated, and gated variants with missingness indicators and mask augmentation) were trained on MC-MED (3 seeds) and applied unchanged to MIMIC-IV-ED train and validation partitions. In a second experiment, label-light adaptation (fixed source thresholds, temperature-and-bias recalibration, prevalence-matched cutpoints, macro-F1-optimised cutpoints, and "OALD", a provisional project label (its expansion is not recorded in the project documents) for a hospital-specific ordinal adaptation model with an admission-outcome head) was evaluated in both directions with patient-disjoint development and evaluation halves, 100 to 10,000 labelled target stays, and patient-level bootstrap intervals conditional on the trained encoders. The forward-direction comparison reported here is a post-hoc, exploratory equalised-information re-analysis outside the frozen protocol. All target cohorts had been used in earlier project work; no result is presented as pristine external validation.

**Results.** Within MC-MED, concatenation fusion exceeded text-only by 0.073 macro-F1 (95% CI 0.054 to 0.092) and vitals-only by 0.171 (0.156 to 0.187) in age-free models; a gated architecture was not distinguishable from concatenation without augmentation. Applied unchanged to MIMIC-IV-ED, age-free models lost 0.09 to 0.19 macro-F1; Critical recall fell from 0.14 to 0.44 within MC-MED to 0.05 to 0.09, and 0.65 to 0.77 of high-acuity stays (ESI 1 or 2) were assigned Low or Medium. Prevalence-matched cutpoints computed from labelled target stays raised macro-F1 in both directions (MC-MED to MIMIC: 0.333 to 0.481 with the cross-entropy encoder at n=1000; MIMIC to MC-MED: 0.413 to 0.484, also at n=1000; at n=100 the corresponding values were 0.468 and 0.475), and were not beaten by temperature-and-bias recalibration, macro-F1-optimised cutpoints, or the OALD model. At n=1000 the advantage of prevalence-matched cutpoints over OALD was about 0.083 [0.080, 0.086] in the MC-MED to MIMIC direction (same ordinal-encoder scores) and about 0.081 [0.073, 0.087] in the MIMIC to MC-MED direction (the primary comparison pre-specified in an internally frozen protocol, cross-entropy-encoder cutpoints versus OALD; 0.079 [0.071, 0.087] on the same ordinal-encoder scores). Their advantage over temperature-and-bias recalibration was about 0.066 [0.059, 0.072] in the MIMIC to MC-MED direction (the MC-MED to MIMIC point difference, 0.120, has no interval). In the MIMIC to MC-MED direction, the macro-F1 gain was accompanied by a fall in High+Critical recall from 0.611 to 0.539. In a descriptive, in-sample analysis (cutpoints set and evaluated on the same development half, six seeds; not independent held-out validation and possibly optimistic), imposing a High+Critical recall floor of 0.70, 0.80 and 0.90 lowered macro-F1 by about 0.013, 0.04 and 0.09 and raised false escalation to about 0.27, 0.39 and 0.57 in that direction. In MC-MED, calibration samples of 100 stays contained on average one Critical case. Adding an admission head improved admission AUROC (0.702 to 0.756) without improving triage classification.

**Conclusions.** In these two exploratory cohorts, moving thresholds recovered part of the macro-F1 lost across hospitals. Two separately constructed estimates are reported and must not be read as a direct comparison. (a) MC-MED to MIMIC: a label-using decomposition for the concatenation model suggests that about 58% of its macro-F1 loss is recoverable by re-choosing cutpoints (an oracle-cutpoint upper bound). (b) MIMIC to MC-MED: the realised gain of prevalence-matched cutpoints (`ce_uw`) is roughly one third of the gap to a reference value from a different cohort (the MIMIC source-validation partition; an approximate ratio, not a decomposition). They differ in model, method and reference value, and no shared range or general conclusion is drawn from them. Both are exploratory, label-informed estimates, not label-free, prospective or guaranteed calibration performance. Macro-F1 recovery did not imply recovered high-acuity sensitivity, and, in MC-MED (0.82% Critical), Critical-class behaviour could not be estimated from small calibration samples; in MIMIC-IV-ED (5.7% Critical) small samples did contain Critical cases, which does not by itself establish reliable estimation or a safety guarantee. Macro-F1 alone is an inadequate evaluation of cross-hospital triage models. The models are not suitable for clinical use.

**Keywords:** emergency department triage; Emergency Severity Index; cross-hospital transfer; recalibration; under-triage; multimodal learning; negative results.

---

## 1. Introduction

Emergency department (ED) triage assigns each arriving patient an acuity level that determines who is seen first. In the United States this is commonly done with the Emergency Severity Index (ESI), a five-level scale assigned by a triage nurse `[CITE-PENDING: ESI handbook]`. Triage is a high-volume decision made under time pressure with limited information, and ESI assignment varies between raters and settings `[CITE-PENDING: ESI inter-rater variability, e.g. Mistry et al. 2018]`. Machine-learning models that predict triage acuity from information available at arrival have been proposed to support or audit this decision.

Two kinds of information are available at triage in most departments: a short free-text chief complaint and a handful of vital signs. Each is incomplete alone: the complaint carries the presenting problem but not physiology, and vitals carry physiology but not context. Combining them (multimodal fusion) is an obvious design, but the benefit of a particular fusion architecture over simple concatenation, and whether any benefit survives a change of hospital, are empirical questions.

Moving a model between hospitals is difficult for several reasons that are hard to separate: the case mix and the prevalence of high-acuity patients differ; the same ESI level may be assigned with different thresholds in different departments; complaint wording and vital-sign recording practices differ; and ancillary information such as arrival mode has different distributions. A model trained at one hospital may still rank patients in a sensible order at another while its decision thresholds are wrong for the new population. Recalibration with a small amount of local labelled data is a standard remedy in the clinical prediction literature `[CITE-PENDING: recalibration across hospitals, e.g. eICU generalisability study]`, but what it repairs, and at what cost to the patients the triage system exists to protect, is rarely quantified together.

Two error types matter in different ways. Under-triage, assigning a high-acuity patient a lower acuity, risks delayed care. False escalation, assigning a lower-acuity patient a higher level, consumes scarce resources and can degrade the service to everyone. A headline metric such as macro-averaged F1 can improve while sensitivity for the highest-acuity patients falls, so triage evaluation should report these quantities explicitly.

This study asks four questions of two public ED datasets:

1. **Fusion.** Within one hospital, does fusing complaint text and triage vitals improve four-class ESI-derived urgency prediction over either alone, and do gated fusion, missingness indicators and mask augmentation add to simple concatenation?
2. **Transfer.** How much performance is lost, in macro-F1 and in high-acuity error rates, when models are applied unchanged to the other hospital?
3. **Recalibration.** How much of the loss is recovered by threshold recalibration from a small labelled sample, which rules work best, and how many labels are needed?
4. **Safety trade-off.** What does recalibration do to High and Critical recall and to false escalation, what does an explicit recall floor cost, and can such a floor be estimated from small samples?

This is an exploratory, retrospective, two-site study. We do not propose a new algorithm. We also report an investigated hypothesis (a hospital-specific ordinal model with an admission outcome head, called OALD here) that did not outperform simpler comparators. The target cohorts had been used in earlier project work, so none of the cross-hospital results is presented as pristine external validation. We do not claim that this is the first study to examine these questions; the related literature is incompletely surveyed (Section 2).

---

## 2. Related Work

Scope note. This section is not a systematic review. Search was screening-grade and partly snippet-based; the verification status of every reference is in `CITATION_VERIFICATION_REGISTER.md`. Only references whose bibliographic details were verified are cited by name. Statements about their content are limited to what was read (mostly abstracts) and are marked accordingly. Additional work in each area is expected to exist.

**Automated ED triage.** Prior work predicts ESI or related acuity from structured data and text on public ED datasets. Becerra Pabon et al. report an ordinal logistic model on MIMIC-IV-ED and call for cross-hospital validation (abstract level) [18]. Solaiman et al. benchmark deterioration prediction on a MIMIC-IV-ED cohort (abstract level) [9]. CRS-Triage, an arXiv preprint, proposes confidence- and reliability-aware selective triage that separately scores structured data and text reliability, penalises under-triage, and defers uncertain cases; its abstract reports experiments on MIMIC-IV-ED, and the HTML text of version 2 also contains MC-MED result tables [3]. We read only the abstract and searched the HTML text of version 2; its protocol and numbers were not examined, so we make no comparison. `[CITE-PENDING: further ESI/acuity prediction studies; verify definitions of under-triage used in the literature]`.

**Multimodal clinical prediction.** Fusion of text and structured data, modality dropout and mixture-of-experts fusion for incomplete clinical data have been studied outside and within triage. The one triage-specific item we verified at abstract level is a late-fusion ESI model evaluated from adults to a paediatric population (Yang and Mitr) [8]. `[CITE-PENDING: MICCAI 2025 multimodal ED triage paper; arXiv 2607.16662; arXiv 2305.02504; arXiv 2508.21793; arXiv 2403.06197]` These were located only as search snippets and are not described here. We therefore make no novelty claim about fusion architectures.

**Cross-hospital generalisation.** Adjacent work on MC-MED and MIMIC-IV-ED includes transfer of an ICU-mortality model from MIMIC-IV to MC-MED (Ismukhamedova et al., metadata verified) [6] and model updating on the two datasets for ICU and admission outcomes (Siddappa et al.) [7]. A benchmark of algorithmic fairness across two public datasets has been posted as a preprint (FairED, abstract read; the two datasets are not named in the abstract) [4]. A within-dataset leave-one-site-out simulation for ESI 1-2 escalation is reported by Bora et al. (abstract level) [5]. In imaging, pooled risk control has been reported to violate site-level targets at several institutions (Shahid; arXiv) [14], and missingness-aware conformal calibration under cross-hospital shift has been studied for mortality (You et al.) [15].

**Recalibration and distribution shift.** Threshold and intercept-slope recalibration across sites, temperature scaling and label-shift correction are established tools `[CITE-PENDING: temperature scaling; EM/BBSE label-shift correction; eICU recalibration study; cumulative-link ordinal models]`. Our contribution is not a new calibration method; it is a descriptive comparison of existing rules on one hospital pair in both directions.

**Safety and under-triage evaluation.** Finite-sample guarantees on high-acuity miss rates relate to order-statistic and tolerance-limit results (Wilks; Clopper and Pearson) [16, 17], training-conditional validity of conformal predictors (Vovk) [10], hierarchical prediction sets (Dunn, Wasserman and Ramdas) [11], risk-controlling threshold selection (Learn then Test, arXiv) [12] and critical analyses of finite-sample conformal guarantees at small calibration sizes (Kladny et al., arXiv) [13]. The authors' earlier manuscript on high-probability under-triage control uses such constructions (`paper/triagesafe.tex`, not part of this study). Here we use the same ideas only to bound what can be learned about a recall floor from a small calibration sample; we claim no new guarantee.

**Outcome-supervised prediction.** Outcome-anchored or outcome-supervised acuity scores, including from MIMIC-IV-ED, have been reported `[CITE-PENDING: Yu et al. 2024; Jung et al. 2026; Cochran et al. 2019; Levin et al. e-triage]`. We examine one such design (an admission head) and report that it did not improve triage classification in our setting.

---

## 3. Datasets and Cohort Construction

Both datasets are credentialed PhysioNet resources used under their data-use agreements. All patient-level data, per-visit predictions and embeddings remained on local storage. This manuscript contains aggregate results only.

### 3.1 MC-MED
MC-MED (Multimodal Clinical Monitoring in the Emergency Department; Stanford Health Care adult ED; PhysioNet v1.0.0, published 3 March 2025) [1]. The dataset description states 118,385 adult ED visits to monitored beds between September 2020 and September 2022 from 70,545 patients aged 18 or older. The local project file `visits.csv` contains **106,293 visits from 61,027 patients** (row and distinct-patient counts computed for this manuscript from the local file `data/mc_med/visits.csv`; no patient-level values are reported). **[UNRESOLVED: the 12,092-visit and 9,518-patient difference between the release description and the local file is not explained by any document in the project, and the local file's provenance (release version, filtering) is not recorded. No explanation is asserted here.]** Of the local visits, 105,834 (60,837 patients) have a recorded ESI and were used; 459 visits without ESI were dropped. Class counts were Low 10,344, Medium 70,068, High 24,554, Critical 868 (Critical 0.82%).

### 3.2 MIMIC-IV-ED
MIMIC-IV-ED v2.2 (Beth Israel Deaconess Medical Center; published 5 January 2023), which the release page describes as containing about 425,000 ED stays [2]. The local project builder produced 418,084 stays after earlier project-specific exclusions (stays without ESI or complaint, per the project's audit; the exact exclusion counts relative to the release were not re-verified), divided by patient into train (292,652 stays), validation (62,711) and a test partition (62,721). **The test partition was not used in this study.** It had been scored by at least 14 models in earlier project work and is not a pristine hold-out; earlier project documents that describe it as "sealed" or "untouched" are stale (see `CONFLICT_RESOLUTION_REGISTER.md`). All MIMIC-IV-ED results here use the train and validation partitions only: **355,363 stays from 171,084 patients** (58,662 patients with more than one stay); Low 25,161, Medium 191,298, High 118,494, Critical 20,410 (Critical 5.7%).

### 3.3 Labels and four-class mapping
ESI 1 maps to Critical, ESI 2 to High, ESI 3 to Medium, and ESI 4 and 5 are merged as Low. The four-class mapping is a project choice. ESI is assigned by a triage nurse; MIMIC-IV-ED documents the field as triage acuity assigned by the care provider and does not name ESI in the page we consulted. Identical label codes at two hospitals do not establish identical clinical meaning.

### 3.4 Inputs and missingness
Inputs were the chief complaint (embedded text; English only), six triage vital signs (temperature, heart rate, respiratory rate, oxygen saturation, systolic and diastolic blood pressure), sex and a binary ambulance-arrival indicator. Age was available in MC-MED but not in MIMIC-IV-ED; all cross-hospital models were therefore trained without age. No diagnosis, disposition or post-triage field was an input. Temperature was converted from Fahrenheit to Celsius in MIMIC-IV-ED.

| Item | MC-MED (local, ESI present) | MIMIC-IV-ED (train+val) |
|---|---|---|
| Stays or visits | 105,834 | 355,363 |
| Patients | 60,837 | 171,084 |
| Prevalence Low / Medium / High / Critical | 0.098 / 0.662 / 0.232 / 0.008 (all used visits; computed from counts); test split 0.100 / 0.655 / 0.236 / 0.0085 | 0.071 / 0.538 / 0.333 / 0.057 |
| ESI 1-2 share | about 24% | 39% |
| Missing temperature / HR / RR / SpO2 / SBP / DBP | 8.1% / 0.1% / 0.2% / 0.2% / 0.4% / 0.4% | 4.1% / 2.5% / 3.3% / 3.3% / 2.8% / 3.1% |
| EMS arrival | 19.9% | 36.2% |
| Unique normalised complaints | 10,077 | 50,772 |
| Share of stays whose exact complaint string occurs in MC-MED training | 92.5% (MC-MED test) | 20.5% |
| Admission rate | 40.7% (observation counted as admission) | 39.0% of evaluable stays (definition of ADMITTED not verified) |
Vital-sign medians and interquartile ranges were similar across hospitals; this does not show that the relationship between vitals and acuity is similar. MIMIC-IV-ED vitals had been range-cleaned by the project's earlier builder whereas MC-MED vitals had not, so preprocessing was not at parity.

### 3.5 Patient-level splitting
MC-MED was split by patient (MRN, seed 20261201) into train, validation and test of 73,965, 15,902 and 15,967 visits (42,585, 9,126 and 9,126 patients); no patient appeared in two splits (recomputed in an independent audit). MIMIC-IV-ED partitions were built by grouped splitting on subject identifier with zero overlap. For cross-hospital adaptation experiments, each target cohort was split again by patient into a development half (source of calibration samples) and an evaluation half ("confirm" in project terminology), with zero patient overlap asserted in code.

### 3.6 Exposure of the cohorts
Both cohorts were used in earlier project work. MC-MED visits were scored in earlier reverse-direction shift analyses; MIMIC-IV-ED train and validation partitions were used in earlier project studies and, here, as the external evaluation cohort. Neither "confirm" half is untouched, because it was scored by all methods in these experiments. These results are therefore development-stage and exploratory.

---

## 4. Methods

### 4.1 Input representation
The chief complaint was lower-cased and embedded with a frozen multilingual MiniLM sentence encoder (maximum length 32 tokens, mean pooling, L2 normalisation; 384 dimensions) `[CITE-PENDING: MiniLM / multilingual sentence encoder]`. The encoder was not fine-tuned. Vital signs were z-scored with the training-set median and standard deviation, missing values set to zero, with binary missingness indicators where specified. Sex and EMS arrival entered as binary features. Normalisation statistics were fixed from MC-MED training data in the forward direction and from MIMIC-IV-ED training data in the reverse direction.

### 4.2 Architectures (eight, trained on MC-MED, 3 seeds each)
All models are small multilayer perceptrons (hidden width 256, ReLU, dropout 0.2) with an urgency head (four classes) and an auxiliary admitting-service head trained only on admitted patients. Variants:
- **Text-only** and **vitals-only**: one tower and the heads.
- **Concatenation**: two towers, concatenated and passed through one linear layer.
- **Gated**: a learned sigmoid gate computed from both tower outputs mixes them elementwise.
- **Gated with missingness indicators** (the gate also sees the indicators) and **gated with mask augmentation** (random vital-sign and text dropout during training; per-sample vital drop probability uniform on 0 to 0.5 and text drop probability 0.1).
- **Concatenation with indicators and augmentation**, and **gated with indicators and augmentation**.
In-domain only, LightGBM on the same features and single-task variants served as additional comparators.

### 4.3 Training and validation
Class-weighted cross-entropy; AdamW, learning rate 2e-3, weight decay 1e-4, batch 512, at most 30 epochs, early stopping with patience 5 on validation macro-F1 (the mean over tasks for multi-task models). Model selection used the MC-MED validation split only. No MIMIC-IV-ED data entered training, validation, selection or preprocessing in the first experiment (Section 5.2). Two sets of checkpoints exist: with age (original) and without age (age-free); the cross-hospital analyses use only age-free models.

### 4.4 Metrics
Macro-F1 (primary), per-class precision and recall, **Critical recall** (true Critical predicted Critical), **High recall**, **High+Critical recall** (true High or Critical predicted High or Critical), **severe under-triage** (true High or Critical predicted Low or Medium; equal to 1 minus High+Critical recall by construction; a project-specific definition not validated against a clinical standard), **false escalation** (true Low or Medium predicted High or Critical, over true Low and Medium) and escalation positive predictive value. Also quadratic weighted kappa, c-index (mean pairwise class AUROC of an ordinal score), AUROC for High-or-Critical versus rest, Brier score and top-label expected calibration error. Uncertainty: patient-grouped bootstrap (1,000 resamples in the transfer tables; 200 in the adaptation experiments), applied to seed-averaged metrics. These intervals describe test-sample uncertainty conditional on the trained encoders; training-seed variability is reported separately as standard deviation.

### 4.5 Adaptation rules (frozen encoder; n labelled target stays)
- **Fixed source thresholds** (n = 0): the source decision rule applied unchanged.
- **Temperature and bias**: temperature plus class biases fitted by regularised likelihood on the n target stays.
- **Prevalence-matched cutpoints**: an ordinal score is formed (expected acuity for the cross-entropy encoder; latent score for the ordinal encoder) and the three cutpoints are set at score quantiles matching the class counts of the calibration sample (plus-one smoothing). This rule uses target class counts; it is not label-free.
- **Macro-F1-optimised cutpoints**: cutpoints chosen to maximise macro-F1 on the calibration sample (a post-hoc, exploratory comparator).
- **Label-shift correction (BBSE)**: label-free; evaluated in the forward direction only.
- **OALD** (see 4.6).
In the equalised-information re-analysis, every rule received only the n calibration stays.

### 4.6 OALD: an investigated hypothesis
OALD (a provisional project name, not an established method; the acronym is not expanded in the project documents) hypothesised that separating a shared latent acuity score from hospital-specific ordinal thresholds, and adding an admission-outcome head trained on the source hospital, would improve cross-hospital triage beyond ordinary recalibration. A latent score s (a linear function of the hidden layer) feeds an ordinal channel P(Y ≥ k) = sigmoid((s − τ_k) / κ), with target thresholds τ and scale κ estimated from the n calibration stays with a weak Gaussian prior, and an admission head sigmoid(α s + β) with α shared across sites. We report OALD as a comparator that was pre-specified to be tested against recalibration baselines and that did not outperform them. Four encoders were compared in the forward direction: class-weighted cross-entropy (`ce_w`), unweighted cross-entropy (`ce_uw`), ordinal without outcome head (`ord`) and ordinal with admission head (`ord_out`).

---

## 5. Experimental Protocol

### 5.1 Status
All cross-hospital analyses are exploratory and development-stage. One hypothesis was pre-specified in an internally frozen protocol (reverse direction, Section 5.4); no entry in a public registry was found in the project records. Nothing here is independent confirmatory evidence.

### 5.2 Experiment A: zero-shot transfer of fusion architectures (MC-MED to MIMIC-IV-ED)
Eight age-free architectures × 3 seeds (24 checkpoints) were trained on MC-MED and applied unchanged, with argmax decisions, to the MIMIC-IV-ED train and validation partitions (355,363 stays; all treated as one evaluation cohort). Code was frozen and hashed before training. The 24 original and 24 age-free checkpoints were independently re-run in an audit, which reproduced all saved probabilities and recomputed all 72 metric sets exactly.

### 5.3 Experiment B: forward adaptation (MC-MED to MIMIC-IV-ED)
Four encoders × 10 seeds trained on MC-MED. The MIMIC-IV-ED train+validation cohort was split by patient into development (178,702 stays) and evaluation halves (176,661 stays, 85,694 patients). Calibration samples contained n = 0, 100, 300, 1,000, 3,000 or 10,000 stays, one per patient, drawn from the development half, with 10 draws per n. The first analysis gave some rules (prevalence matching) access to the unlabelled scores of the whole development half while others saw only the n-sample; the "best comparator" for the primary test was also selected on the evaluation half. Both defects were found in an internal audit, disclosed, and corrected in an equalised-information re-analysis (Section 6.4), which we treat as the reportable version. That re-analysis is post-hoc and exploratory and lies outside the frozen protocol.

### 5.4 Experiment C: reverse adaptation (MIMIC-IV-ED to MC-MED)
Two encoders (`ce_uw`, `ord_out`) were trained on MIMIC-IV-ED train and validation and applied to all 60,837 MC-MED patients, split by patient into development (30,160 patients; 52,838 stays) and evaluation halves (30,677 patients; 52,996 stays; 436 Critical). The protocol, code and hashes were frozen before training and one primary hypothesis was pre-specified in it: prevalence-matched cutpoints on `ce_uw` achieve higher macro-F1 than OALD at n = 1,000. **Six complete seeds (0, 1, 2, 5, 6, 7) were used**, not ten, because of compute limits, through a fallback declared in advance; the only code edit after freezing was the seed list. (An auto-generated header in one results table wrongly says ten seeds; see conflict register.) All reverse source-model runs reached the 15-epoch cap. Calibration sizes were 100 to 10,000 with 10 draws each; confidence intervals were patient-level bootstrap (200 resamples). MC-MED had already been used in earlier project work, so this experiment is a protocol-frozen replication on a previously exposed cohort.

### 5.5 Experiment D: calibration-size and safety-constraint feasibility
Using only saved scores and target-development data (not the evaluation halves), a read-only analysis evaluated rules that set the Medium-to-High cutpoint so that sample High+Critical recall reaches an illustrative floor R (Table 5 reports R = 0.5, 0.6, 0.7, 0.8, 0.9 and 0.95; the estimation analyses of Section 8 are described for 0.7, 0.8 and 0.9), with and without a one-sided 95% Clopper-Pearson lower bound, and an empirical Critical-recall rule. Thirty calibration draws per seed and size (the first ten identical to Experiments B and C) were evaluated on the patient-disjoint remainder of development. The grid of R values has no clinical justification. This analysis did not examine the evaluation halves. The population operating curves of Table 5 are descriptive and in-sample: cutpoints were set and evaluated on the same development half, so they are not independent held-out validation and may be optimistic; the size of any such optimism was not quantified.

**Differences between Experiment D (Table 5 and Section 8) and Experiments B and C (Table 4).** The results are not interchangeable, because several things differ at once: (i) *seeds:* Experiment D used the six seeds 0, 1, 2, 5, 6, 7 in **both** directions, whereas forward Experiment B used ten seeds (reverse Experiment C also used these six); (ii) *partition:* Experiment D used the target-**development** half, whereas Table 4 reports the **evaluation** half; (iii) *cutpoint source:* the population operating curves of Table 5 set the cutpoints from the class counts of the whole development half (or swept the Medium-to-High cutpoint on it) and evaluate on the same half, so they are descriptive and in-sample, whereas Table 4 cutpoints come from calibration samples of n = 1,000 stays and are evaluated on the separate evaluation half; (iv) *draws:* Table 5 uses no calibration draws, whereas the estimation results in Section 8 use 30 draws per seed and size evaluated on the patient-disjoint development remainder. For example, the prevalence-matched macro-F1 for `ce_uw` is 0.485 in the forward Table 5 row and 0.481 in forward Table 4, and 0.486 versus 0.484 in the reverse direction. These pairs should not be read as one quantity estimated twice, and the difference is not attributed to any single factor, because the factors above are confounded with each other.

### 5.6 Partitions not used
The MIMIC-IV-ED test partition and the MC-MED forward test scores were not used for any new analysis in this study. MC-MED's test split was used for the in-domain results of Experiment A, as in the original study design; it is exposed.

---

## 6. Results

### 6.1 Within-hospital performance (MC-MED test; 3 seeds)
Table 1 gives the age-free models; the original with-age checkpoints are in the supplement. Intervals are patient-grouped bootstrap intervals (test-sample uncertainty, conditional on trained models).

**Table 1. MC-MED test (15,967 visits; Critical n = 136), age-free models.**
| Model | Macro-F1 [95% CI] | Critical recall [95% CI] | Severe under-triage [95% CI] |
|---|---|---|---|
| Text only | 0.485 [0.464, 0.508] | 0.137 [0.079, 0.200] | 0.489 [0.473, 0.505] |
| Vitals only | 0.387 [0.369, 0.405] | 0.309 [0.236, 0.388] | 0.590 [0.574, 0.606] |
| Concatenation | 0.559 [0.539, 0.577] | 0.402 [0.323, 0.486] | 0.506 [0.490, 0.522] |
| Gated | 0.557 [0.538, 0.574] | 0.426 [0.347, 0.508] | 0.478 [0.462, 0.494] |
| Gated + indicators | 0.550 [0.531, 0.568] | 0.436 [0.349, 0.517] | 0.504 [0.488, 0.521] |
| Gated + augmentation | 0.555 [0.536, 0.571] | 0.412 [0.333, 0.491] | 0.434 [0.418, 0.450] |
| Concatenation + indicators + augmentation | 0.550 [0.531, 0.568] | 0.395 [0.315, 0.471] | 0.476 [0.460, 0.494] |
| Gated + indicators + augmentation | 0.563 [0.544, 0.580] | 0.441 [0.359, 0.521] | 0.451 [0.434, 0.468] |

Fusion improved over single modalities: concatenation minus text-only +0.073 (95% CI 0.054 to 0.092), minus vitals-only +0.171 (0.156 to 0.187), with every seed higher (age-free, independent recomputation). In the original with-age models, the corresponding differences were +0.074 [0.053, 0.095] and +0.127 [0.112, 0.144]. A plain gate was not distinguishable from concatenation (−0.002 [−0.010, 0.006]). The gated model with indicators and augmentation exceeded concatenation with the same additions by +0.013 [0.005, 0.021] in-domain; this single matched pair cannot be attributed to gating. In the original with-age models, LightGBM on the same features (macro-F1 0.555) was within +0.007 [−0.004, 0.019] of the best neural model. Multi-task training added no urgency benefit (+0.001 [−0.009, 0.012]).

Critical recall was low (0.14 to 0.44) and variable across seeds (standard deviation up to 0.09 in the with-age runs); Critical-class intervals rest on 136 test visits. Of 136 Critical visits, the gated model with indicators and augmentation, on average, labelled 61 as High, 15 as Medium and 60 as Critical (mean confusion matrix); most Critical errors were adjacent-class.

**Table 2. Per-class precision / recall, MC-MED test, selected age-free models (mean over seeds).**
| Model | Low | Medium | High | Critical |
|---|---|---|---|---|
| Text only | 0.45 / 0.57 | 0.77 / 0.73 | 0.48 / 0.50 | 0.47 / 0.14 |
| Vitals only | 0.07 / 0.01 | 0.71 / 0.89 | 0.53 / 0.37 | 0.29 / 0.31 |
| Concatenation | 0.48 / 0.56 | 0.77 / 0.82 | 0.62 / 0.46 | 0.39 / 0.40 |
| Gated | 0.46 / 0.58 | 0.78 / 0.80 | 0.60 / 0.49 | 0.36 / 0.43 |
| Gated + ind. + aug. | 0.49 / 0.54 | 0.78 / 0.79 | 0.58 / 0.52 | 0.39 / 0.44 |
(All eight models and MIMIC-IV-ED are in the supplement.)

**Derived metrics `[DERIVED, no CI]`.** From the stored seed-mean confusion matrices, High recall within MC-MED was 0.37 to 0.53 and false escalation 0.09 to 0.16 across the eight age-free models (for example concatenation 0.461 and 0.086; gated + ind. + aug. 0.515 and 0.115). High+Critical recall equals 1 minus the severe under-triage column of Table 1. No intervals were computed for these derived values.

**Missing-modality robustness (exploratory; with-age models; no CIs).** With all vitals missing at test time, fusion without mask augmentation fell to 0.439, below text-only (0.485); with augmentation it reached 0.47 to 0.48. With text removed, fusion models (0.41) fell below vitals-only (0.433). With partial degradation of both modalities, augmented fusion exceeded both single-modality models (0.50 versus 0.376 and 0.433 at 50% word loss). Differences below about 0.01 should be read as noise. This pattern supports augmentation, not the gate.

### 6.2 Zero-shot transfer to MIMIC-IV-ED (Experiment A)
**Table 3. Age-free models, MC-MED test versus MIMIC-IV-ED (355,363 stays; Critical n = 20,410), argmax decisions, 3 seeds. MIMIC intervals reflect test-sample noise only and are narrow (about ±0.002); the seed standard deviation (0.004 to 0.015) is the relevant uncertainty.**
| Model | Macro-F1 MC-MED | Macro-F1 MIMIC [95% CI] | Difference [95% CI] | Crit. recall MC-MED → MIMIC | Severe UT MC-MED → MIMIC |
|---|---|---|---|---|---|
| Text only | 0.485 | 0.348 [0.346, 0.350] | −0.138 [−0.159, −0.115] | 0.14 → 0.05 | 0.49 → 0.77 |
| Vitals only | 0.387 | 0.294 [0.292, 0.295] | −0.093 [−0.111, −0.076] | 0.31 → 0.07 | 0.59 → 0.71 |
| Concatenation | 0.559 | 0.370 [0.368, 0.372] | −0.188 [−0.207, −0.169] | 0.40 → 0.06 | 0.51 → 0.75 |
| Gated | 0.557 | 0.381 [0.379, 0.383] | −0.175 [−0.194, −0.157] | 0.43 → 0.07 | 0.48 → 0.71 |
| Gated + indicators | 0.550 | 0.379 [0.376, 0.381] | −0.171 [−0.189, −0.153] | 0.44 → 0.08 | 0.50 → 0.72 |
| Gated + augmentation | 0.555 | 0.400 [0.398, 0.402] | −0.154 [−0.171, −0.136] | 0.41 → 0.08 | 0.43 → 0.65 |
| Concat. + ind. + aug. | 0.550 | 0.388 [0.386, 0.390] | −0.162 [−0.180, −0.143] | 0.39 → 0.09 | 0.48 → 0.71 |
| Gated + ind. + aug. | 0.563 | 0.400 [0.397, 0.402] | −0.163 [−0.181, −0.144] | 0.44 → 0.09 | 0.45 → 0.67 |

Every architecture lost 0.09 to 0.19 macro-F1. Critical recall fell to 0.05 to 0.09 while Critical precision stayed 0.43 to 0.66 (not comparable across cohorts because prevalence differs: 0.85% versus 5.7%). Severe under-triage rose to 0.65 to 0.77. High+Critical recall on MIMIC-IV-ED was 0.23 to 0.35 `[DERIVED, no CI]` (for example concatenation 0.253, gated + augmentation 0.346), and false escalation 0.055 to 0.104 `[DERIVED, no CI]`. The fusion margin over text-only shrank from +0.073 in-domain to +0.022 [0.021, 0.024] externally (3 of 3 seeds). Models trained with mask augmentation scored 0.018 to 0.021 higher on MIMIC-IV-ED than matched models without it (each with all three seeds higher), and differed by between −0.008 and +0.013 in-domain (the +0.013 pair is discussed in Section 6.1); this is one external dataset and three seeds, and the mechanism is not identified. AUROC for High-or-Critical versus rest changed less (for concatenation 0.814 to 0.748) than macro-F1, but this is not a like-for-like comparison and AUROC also degraded. Calibration worsened (expected calibration error 0.069 to 0.098 versus 0.03 to 0.04 in-domain for fusion models, uncorrected by design).

Reweighting the MIMIC-IV-ED stays to MC-MED class prevalence (a label-shift assumption affecting evaluation only) raised macro-F1 by only about 0.02 (concatenation 0.370 to 0.393), so prevalence differences alone do not explain the loss. Complaint-vocabulary overlap, label practice, arrival mix and preprocessing differ and are confounded with hospital; we did not isolate any of them.

### 6.3 Ranking versus threshold (forward direction; concatenation model; 3 seeds)
This subsection is exploratory and label-informed: cutpoints are chosen using target labels, so the shares below are upper bounds for one model family, not label-free performance. Using expected acuity as an ordinal score, the c-index fell from 0.814 (MC-MED) to 0.739 (MIMIC-IV-ED). Of the 0.189 macro-F1 loss for concatenation (0.559 to 0.370), about 0.109 (58%) was recoverable by re-choosing cutpoints, 0.063 (33%) was ranking residual and 0.017 (9%) cut-family mismatch. These are upper bounds that use target labels, for one model family. This decomposition was run only in the forward direction; the reverse estimate in Section 7 is a different kind of quantity and the two are not comparable. Prevalence-quantile cutpoints (0.477) came within 0.002 of cross-fitted oracle cutpoints (0.479), which are not a deployable method. With argmax, Critical recall on MIMIC-IV-ED was 0.063 and severe under-triage 0.747; with oracle cutpoints, 0.326 and 0.414.

### 6.4 Label-light recalibration, both directions (Experiments B and C)

**Table 4. Methods at n = 1,000 labelled target stays (equalised information; evaluation half; forward 10 seeds, reverse 6 seeds; macro-F1 with 95% patient-bootstrap CI where stored). Not interchangeable with Table 5 (development half, six seeds in both directions; see Section 5.5).**
| Direction and method | Macro-F1 | High+Crit. recall | Crit. recall | Severe UT | False esc. |
|---|---|---|---|---|---|
| **MIMIC → MC-MED** (6 seeds × 10 draws; evaluation half) | | | | | |
| Source thresholds, no adaptation (`ce_uw`) | 0.413 [0.408, 0.418] | 0.611 | 0.467 | 0.389 | 0.205 |
| Temperature + bias (`ce_uw`) | 0.418 [0.409, 0.427] | 0.338 | 0.087 | 0.662 | 0.056 |
| Prevalence-matched cutpoints (`ce_uw`) | 0.484 [0.475, 0.491] | 0.539 | 0.284 | 0.461 | 0.150 |
| Prevalence-matched cutpoints (`ord_out`) | 0.482 [0.473, 0.489] | 0.547 | 0.305 | 0.453 | 0.156 |
| Macro-F1-optimised cutpoints (`ce_uw`) | 0.444 [0.439, 0.448] | 0.588 | 0.552 | 0.412 | 0.185 |
| OALD (`ord_out`) | 0.403 [0.392, 0.412] | 0.326 | 0.138 | 0.674 | 0.049 |
| **MC-MED → MIMIC** (10 seeds × 10 draws; post-hoc equalised-information re-analysis, outside the frozen protocol; evaluation half) | | | | | |
| Source thresholds, n = 0 (`ce_uw` / `ord_out`) | 0.333 / 0.342 | [no CI] | [no CI] | [no CI] | [no CI] |
| Temperature + bias (`ce_uw`) | 0.361 | n/a | 0.15 | 0.63 | 0.11 |
| Prevalence-matched cutpoints (`ce_uw`) | 0.481 | n/a | 0.39 | 0.38 | 0.25 |
| Prevalence-matched cutpoints (`ord_out`) | 0.455 | n/a | 0.36 | 0.39 | 0.28 |
| Macro-F1-optimised cutpoints (`ce_uw` / `ord_out`) | 0.479 / 0.453 | n/a | 0.34 (`ord_out`) | 0.37 (`ord_out`) | 0.29 (`ord_out`) |
| OALD (`ord_out`) | 0.372 | n/a | 0.09 | 0.59 | 0.14 |
Forward-direction High+Critical recall equals 1 minus severe under-triage (about 0.62 for prevalence cutpoints `ce_uw` and 0.41 for OALD, derived from the two-decimal under-triage values) and is not separately listed in the source; intervals for the forward post-hoc re-analysis cells other than the paired differences below were not stored in the reports we read `[no CI]`. Reverse-direction safety columns carry intervals in `results.json`/`RESULTS_TABLES.md`; they are omitted here for width and given in the supplement.

*Sample size.* Prevalence-matched macro-F1 was nearly flat in n: reverse `ce_uw` 0.475, 0.481, 0.484, 0.488, 0.490 at n = 100, 300, 1,000, 3,000, 10,000; forward 0.468 (n = 100), 0.481 (1,000), 0.481 (10,000). Most of the macro-F1 gain was therefore available from about 100 labelled stays, but this statement applies to macro-F1 only (Section 8).

*Paired differences.* Prevalence cutpoints minus OALD, same scores: forward (`ord_out` scores, n = 1,000) +0.083 [0.080, 0.086] (the originally reported 0.110 was inflated by an information asymmetry and a comparator selected on the evaluation half); reverse, internally protocol-frozen primary (`ce_uw` cutpoints minus OALD, n = 1,000) **+0.081 [+0.073, +0.087]**, positive at all five sizes (+0.071 to +0.097). Prevalence cutpoints minus temperature-and-bias: reverse +0.066 [0.059, 0.072] at n = 1,000 (forward point difference 0.481 − 0.361 = 0.120 `[no CI]`). Macro-F1-optimised minus prevalence cutpoints: forward −0.002 (no gain), reverse −0.040 [−0.046, −0.033]. Reverse-direction OALD (0.403) was close to no adaptation (0.413) and below temperature-and-bias (0.418); forward OALD (0.372) was above fixed source thresholds (0.333 to 0.342, about +0.03) but below every cutpoint rule.

*Ranking.* The ordinal encoders gave no ranking benefit: forward c-index 0.744 (`ord`) to 0.734 (`ord_out`); reverse 0.7925 (`ord_out`) versus 0.7952 (`ce_uw`), with source-validation macro-F1 0.595 versus 0.615. Under prevalence matching the two reverse encoders tied (0.482 versus 0.484).

*Probability calibration.* OALD was well calibrated (forward n = 1,000 ECE 0.017; reverse 0.008 to 0.035 for probability methods) yet was a poor macro-F1 decision rule, because argmax of calibrated probabilities under-assigns the minority classes.

*Statistical status.* Intervals resample evaluation patients conditional on trained encoders; encoder-retraining variance and draw-to-draw dependence (draws within a seed share the development pool) are not in them. Only the reverse primary comparison was pre-specified in the internal frozen protocol; other comparisons are exploratory and no multiplicity correction was applied.

### 6.5 Outcome supervision (forward direction)
Adding an admission head (`ord` to `ord_out`) raised admission AUROC from 0.702 to 0.756 and AUPRC from 0.584 to 0.651 on MIMIC-IV-ED. Triage macro-F1 after identical adaptation changed by −0.004 to −0.010 (interval excluding zero in the original report), the ranking c-index fell from 0.744 to 0.734, and prevalence cutpoints gave 0.455 (`ord_out`) versus 0.472 (`ord`) at n = 1,000. Zero-shot macro-F1 differed by +0.002. In the reverse direction the encoder set contained no ordinal encoder without an outcome head, and admission AUROC was not evaluated, so the effect of outcome supervision could not be isolated there.

### 6.6 Summary of the OALD negative result
At n = 1,000, prevalence-matched cutpoints exceeded OALD in macro-F1 by about 0.083 [0.080, 0.086] in the MC-MED to MIMIC direction (same `ord_out` scores, equalised-information re-analysis) and by about 0.081 [0.073, 0.087] in the MIMIC to MC-MED direction (internally protocol-frozen primary: `ce_uw` cutpoints versus OALD; 0.079 [0.071, 0.087] on the same `ord_out` scores). The originally reported forward gap of 0.110 is superseded (Section 5.3). Prevalence-matched cutpoints also exceeded temperature-and-bias recalibration by about 0.066 [0.059, 0.072] in the MIMIC to MC-MED direction (point difference 0.120, no interval, in the MC-MED to MIMIC direction). OALD also produced higher severe under-triage (forward 0.59 versus 0.38; reverse 0.67 versus 0.46), lower Critical recall (forward 0.09 versus 0.39; reverse 0.14 versus 0.28) and no ranking gain. Hypotheses H1 (decomposition) was supported descriptively; H2 (site-specific thresholds help) was supported only in the MC-MED to MIMIC direction and only against fixed thresholds and temperature-and-bias (forward OALD 0.372 versus 0.333 and 0.342 for fixed source thresholds and 0.361 for temperature-and-bias); in the MIMIC to MC-MED direction OALD (0.403) did not outperform temperature-and-bias (0.418) or fixed source thresholds (0.413), so no consistent advantage across the two directions is shown; H3 (outcome supervision helps external discrimination) was mixed; the full model did not beat its components (H4).

---

## 7. Cross-Hospital Generalization

**Degradation.** In Experiment A all eight architectures lost substantial macro-F1 (0.09 to 0.19), the loss was seed-consistent, and the loss concentrated in the High and Critical classes. In Experiment C, the unadapted `ce_uw` model reached macro-F1 0.413 on MC-MED, against 0.615 macro-F1 for the same encoder on the MIMIC-IV-ED source validation partition (different cohorts, not a paired comparison). Both transfer directions between the two hospitals (a single hospital pair) show the same qualitative pattern. The cause of the loss is not identified: label-prior reweighting recovered only about 0.02 (0.015 to 0.023) for each of the three models reweighted in the audit (text-only, concatenation, and the architecture the audit calls the proposed one), against zero-shot losses of 0.09 to 0.19 across the eight architectures (Table 3), and differences in label practice, complaint vocabulary, arrival mix, missingness, and preprocessing remain confounded with hospital.

**Ranking versus threshold.** **Forward direction.** The labelled upper-bound decomposition (Section 6.3) suggests that, for the concatenation model, the larger part of the loss is a threshold effect (about 58%) and a smaller, non-trivial part (about 33%) is ranking loss that no recalibration could recover. This is exploratory: it uses target labels to choose the cutpoints, covers one model family and three seeds, and is an upper bound on what recalibration could recover, not a label-free or prospective result. **Reverse direction.** No decomposition was run. A crude ratio is available from reported values: prevalence-matched macro-F1 0.484 minus unadapted 0.413, divided by the unadapted macro-F1 gap to the `ce_uw` encoder's MIMIC source-validation macro-F1 of 0.615 (0.071 / 0.202, about 35%). Because the 0.615 reference comes from a different cohort with a different class mix (Critical 5.7% versus 0.82%), and macro-F1 depends on class prevalence, this ratio is approximate and is not a decomposition; it is given only as a rough descriptive indication for the reverse direction. **The forward figure (about 58%) and the reverse figure (about 35%) are different kinds of quantity and must not be read as a direct comparison.** They differ in the model (concatenation versus `ce_uw`), in the method (a label-informed oracle-cutpoint upper bound versus the realised gain of a prevalence-matched rule) and in the reference value (the same model's MC-MED test macro-F1, 0.559, versus the MIMIC source-validation macro-F1 of `ce_uw`, 0.615); in both cases the reference comes from a different cohort with a different class mix from the target. No shared range or general conclusion about the threshold share of the loss is drawn from the two figures. Neither estimate should be read as a label-free calibration guarantee. Because changing cutpoints leaves the ranking unchanged by construction, the constancy of the c-index across recalibration rules is an identity rather than a finding. In the forward direction, the remaining gap between recalibrated performance (about 0.48) and in-domain performance (0.56) is consistent with ranking limitation; no corresponding statement is made for the reverse direction, whose in-domain reference (0.615) comes from a different cohort.

**Prevalence-matched recalibration.** The simplest rule, setting cutpoints to reproduce the calibration sample's class proportions, was the strongest of those compared in both directions at n ≥ 100 and was not improved by directly optimising macro-F1 on the calibration sample. It is not label-free: it uses class counts from labelled target stays. Its comparison with the original OALD in the first forward run was confounded by extra unlabelled-score information; the equalised re-analysis reduced the apparent gap (0.110 to 0.083) but not its sign.

**Temperature-and-bias recalibration.** Likelihood-based recalibration of class probabilities improved macro-F1 only slightly in the reverse direction (+0.005) and moderately in the forward direction (about +0.03), and reduced Critical recall (reverse 0.467 to 0.087; High+Critical recall 0.611 to 0.338). Fitting probabilities faithfully to a prevalence-skewed target pulls decisions toward the majority class.

**Why simple calibration outperformed OALD.** We have a consistent but untested explanation. OALD fits thresholds by likelihood and decides by argmax of calibrated probabilities (ECE 0.017), which under-assigns Critical and High; macro-F1 and high-acuity recall reward placing boundaries where the minority classes lie in score space, which is what prevalence matching does. Equalising information did not close the gap. Using identical scores (`ord_out`), the decision rule alone moved macro-F1 from 0.372 to 0.455. This is a hypothesis; we did not test it with interventions.

**Recovered macro-F1 is not recovered safety.** In the reverse direction prevalence matching raised macro-F1 (0.413 to 0.484) and lowered High+Critical recall (0.611 to 0.539), raising severe under-triage from 0.389 to 0.461. In the forward direction the best recalibrated rule still gave severe under-triage 0.38 and false escalation 0.25. Macro-F1-optimised cutpoints retained recall (0.588) at the cost of 0.04 macro-F1. The two quantities answer different questions.

---

## 8. Safety and Error Analysis

All statements in this section are retrospective, exploratory, and made on exposed development partitions. No model is called safe.

**Critical versus High recall.** High+Critical recall depends only on the Medium-to-High cutpoint; Critical recall depends on the High-to-Critical cutpoint. Constraining the former does not constrain the latter: under High+Critical floors, Critical recall stayed at the prevalence-matched value of the same setting. The numbers quoted for this are different settings of `ce_uw`, not alternative estimates of one quantity: reverse 0.244 and forward 0.411 for calibration samples of n = 1,000 (six seeds by 30 draws, held-out development remainder; computed in the Phase 6A analysis output, which is outside the repository); reverse 0.209 and forward 0.377 on the full-development-half population curves of Table 5 (in-sample); and reverse 0.284 and forward 0.39 in Table 4 (evaluation half; n = 1,000; reverse six seeds by ten draws, forward ten seeds by ten draws). Argmax Critical recall in transfer was 0.05 to 0.09; with oracle cutpoints, 0.33 (forward, concatenation).

**Severe under-triage definition.** Severe under-triage is a true ESI 1 or 2 stay predicted ESI 3 to 5. It equals 1 minus High+Critical recall; a Critical stay predicted High, or a High stay predicted Critical, counts as correct. It measures disagreement with a recorded nurse-assigned label, not missed deterioration, and it can be driven to zero by escalating everyone, so it must be read with false escalation.

**Trade-off with a recall floor (descriptive and in-sample, target-development half, six seeds in both directions, frozen scores; not held-out validation and possibly optimistic; see Section 5.5 for how this differs from Table 4).**
**Table 5. Macro-F1, false escalation and escalation precision as the High+Critical recall floor R varies (`ce_uw`; target-development half; six seeds (0, 1, 2, 5, 6, 7) in both directions; cutpoints set and evaluated on the same development half, so descriptive and in-sample, not held-out validation and possibly optimistic; bootstrap CI for macro-F1 resamples development patients; the grid is illustrative, no clinical justification). Not interchangeable with Table 4 (Section 5.5).**
| R | Reverse macro-F1 [95% CI] | Reverse false esc. | Reverse esc. PPV | Forward macro-F1 [95% CI] | Forward false esc. | Forward esc. PPV |
|---|---|---|---|---|---|---|
| 0.50 | 0.486 [0.474, 0.494] | 0.124 | 0.558 | 0.476 [0.473, 0.479] | 0.169 | 0.654 |
| 0.60 | 0.485 [0.473, 0.493] | 0.186 | 0.502 | 0.484 [0.482, 0.488] | 0.236 | 0.620 |
| 0.70 | 0.473 [0.462, 0.482] | 0.270 | 0.447 | 0.482 [0.480, 0.486] | 0.324 | 0.581 |
| 0.80 | 0.448 [0.437, 0.457] | 0.386 | 0.393 | 0.458 [0.456, 0.462] | 0.466 | 0.524 |
| 0.90 | 0.393 [0.382, 0.402] | 0.574 | 0.329 | 0.400 [0.398, 0.404] | 0.673 | 0.462 |
| 0.95 | 0.323 [0.313, 0.331] | 0.747 | 0.284 | 0.358 [0.356, 0.362] | 0.793 | 0.435 |
| Prevalence-matched | 0.486 (recall 0.536) | 0.145 | 0.536 | 0.485 (recall 0.615) | 0.247 | 0.615 |
In this descriptive, in-sample analysis, raising the floor from the prevalence-matched value to 0.70 cost about 0.013 macro-F1 (reverse) and 0.003 (forward); 0.80 cost about 0.04 (reverse) and 0.027 (forward); 0.90 cost about 0.09. A floor of 0.70 to 0.80 means escalating 27% to 47% of Low and Medium patients. These curves are operating points on frozen scores, not a calibrated procedure; bootstrap bands resample development patients only, and, being in-sample, the curves are not held-out estimates and may be optimistic. Fixed source thresholds were dominated in the reverse direction (macro-F1 0.411 at recall 0.62 versus 0.473 at 0.70) and gave High+Critical recall of 0.21 in the forward direction (`ce_uw`).

**Calibration sample size and Critical-case scarcity.** In MC-MED (Critical 0.82%), calibration samples of 100 stays contained on average 1.0 Critical case (37% contained none), samples of 300 contained 3.4 (3% none), 1,000 contained 9.0 and 3,000 contained 27.0 (six seeds by 30 draws, development half; draws within a seed share a pool; the earlier ten-draw Experiment C reported 0.7 Critical cases and 40% zero-Critical samples at n = 100, which is the same quantity over fewer draws). A one-sided 95% Clopper-Pearson bound on recall with zero misses needs 9, 14 and 29 constrained cases for R = 0.7, 0.8 and 0.9; for Critical recall at R = 0.8 that is more than the average at n = 1,000. Any Critical-specific threshold or recall statement at n ≤ 300 (and, for guarantee-style statements, at n = 1,000) is unsupported in MC-MED. The two cohorts differ in Critical prevalence (MC-MED 0.82%, MIMIC-IV-ED 5.7%), and calibration samples are drawn from the target hospital, so the scarcity described above was shown with MC-MED as the target (MIMIC to MC-MED direction) and not identically in both directions. With MIMIC-IV-ED as the target (MC-MED to MIMIC direction) all classes were present at every size (at least 2 Critical cases at n = 100); this is a property of that cohort, not a transferable result, and having at least two Critical cases does not establish reliable Critical-specific estimation or a dependable safety guarantee.

**Constraint estimation (reverse, `ce_uw`, held-out development remainder; six seeds by 30 draws).** The draw-to-draw standard deviation of held-out High+Critical recall was 0.037 to 0.088 at n = 100, 0.026 to 0.062 at 300, 0.016 to 0.033 at 1,000 and 0.007 to 0.016 at n ≥ 3,000. A naive empirical rule (choose the cutpoint so sample recall reaches R) met R on held-out data in only 16% to 61% of draws at n ≥ 1,000, with mean held-out recall 0.0 to 1.2 points below R. The conservative Clopper-Pearson rule met R in 91% to 93% of draws at n = 1,000 and 68% to 97% at n ≥ 3,000 (nominal 95%), at a cost: at n = 100 and R = 0.8 it reached 96% satisfaction with macro-F1 0.324 (below the unadapted 0.411) and false escalation 0.69, and at R = 0.9 it was infeasible in 77% of draws. In the forward direction the empirical rule over-shot (satisfied in 83% to 100% of draws at n ≥ 1,000), so the direction and size of the bias depend on the cohort.

**One stay per patient versus all visits.** Calibration samples used one stay per patient; evaluation used all stays of held-out patients (1.75 stays per patient in MC-MED, 2.09 in MIMIC-IV-ED), so calibration is patient-weighted and evaluation visit-weighted. In a limited check (reverse, `ce_uw`, R = 0.70, n = 3,000 and 10,000), held-out recall was 0.688 on all stays versus 0.695 on one stay per patient (target 0.70): the weighting explains about half of the shortfall; the remaining part is unexplained. Whether a recall bound transfers depends on matching sampling unit and exchangeability between calibration and deployment.

**Why no recall floor is recommended.** Neither the project nor the literature we verified supplies a clinically justified minimum recall or maximum false-escalation rate, ESI itself is a noisy label, and no unexposed cohort is available. A floor therefore cannot be pre-specified for a confirmatory test. A safety-constrained calibration method was considered and not pursued as a method contribution: no clinically justified constraint level exists, and the repository's own earlier work already implements a conformal risk-control construction for under-triage (`triagesafe/crc.py`). We make no broader prior-art claim, because the literature search was not systematic (Section 2).

---

## 9. Discussion

**What the experiments show.** In these two exploratory cohorts: (i) fusing complaint embeddings with triage vitals improves four-class urgency prediction within a hospital, by a margin that a gradient-boosted model on the same features approaches (this comparison was made with the with-age models only; Section 6.1); (ii) the improvement largely does not carry across hospitals at the default decision rule, and high-acuity error rates become very large; (iii) part of the macro-F1 loss is attributable to decision thresholds, and macro-F1 above the zero-shot value can be reached from about 100 labelled target stays by matching score cutpoints to the class counts of the sample; two separately constructed estimates of the share of loss this represents are reported (about 58% forward, an exploratory, label-using, one-model oracle-cutpoint upper bound; roughly one third reverse, an approximate realised-gain ratio against a different-cohort reference); they are not comparable like for like and no common range is drawn (Section 7); (iv) this does not reliably recover high-acuity sensitivity; (v) in a descriptive, in-sample analysis (Table 5; cutpoints set and evaluated on the same development half, so not held-out validation and possibly optimistic), an explicit recall floor could be reached but at a steep false-escalation cost, and in MC-MED it could not be estimated for the rarest class (Critical) from small samples (Section 8).

**Why fusion gains may not transfer.** The text pathway depends on vocabulary (only 20.5% of MIMIC-IV-ED complaint strings occurred in MC-MED training), the vitals pathway on measurement practice and cleaning, and the decision layer on prevalence and labelling thresholds. Fusion's advantage over text alone shrank from 0.073 to 0.022. These are plausible factors, not demonstrated causes.

**Why recalibration can improve aggregate metrics.** Macro-F1 weights classes equally, and the default thresholds learned at one hospital under-use the High and Critical classes at a hospital where they are more common (forward) or collapse them where they are rarer (reverse). Re-placing cutpoints to match the observed class mix raises minority-class F1. That the prevalence rule matched oracle cutpoints in the forward direction suggests that, for macro-F1, class proportions carry most of the useful threshold information.

**Why macro-F1 is insufficient alone.** Reverse-direction prevalence matching raised macro-F1 by 0.07 while lowering High+Critical recall by 0.07. A macro-F1-optimised cutpoint kept recall but scored lower. Reporting macro-F1 without High+Critical recall, Critical recall, false escalation and escalation precision would have misrepresented the result. This is a reporting recommendation, not a new finding about metrics.

**Why outcome supervision did not improve triage.** Admission improved as a target and not triage. A plausible reading, untested, is that admission pulls the latent score toward resource use rather than nurse-assigned acuity. This is one outcome, one site pair, and a definition of admission that differs between hospitals; no causal statement is warranted.

**What the negative OALD result contributes.** A theoretically motivated hospital-specific ordinal model with outcome supervision did not beat a one-line rule in either direction, and its failure was robust to equalising information, to a protocol-frozen replication, and to calibration (it was well calibrated). This narrows where effort should go: likelihood-fitted site thresholds are not a substitute for decision rules matched to the evaluation objective. The result may not extend to larger models, fine-tuned encoders, other outcomes or other hospitals.

**Implications for future research.** (i) Report High+Critical recall, Critical recall, false escalation and escalation precision with every macro-F1, and state sampling units. (ii) Evaluate on cohorts not used for method development and, if possible, prospectively. (iii) Pre-specify clinically justified operating constraints with clinicians before estimating them. (iv) Size calibration samples by the count of the rarest constrained class rather than the total. (v) Investigate the cause of cross-hospital loss with controlled experiments (label-practice agreement, complaint normalisation, vital-sign reprocessing).

---

## 10. Limitations

1. **Two hospitals only**, both US academic centres, English text, two time windows; no broad multi-hospital evidence. Findings may not hold elsewhere.
2. **Previously exposed cohorts and partitions.** Both cohorts shaped earlier research decisions and were scored by earlier analyses; the evaluation halves were scored by every method here; the MC-MED test split is exposed; the MIMIC-IV-ED test partition (not used) is also exposed.
3. **No pristine independent confirmation.** The reverse experiment is a protocol-frozen replication of a pattern first observed in the forward direction; only one hypothesis was pre-specified, in an internally frozen protocol (no public registration).
4. **No prospective validation** and no clinician or workflow evaluation.
5. **Imperfect labels.** ESI is nurse-assigned, variable between raters and sites; "under-triage" here is disagreement with a recorded label. The five-to-four class merge is a project choice.
6. **Hospital-specific workflow and policy effects** are confounded with every cross-hospital difference.
7. **Small Critical-class calibration samples.** In MC-MED, Critical-specific conclusions at n ≤ 300 are unsupported and guarantee-style statements need thousands of stays. In MIMIC-IV-ED (Critical 5.7%) small samples did contain Critical cases (at least 2 at n = 100), which does not establish reliable Critical-specific estimation or a dependable safety guarantee there.
8. **Uncertainty.** Intervals are conditional on trained encoders (3, 6 or 10 seeds), exclude encoder-retraining variance, and calibration draws within a seed are dependent. Narrow MIMIC-IV-ED intervals reflect sample size, not certainty. Derived metrics and several forward cells have no intervals. No multiplicity control was applied.
9. **Differences between transfer directions.** Forward and reverse experiments differ in encoder set, seed count (10 versus 6), cohort preparation and partition sizes; reverse source models all reached the 15-epoch cap; outcome supervision could not be isolated in reverse; the replication is of the headline comparison only.
10. **Outcome labels** (admission) reflect clinical decisions, bed capacity and local policy, and MC-MED counts observation as admission; ICU and mortality were not harmonised.
11. **Rule properties.** The strongest rule uses target class counts, so it is not label-free; the ranking-versus-threshold decomposition uses labels and one model family.
12. **Model scope.** Frozen embeddings, simple MLPs, age excluded, English only, vital cleaning not at parity; no Hindi or Hinglish evaluation despite a multilingual encoder.
13. **Cohort size discrepancy.** The local MC-MED file contains fewer visits than the dataset description, for an undocumented reason `[UNRESOLVED]`.
14. **Sampling unit.** Calibration is patient-weighted and evaluation visit-weighted; the effect was only partly explained.
15. **Reproducibility.** Artifacts are untracked or git-ignored; one analysis script lives outside the repository; nothing is committed. Literature coverage is not systematic; several references remain unverified.
16. **No demonstrated clinical utility or deployment readiness.** Critical recall of 0.05 to 0.09 and severe under-triage of 0.65 to 0.77 at the default rule, and 0.38 to 0.46 for the best recalibrated rule, mean these models must not be used to triage patients or to rule out critical illness.
17. **Table 5 is descriptive and in-sample.** The recall-floor operating curves (Table 5, and the abstract, Section 8, Section 9 and Section 11 statements that rest on them) set cutpoints and are evaluated on the same development half. They are not independent held-out validation and may be optimistic; the size of the optimism was not quantified. Any High+Critical floor result is therefore an operating-point description on frozen scores, not an estimate of deployable performance.
18. **Post-hoc forward re-analysis.** The forward-direction cells of Table 4 come from an equalised-information re-analysis run after the first forward analysis was found to give some rules extra information (Section 5.3). It lies outside the frozen protocol, is post-hoc and exploratory, and several of its cells have no confidence interval.

---

## 11. Conclusion

In two exploratory, previously exposed ED cohorts, text-and-vitals triage models lost much of their within-hospital performance when moved to the other hospital, and the losses were largest for the highest-acuity patients. Moving cutpoints with about 100 labelled local stays recovered part of the macro-F1 loss (two separately constructed, non-comparable estimates: about 58% forward, an exploratory label-using oracle-cutpoint upper bound for one model; roughly one third reverse, an approximate realised-gain ratio against a different-cohort reference), and more elaborate hospital-specific ordinal adaptation with an outcome head did not improve on this. Recovered macro-F1 did not mean recovered sensitivity: in one direction it fell, and, in a descriptive in-sample analysis (cutpoints set and evaluated on the same development half; not held-out validation and possibly optimistic), imposing a recall floor was costly in false escalations; in MC-MED, where Critical stays are rare (0.82%), Critical-specific behaviour could not be estimated from small calibration samples. Cross-hospital triage models should be evaluated with high-acuity recall, false escalation and sampling-unit-aware calibration reporting, on cohorts not used in development, and with clinically justified operating constraints, before any claim of safety is considered.

---

## References (verified; see `CITATION_VERIFICATION_REGISTER.md` for basis and method)
1. Kansal A, Chen E, Jin T, Rajpurkar P, Kim D. Multimodal Clinical Monitoring in the Emergency Department (MC-MED), version 1.0.0. PhysioNet; 2025. doi:10.13026/jz99-4j81.
2. Johnson A, Bulgarelli L, Pollard T, Celi LA, Mark R, Horng S. MIMIC-IV-ED, version 2.2. PhysioNet; 2023. doi:10.13026/5ntk-km72.
3. Qiang G, Chen Y, Liu T, Rotenberg D, Kim EH, Fang F. CRS-Triage: Confidence- and Reliability-Aware Selective Triage under Incomplete Clinical Evidence. arXiv:2608.03862 (v2, 22 Nov 2026).
4. Mai X, Liu Y, Ning Y, Wacker DA, Lin M, et al. FairED: An Open Benchmarking Framework for Reproducible Evaluation of Algorithmic Fairness in Emergency Care Across Clinical Sites. Research Square preprint, doi:10.21203/rs.3.rs-9161309/v1 (not peer reviewed).
5. Bora et al. (Zendal). Applied Sciences 16(14):7263, 2026. doi:10.3390/app16147263. (Metadata verified earlier; full text not read.)
6. Ismukhamedova et al. Frontiers in Medical Technology 8:1902843, 2026. (Metadata verified earlier.)
7. Siddappa et al. arXiv:2611.28968. (Verified earlier.)
8. Yang and Mitr. arXiv:2604.09905, 2026. (Abstract read earlier.)
9. Solaiman et al. arXiv:2602.20168, 2026. (Read earlier.)
10. Vovk V. Conditional validity of inductive conformal predictors. Machine Learning 92(2-3):349-376, 2013. doi:10.1007/s10994-013-5355-6.
11. Dunn R, Wasserman L, Ramdas A. Distribution-free prediction sets for two-layer hierarchical models. J Am Stat Assoc 118(544):2491-2502. doi:10.1080/01621459.2022.2060112.
12. Angelopoulos AN, Bates S, Candès EJ, Jordan MI, Lei L. Learn then Test: Calibrating Predictive Algorithms to Achieve Risk Control. arXiv:2110.01052. (Journal venue conflicting; cited as arXiv.)
13. Kladny K-R, Schölkopf B, Koch L, Baumgartner CF, Muehlebach M. A Critical Perspective on Finite Sample Conformal Prediction Theory in Medical Applications. arXiv:2512.14727, 2025.
14. Shahid et al. arXiv:2606.20115, 2026. (Verified earlier; first-author given name not recorded.)
15. You L, Ou D, Shi H, Dai S. Missingness-Aware Conformal Prediction Under Cross-Hospital Distribution Shift. arXiv:2609.30781, 2026.
16. Wilks SS. Determination of sample sizes for setting tolerance limits. Ann Math Stat 12:91-96, 1941. doi:10.1214/aoms/1177731788. (Title not re-verified; Crossref DOI verified earlier.)
17. Clopper CJ, Pearson ES. The use of confidence or fiducial limits illustrated in the case of the binomial. Biometrika 26:404-413, 1934. doi:10.1093/biomet/26.4.404. (Title not re-verified.)
18. Becerra Pabon et al. Revista Ciencias Biomédicas 14(4):216-227, 2025. doi:10.32997/rcb-2025-5945. (Metadata verified earlier.)

Data-use statement, ethics statement, code and data availability, funding and competing interests: to be completed.
