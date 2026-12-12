# Phase 7A: Claims and limitations register

Three parts: (1) claims the manuscript may make, with required qualifiers; (2) claims it must not make; (3) mandatory limitation statements with draft wording. Evidence references are to `MASTER_EVIDENCE_TABLE.md` (MET) section letters or to the named report.

## 1. Permitted claims (each must carry its qualifier)

| ID | Claim (as it may be written) | Rating | Required qualifiers | Evidence |
|---|---|---|---|---|
| P1 | Late fusion of complaint embedding and triage vitals beats either modality alone for four-class ESI-derived urgency within MC-MED | Supported | 3 seeds; one hospital; frozen embeddings; macro-F1 +0.074 [0.053, 0.095] vs text, +0.127 [0.112, 0.144] vs vitals | MET B1, B4 |
| P2 | A plain gate gives no demonstrated advantage over concatenation; mask augmentation, not gating, accounts for the robustness and the roughly +0.02 external gain, and LightGBM on the same features is statistically indistinguishable in-domain | Supported with limitations | one matched pair at +0.013; external effect from one dataset and 3 seeds is exploratory; mechanism unknown | MET B4; `final_research_audit/01` |
| P3 | Age-free fusion models lose 0.09-0.19 macro-F1 when applied unchanged to the other hospital, with Critical recall 0.05-0.09 and severe under-triage 0.65-0.77 | Supported with limitations | direction MC-MED to MIMIC-IV-ED only for this number; MIMIC cohort exposed; argmax rule; CIs cover test-sample noise not seed variance | MET B2 |
| P4 | In the reverse direction the unadapted source rule reaches macro-F1 0.413 on MC-MED (source-validation 0.615 for the same encoder) | Supported with limitations | exploratory; validation vs confirm partitions differ | MET C2 |
| P5 | Roughly 58% of the macro-F1 loss on MIMIC (concat model) is recoverable by re-choosing cutpoints and roughly 33% is ranking loss | Exploratory only (upper bounds) | uses target labels; one model family; 3 seeds | MET C1 |
| P6 | Prevalence-matched cutpoints on a plain cross-entropy encoder, set from about 100 labelled target stays, raise macro-F1 to 0.48 in both directions and were not beaten by likelihood-fit temperature+bias, a target-fitted ordinal channel, or macro-F1-optimised cutpoints | Supported with limitations | EXPL; both cohorts exposed; the rule uses the calibration sample's class counts (target labels); safety not recovered | MET C1, C2 |
| P7 | The preregistered reverse-direction hypothesis (prevalence cuts beat OALD at n=1000) was supported (+0.081 [+0.073, +0.087]) | Supported with limitations | replication on a previously exposed cohort, 6 seeds, CIs conditional on trained encoders | `PHASE5C_REPORT.md` |
| P8 | Macro-F1 gain from recalibration need not increase high-acuity sensitivity: in the reverse direction High+Critical recall fell from 0.611 to 0.539 while macro-F1 rose from 0.413 to 0.484 | Supported with limitations | one direction; "high-acuity" = ESI 1-2 labels; project definition of under-triage | MET C2 |
| P9 | Enforcing a High+Critical recall floor trades macro-F1 and false escalation steeply: floors 0.7/0.8/0.9 cost about 0.013/0.04/0.09 macro-F1 and raise false escalation to about 0.27/0.39/0.57 (reverse) and 0.32/0.47/0.67 (forward) | Exploratory only | target-dev, descriptive curve on frozen scores; illustrative grid; no clinically justified floor | MET E |
| P10 | Critical-class (ESI 1) behaviour cannot be estimated from small calibration samples in MC-MED (37% of n=100 and 3% of n=300 samples contain none; about 9 at n=1000) | Supported | MC-MED prevalence 0.82%; 30 draws sharing a dev pool | MET E |
| P11 | In the forward experiment, adding an admission head raised admission AUROC (0.702 to 0.756) without improving triage macro-F1 (-0.004 to -0.010) or acuity ranking (c-index 0.744 to 0.734) | Supported with limitations | forward only; one outcome (admission) that reflects capacity and policy; one hospital pair | MET D |
| P12 | OALD (hospital-specific ordinal thresholds with an outcome head) did not outperform simpler recalibration in either direction | Supported | negative result; not a statement that no such model could work | MET D |
| P13 | The audit trail (72/72 metric sets and 72 re-inferences reproduce exactly; patient-grouped bootstrap verified) supports internal correctness of the age-free results | Supported | verifies computation, not clinical validity | `final_research_audit/01,02` |

## 2. Claims that must be avoided

| ID | Do not claim | Why |
|---|---|---|
| X1 | Novel algorithm, "proposed method", OALD as a contribution | Fails primary comparison in both directions; prior art for latent-ordinal, outcome-supervised and recalibrated triage |
| X2 | Novelty of safety-constrained calibration, conformal or risk-controlled triage, order-statistic rules | `triagesafe/crc.py`, CRC, LTT, Neyman-Pearson; Phase 6A NO-GO |
| X3 | Pristine, sealed, independent or confirmatory external validation | Every cohort exposed; MIMIC test scored by at least 14 models; reverse was replication-with-disclosure |
| X4 | Clinical safety, a "safe" threshold, a justified recall floor, guarantee of high-acuity sensitivity | No justified R_min; ESI is a nurse label; satisfaction of empirical constraints 16%-61% at n>=1000 in reverse |
| X5 | Deployment readiness or use as a triage filter | Critical recall 0.05-0.09 externally; under-triage about 0.65-0.77 at argmax; best recalibrated rule still 0.38-0.46 severe UT |
| X6 | Generalisation to other hospitals or "robustness" | Two US academic hospitals; no third cohort |
| X7 | Multilingual, Hindi, Hinglish or India-relevant performance | English only; no real Hindi/Hinglish patient data; original brief untested |
| X8 | The gate, missingness-aware gating, or multi-task learning improves urgency prediction | Not demonstrated; +0.001 [-0.009, 0.012] for multi-task |
| X9 | A mechanism for the external drop (prior shift, label practice, vocabulary) | Cause unidentified; prior reweighting explains about 0.02 |
| X10 | "No prior work" or "first to" statements; "systematic review" | Search was screening-grade; CRS-Triage uses both datasets; several references unverified |
| X11 | -0.110 as the OALD deficit | Overstated by unlabeled-pool asymmetry and a comparator picked on confirm; use -0.083 (equalised) and +0.081 (reverse) |
| X12 | Age removal changes macro-F1 "at most 0.01" | Audit: up to 0.02 for text-containing models (-0.015, -0.018 exclude zero), 0.045 for vitals-only |
| X13 | "Narrow CIs show certainty" for MIMIC results | Seed sd (0.004-0.015) and encoder-retraining variance are outside those CIs |
| X14 | Numbers from `docs/PAPER_RESULTS_DRAFT.md`, `.planning/PROJECT.md` "publication-ready", DGX specialist accuracy | Superseded draft with simulated placeholder numbers; unverifiable history |
| X15 | Pooling TriageSafe 5-class or ESI 1-2 "critical" numbers with the four-class study | Different target, exposed test partition, different manuscript |
| X16 | Specialist/department recommendation performance as externally valid | Admitted-only labels; selection bias; no external evaluation |
| X17 | Use of unverified references as established prior art (TIER-MoE, Scite lead, withdrawn medRxiv, MICCAI 0666 content as stated in `07`) | Register |

## 3. Mandatory limitation statements (draft wording; adjust numbers only from the MET)

1. **Two-hospital evidence.** "We evaluate two US academic emergency departments (MC-MED, Stanford; MIMIC-IV-ED, BIDMC). This is not broad multi-hospital validation, and the findings may not hold at other sites, countries, or time periods."
2. **Population, workflow and data differences.** "The cohorts differ in the share of ESI 1-2 (24% vs 39%), Critical prevalence (0.8% vs 5.7%), EMS arrival (20% vs 36%), complaint vocabulary (only 20.5% of MIMIC complaint strings appear in MC-MED training), vital-sign missingness and cleaning, and admission definitions. These differences are confounded with 'hospital' in every comparison."
3. **Target datasets influenced research decisions.** "Both cohorts were used earlier in this project to develop and select methods and to audit the work. Development partitions (target-dev) and evaluation partitions (target-confirm) were separated by patient, but neither is a pristine cohort."
4. **No pristine confirmation.** "No partition is described as an untouched or confirmatory external test. The MIMIC-IV-ED test partition, scored by at least 14 models in earlier work, was not used here and is not pristine. The reverse-direction experiment is a protocol-frozen replication of a pattern first observed in the forward direction."
5. **Calibration results are exploratory.** "Adaptation results depend on class counts from small labelled target samples, were obtained on development partitions, and carry no multiplicity control beyond a single preregistered reverse-direction hypothesis. Confidence intervals resample target patients conditional on trained encoders and do not include encoder-retraining variance."
6. **Critical cases are scarce.** "In MC-MED, a calibration sample of 100 stays contains on average one ESI-1 case (37% contain none) and 1,000 stays contain about nine; any Critical-specific estimate or constraint at these sizes is unsupported."
7. **ESI labels are imperfect.** "ESI is assigned by triage nurses; inter-rater and cross-site variability is documented. 'Under-triage' in this paper means disagreement with a recorded triage label, not a missed deterioration. Our 'severe under-triage' (a true ESI 1-2 stay predicted ESI 3-5) is a project-specific definition equal to 1 minus High+Critical recall; it was not validated against a clinical definition."
8. **Admission and other outcomes reflect decisions and resources.** "Admission depends on bed capacity, local policy and observation-unit practice; MC-MED counts observation as admission and the MIMIC definition is unverified. ICU and mortality were not harmonised. Outcome supervision therefore anchors the model to resource use, not severity."
9. **No prospective clinical validation.** "All evaluation is retrospective on registry data. No clinician, workflow or patient-outcome study was performed."
10. **Not approved or ready for clinical deployment.** "This work is research only. The models are not approved for, and must not be used for, clinical triage or to rule out critical patients."

Further limitations to state: frozen multilingual MiniLM embeddings (not fine-tuned), English text only; age-free models, with-age and age-free checkpoints differ; 3 seeds (fusion comparison), 10 seeds (forward OALD), 6 seeds (reverse); the winning rule needs target-sample class counts; ranking-vs-threshold decomposition uses labels; no hospital-level or subgroup (age, sex, race) fairness analysis; temperature units and vital cleaning not at parity; patient-visit weighting differences between calibration (one stay per patient) and evaluation (all stays).

## 4. Integrity and reproducibility register
| Item | State | Action before submission |
|---|---|---|
| Nothing committed or pushed; `data/`, `results/`, `experiments/` untracked or git-ignored | open | Decide an archive or commit policy with the author; credentialed data must not be committed |
| Phase 6A script and JSON outside the repo | open | Copy into `experiments/` (authorization needed) |
| Forward OALD code and 5C frozen code hashed | partly done | Record hashes in the manuscript supplement |
| Stale "sealed MIMIC test" wording in docs and memory | open | Correct (listed in exposure audit section 7 item 6) |
| 5C table header "10 seeds" | open | Fix on authorization |
| Human-subject/data-use compliance (PhysioNet DUA) | n/a here | Confirm figures contain aggregates only; no row-level data in supplements |
| Literature | open | `PRIOR_ART_VERIFICATION_REGISTER.md` section 5 |
