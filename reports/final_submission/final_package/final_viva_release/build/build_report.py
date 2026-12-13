"""Build MediTriageAI_Complete_Research_Report.docx from verified project artifacts.
Run from the repo root:  python reports/final_submission/final_package/final_viva_release/build/build_report.py
All tables that quote metrics read the original result files; appendices read the three index CSVs.
"""
import json, os, sys
import pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from docx_lib import Doc
from docx.shared import Pt, Cm

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 5))
REL = os.path.join(ROOT, "reports", "final_submission", "final_package", "final_viva_release")
FIG = os.path.join(REL, "figures")
def F(n):
    p = os.path.join(FIG, n)
    return p if os.path.exists(p) else os.path.join(REL, "diagrams", n)   # draw.io-derived PNGs
def J(p):
    with open(os.path.join(ROOT, p), encoding="utf-8") as f: return json.load(f)

hxe, hxd = J("results/xlmr_base_hx_urgency/metrics_eval.json"), J("results/xlmr_base_hx_urgency/metrics_dev.json")
mm = J("archive/old_workspace/results/mm/summary.json"); ag = J("archive/old_workspace/reports/transfer_mimic/agefree_v1/summary_agefree.json")
exp = pd.read_csv(os.path.join(ROOT, "EXPERIMENT_INDEX.csv")).fillna(""); ck = pd.read_csv(os.path.join(ROOT, "CHECKPOINT_MANIFEST.csv")).fillna(""); lit = pd.read_csv(os.path.join(ROOT, "LITERATURE_INDEX.csv")).fillna("")
ARCH = ["text_mt", "struct_mt", "concat_mt", "gated_plain_mt", "gated_ind_mt", "gated_aug_noind_mt", "concat_ind_aug_mt", "proposed_mt"]
DESC = {"text_mt": "text only", "struct_mt": "vitals only", "concat_mt": "concatenation", "gated_plain_mt": "gated", "gated_ind_mt": "gated + missingness indicators",
        "gated_aug_noind_mt": "gated + mask augmentation", "concat_ind_aug_mt": "concat + indicators + augmentation", "proposed_mt": "proposed (gated + indicators + augmentation)"}
def pm(v, d=3): return f"{v[0]:.{d}f} ± {v[1]:.{d}f}"

D = Doc()
# ------------------------------------------------------------------ title page
D.p("", size=60)
D.p("MediTriageAI", size=34, align="c").runs[0].bold = True
D.p("Complete Research, Experimental Evaluation and System Development Report", size=18, align="c")
D.p("", size=12)
D.p("A six-month programme (July to December 2026) across four separate research streams: original model zoo, E-PATH-CO-REASON with AMCO, the MEDiTRIAGEAI-HX multilingual urgency set, and TriageSafe", size=11.5, align="c", italic=True)
D.p("", size=24)
D.p("Rohan Bhutani", size=14, align="c").runs[0].bold = True
D.p("B.Tech Computer Science and Engineering, Graphic Era", size=11, align="c")
D.p("Final submission and viva: 14 December 2026", size=11, align="c")
D.p("Repository: github.com/ROHAN-BHUTANI/MediTriageAI (branch training-pipeline)", size=10, align="c")
D.p("", size=24)
D.callout("Read this first.", "This is a research report on prototypes and experiments. Nothing here is clinically validated, clinically safe or ready for deployment. "
          "Several experiments gave negative or invalid results and are reported as such. The four streams are separate studies; they are not one trained model, and their metrics are never combined.", fill="FBE9E5")
D.p("Education and research use only. Not a medical device. Do not enter real patient information into the prototype.", size=9, align="c", italic=True)

D.d.add_page_break(); D.p("Contents", size=18).runs[0].bold = True
D.toc()

# ------------------------------------------------------------------ 1 abstract
D.h1("1. Abstract")
D.p("MediTriageAI investigates whether multilingual and multimodal machine-learning models can support urgency triage, and how reliably such claims can be evaluated. "
    "Over six months the work developed in four streams. Stream A built a model zoo on an MTSamples-derived 13-department by 5-severity dataset; an audit found that early runs used tiny random stand-ins or a slicing bug, that severity labels were regex-derived, and that the multilingual augmentation had never executed. "
    "Stream B designed E-PATH-CO-REASON, a reasoning-path architecture with an adaptive loss-balancing module (AMCO); it is fully implemented in code but was trained only at smoke scale, and a claimed large run has no recoverable artifacts. "
    "Stream C created MEDiTRIAGEAI-HX, a synthetic, AI-authored, four-language urgency dataset (English, Hindi, Romanized Hindi, Hinglish; 367 scenarios, 86 concept families, 4,892 documents) and compared a word TF-IDF baseline (macro-F1 dev 0.489 / eval 0.537) with one fine-tuned XLM-R base run (dev 0.525 / eval 0.625, 95% interval 0.508 to 0.706); both under-triage urgent cases (21.5% and 30.0% of urgent documents on dev and eval for XLM-R). "
    "Stream D, the main experimental contribution, studied triage on real emergency-department records (MIMIC-IV-ED, MC-MED, NHAMCS, Yale): an audited LightGBM and conformal-style rule (ALC-FS) for controlling critical under-triage, and an eight-architecture, three-seed multimodal study with 48 checkpoints whose 72 metric sets were independently recomputed. "
    "Its central finding is negative: when transferred to an external hospital with age removed, critical recall falls to 0.05 to 0.09 and under-triage is 0.65 to 0.77, and a gated fusion was not shown to beat plain concatenation.")
D.p("The contribution is therefore an honest evaluation framework and a set of audited negative and positive results, not a deployable triage tool.", italic=True)

# ------------------------------------------------------------------ 2 intro
D.h1("2. Introduction, objectives and research questions")
D.h2("2.1 Motivation")
D.p("Emergency triage assigns urgency before a full assessment. Errors are asymmetric: under-triage (rating a critical patient as less urgent) is more harmful than over-triage. Many Indian patients describe symptoms in Hindi, Romanized Hindi or mixed Hindi-English, while most public triage data are English. This project asked how far multilingual language models and structured vitals can go on this problem, and how an evaluator can tell a trustworthy result from a convenient one.")
D.h2("2.2 Objectives")
D.bullets(["Build and document baselines and transformer models for multilingual triage text, and record what worked and what did not.",
           "Specify a reasoning-path architecture (E-PATH-CO-REASON) with adaptive multi-task optimization (AMCO) and report honestly how far it was implemented and trained.",
           "Construct a controlled multilingual urgency dataset with family-level splits, audit its shortcuts, and fine-tune a multilingual encoder on it.",
           "Evaluate text, vitals and fused models on real ED data with external validation, and study statistical control of critical under-triage.",
           "Deliver a working research demonstration that exposes the real evidence and its limits."])
D.h2("2.3 Research questions")
D.table(["ID", "Question", "Stream", "Answered by"], [
    ["RQ1", "Do multilingual transformers beat classical baselines on the MTSamples-derived task, and are the comparisons valid?", "A", "Section 5"],
    ["RQ2", "Can a reasoning-path architecture with adaptive loss balancing be trained and shown to help?", "B", "Section 6"],
    ["RQ3", "On a controlled synthetic multilingual set, does a fine-tuned encoder beat TF-IDF, and what errors remain?", "C", "Section 7"],
    ["RQ4", "Does multimodal fusion help on real ED data, does it transfer, and can critical under-triage be controlled statistically?", "D", "Section 8"]],
    widths=[1.3, 9.5, 1.5, 3.5], caption="Research questions and where they are answered.")
D.h2("2.4 Scope and what this report does not claim")
D.bullets(["No clinical validity, clinical safety, generalisability or deployment readiness is claimed for any model.",
           "The four streams are separate. Metrics from one stream are never used for another, and the streams do not form one trained model.",
           "The optional external AI-assistant step (Gemini second opinion) was run once on 13 Dec 2026 with a synthetic sentence and returned an answer (reported by the author); its accuracy has not been evaluated.",
           "No native-speaker or clinician review of the synthetic Hindi, Romanized Hindi or Hinglish text was done.",
           "Restricted patient-level data (MIMIC-IV-ED, MC-MED) and third-party dataset text are not included in this report or the public repository."])

# ------------------------------------------------------------------ 3 methodology overview
D.h1("3. Programme overview and evidence method")
D.fig(F("RESEARCH_ROADMAP.png"), "Dated milestones of the six-month programme (only dated events recorded in the evidence index are shown).", 16, "EXPERIMENT_INDEX.csv, CHECKPOINT_MANIFEST.csv")
D.fig(F("FOUR_STREAMS_OVERVIEW.png"), "The four research streams and their evidence status (draw.io source: diagrams/FOUR_STREAMS_OVERVIEW.drawio).", 13)
D.h2("3.1 How every number in this report was verified")
D.bullets([("Experiment index.", "Each metric is taken from EXPERIMENT_INDEX.csv, which records the experiment, configuration, result, checkpoint, evaluation status, evidence path and caveat (45 rows)."),
           ("Result files.", "Stream C and D tables and all charts are read directly from the original result files (metrics_dev.json, metrics_eval.json, train_log.json, summary.json, summary_agefree.json, ablation_results.csv). The figure script asserts that the plotted values equal the indexed values."),
           ("Checkpoints.", "Statements about checkpoints come from CHECKPOINT_MANIFEST.csv (58 rows with paths, sizes and SHA-256). For Stream D, all 48 of 48 checkpoint hashes match the independent audit file."),
           ("Literature.", "References are grouped by verification level taken from LITERATURE_INDEX.csv (Section 10)."),
           ("Status of manuscripts.", "Manuscript status follows RESEARCH_ARCHIVE_INDEX.md and CLAUDE.md.")])
D.h2("3.2 Evidence levels used throughout")
D.table(["Term", "Meaning in this report"], [
    ["Implemented", "Code exists and unit tests pass. This is not training evidence."],
    ["Trained", "A training run completed and left logs or a checkpoint."],
    ["Evaluated", "Metrics were computed on a held partition and stored in a result file."],
    ["Verified / recomputed", "An independent script reproduced the numbers from the checkpoints or predictions."],
    ["Claimed-only", "A claim exists in a document but the artifacts needed to confirm it are missing. Not reported as a result."],
    ["Invalid", "The run is documented but a recorded defect (random stand-in, slicing bug) makes it unusable as evidence."]],
    widths=[3.5, 12.5], caption="Evidence vocabulary.")

# ------------------------------------------------------------------ 4 datasets
D.h1("4. Datasets and data handling")
D.table(["Stream", "Data", "Size and structure", "Nature", "Handling"], [
    ["A", "MTSamples-derived dataset with templated Hinglish and regex-derived severity", "13 departments x 5 severity; test n=1,999 (07-25 run)", "Public transcription dataset, derived labels", "Derived copies kept local; removed from the public tree on 2026-12-13 (redistribution terms unverified)"],
    ["B", "Same MTSamples-derived data (smoke scale)", "800 rows, 25 steps; 114-row validation sets in ablation", "As above", "As above"],
    ["C", "MEDiTRIAGEAI-HX v1.0 to v1.2", "367 scenarios, 86 families, 4,892 documents, 4 language variants; train 2,532 / dev 956 / eval 1,404", "Synthetic, AI-authored, not clinician-labelled", "Public in the repository"],
    ["D1", "MIMIC-IV-ED train; MC-MED and NHAMCS external", "418,084 MIMIC stays; 105,834 MC-MED visits; 25,072 NHAMCS visits in 442 hospital-year clusters", "Real ED records (MIMIC and MC-MED credentialed; NHAMCS public-use)", "Credentialed data stay local; only aggregate results are public"],
    ["D1-Yale", "Yale ED, 3 sites", "560,486 visits", "Real ED records", "Aggregate results only"],
    ["D2", "MC-MED patient-grouped train/val/test, external MIMIC-IV-ED", "MC-MED test 15,967 visits (9,126 patients); MIMIC 355,363 stays (171,084 patients)", "Real ED records", "Credentialed; aggregates only"]],
    widths=[1.2, 3.8, 4.6, 3.2, 3.6], caption="Datasets by stream.", font=8.5)
D.p("The public repository holds the synthetic HX data, aggregate results, prediction tables with sample identifiers only, and documents. The seven v62 replicate-level simulation arrays are tracked and were checked unchanged by SHA-256 during the data-safety remediation. Earlier public commits may still contain earlier versions of some removed files, because history was not rewritten.")

# ------------------------------------------------------------------ 5 Stream A
D.h1("5. Stream A: original model zoo")
D.h2("5.1 Objective and data")
D.p("Stream A set out to compare classical baselines and multilingual transformers (XLM-R, mBERT, DistilBERT multilingual and MuRIL) on a dual-head task: 13 medical departments and 5 severity levels, from an MTSamples-derived dataset extended with templated Hinglish text. Name traps matter here: the model labelled 'XLM-R large' is xlm-roberta-base (768 hidden, 12 layers) since commit 9b432c2, and the model labelled 'IndicBERT' is google/muril-base-cased since commit a7f632c.")
D.h2("5.2 Classical baselines")
D.p("Logistic regression, a linear SVM and a random forest on TF-IDF reached specialist macro-F1 of 10.40, 11.01 and 8.26 (percent) and severity macro-F1 of 63.18, 92.61 and 93.70 (experiment A01). The severity scores are inflated: severity labels are regex-derived and almost one class. A leakage audit (A07) found that 27% (random forest) and 28% (SVM) of the top-100 features overlap with the regex keywords that generated the severity labels.")
D.h2("5.3 Transformer runs, corrections and invalidated experiments")
D.table(["Exp.", "Run", "Result (from the index)", "Status"], [
    ["A02", "160 rows per split; mBERT / XLM-R stand-ins (random 2-layer, hidden 64), 2 epochs", "mBERT specialist acc 37.5, F1 13.64; full-test F1 0.62; XLM-R F1 0.30", "INVALID as pretrained-transformer evidence"],
    ["A03", "First 3,000 training rows, mBERT / DistilBERT / SVM", "2.81% specialist F1 for both transformers, SVM 4.82%; McNemar p=0.1931", "INVALIDATED: slicing bug (80.6% SURGERY, 8 empty classes)"],
    ["A04", "Stratified 3,000 rows (fix), mBERT vs matched SVM", "mBERT F1 3.68, SVM F1 17.84; McNemar 19.45, p=1.03e-5 (SVM wins)", "Completed, evaluated"],
    ["A05", "2026-07-25 run, test n=1,999: XLM-R base, mBERT, DistilBERT multilingual, MuRIL", "Specialist macro-F1 0.3054 / 0.2464 / 0.2549 / 0.1095; severity 0.8159 / 0.8393 / 0.8419 / 0.3117", "Evaluated; pretrained loading inferred, not logged; epochs and seed not stored; no paired statistics"],
    ["A06", "18 July run (up to 11,056 s)", "mBERT specialist F1 0.0225", "Superseded by 07-25 run; config not recorded"],
    ["A08", "181-200 'clinician' subset", "RF acc 0.445 F1 0.2968; mBERT acc 0.385 F1 0.1390", "Labels are regex output, not clinician labels"],
    ["A09", "XLM-R base dual head on MIMIC-IV-ED (1,000 train / 1,000 val, 1 epoch, seed 42, CPU)", "val macro-F1 0.1416, accuracy 0.548, S5 recall 0.0, ECE 0.1584", "Evaluated; collapsed to S3"],
    ["A10", "Forensic audit of the 10.23M-row processed dataset", "99.63% English; Devanagari 0 rows; multilingual augmentation never executed (Stage 5 no-op)", "Completed audit"]],
    widths=[1.1, 5.0, 6.3, 3.6], caption="Stream A experiments, corrected status.", font=8.5)
D.fig(F("a_zoo.png"), "Specialist and severity macro-F1 of the four zoo models in the 2026-07-25 run. Severity is scored against regex-derived labels and is not a clinical measure.", 13.5, "archive/origin_main/results/*/metrics.json via EXPERIMENT_INDEX A05")
D.fig(F("a_corrections.png"), "Corrected versus invalidated runs (specialist macro-F1, percent). The headline from the buggy A03 run is wrong; the corrected A04 run shows the classical SVM ahead of mBERT.", 13.5, "EXPERIMENT_INDEX A02, A03, A04")
D.h2("5.4 Findings and limitations")
D.bullets(["The valid evidence is modest: transformer specialist macro-F1 of 0.11 to 0.31 on 13 departments, with no paired statistics for the 07-25 run.",
           "The original multilingual objective was not met: the forensic audit showed the dataset was 99.63% English and that the augmentation stage never ran. Hinglish performance in this stream cannot be claimed.",
           "Severity results should not be quoted as clinical performance because the labels are rule-derived.",
           "Of the trained zoo checkpoints, only an untrained step-0 export of the XLM-R model is on disk. The mBERT, DistilBERT and MuRIL checkpoints were not found anywhere on disk.",
           "A 'clinician' subset that used regex output as labels was identified and withdrawn from any clinical claim."])

# ------------------------------------------------------------------ 6 Stream B
D.h1("6. Stream B: E-PATH-CO-REASON and AMCO")
D.h2("6.1 Proposed architecture")
D.p("E-PATH-CO-REASON (Emergent Path Co-Reasoning) wraps an XLM-R base encoder with modules that mimic a staged clinical reading of a complaint. Module names and roles below are taken from the source docstrings in models/emergent_path_triage/.")
D.fig(F("EPATH_CO_REASON_ARCHITECTURE.png"), "E-PATH-CO-REASON architecture (Stream B). Implemented in code; trained only at smoke scale. (draw.io source: diagrams/EPATH_CO_REASON_ARCHITECTURE.drawio)", 13, "models/emergent_path_triage/")
D.table(["Module", "Role (from the code)"], [
    ["DCES, Dynamic Clinical Evidence Synthesizer", "Decomposes the complaint into four latent aspects (Symptom, Anatomical, Temporal, Systemic) using masked-mean pooling, per-aspect projection blocks and an attention-based fusion (ACES); a static fusion exists as the legacy option."],
    ["DCRR, Dynamic Clinical Reasoning Router", "Turns the four aspect projections into a differentiable, Gumbel-softmax-guided reasoning path."],
    ["CTB, Clinical Thought Block", "Parameter-isolated reasoning node: pre-norm feed-forward transformer block with residual connections."],
    ["Prediction heads", "Dual-task MLP heads producing specialist (13) and severity (5) logits."],
    ["DCP, Dynamic Consistency Projection", "Projects reasoning states and the two predictions into a shared urgency space as a regulariser."],
    ["DCCF, Clinical Confidence Framework", "Confidence estimators: identity, temperature scaling, vector scaling, simplified Dirichlet."],
    ["AMCO, Adaptive Multi-Task Clinical Optimization", "Loss balancing across tasks. Implemented: STATIC (fixed weights) and HOMOSCEDASTIC (uncertainty weighting, L = sum exp(-s_i) L_i + 0.5 s_i)."]],
    widths=[5.0, 11.0], caption="E-PATH-CO-REASON modules.", font=9)
D.h2("6.2 Implemented versus not implemented")
D.table(["Component", "Implemented", "Trained", "Evaluated", "Missing"], [
    ["E-PATH modules (DCES, DCRR, CTB, heads, DCP, DCCF)", "Yes", "Smoke scale only", "Smoke metrics, macro-F1 0.03 to 0.05", "Converged run, DGX artifacts"],
    ["AMCO STATIC, HOMOSCEDASTIC", "Yes", "Smoke scale only", "No effect measurable", "Post-fix ablation"],
    ["AMCO DWA, GRADNORM", "No", "No", "No", "Listed in config validation but not implemented; any other value silently falls back to STATIC (model.py:178-181)"]],
    widths=[5.0, 2.0, 2.6, 3.4, 3.0], caption="Implementation status of Stream B.", font=8.5)
D.h2("6.3 Experiments")
D.table(["Exp.", "Run", "Result", "Status"], [
    ["B01", "MTSamples-derived, test n=802, smoke scale, 210 s", "specialist macro-F1 0.0269, severity 0.1966 (collapsed to S4)", "Evaluated, smoke scale"],
    ["B02", "800 rows, 1 epoch, 25 steps, batch 32, max_len 64", "specialist 0.0454, severity 0.0031", "Evaluated, smoke scale; checkpoint exists (SHA-256 b9cb2946...)"],
    ["B03", "200 samples, 3 epochs, seed 1337", "val specialist acc 0.15, severity acc 0.0, routing entropy 0.0", "Collapsed"],
    ["B04", "6 architecture arms x 5 seeds (30 runs), about 114 validation rows", "specialist val-acc means 0.380 / 0.376 / 0.376 / 0.373 / 0.346 / 0.332", "Completed; AMCO arm ran as STATIC; not a reliable comparison"],
    ["B05", "Colab T4 smoke, 3 epochs, 70 s per epoch", "val specialist acc 44.7 / 46.1 / 45.6 %, severity acc 78.7 / 80.3 / 84.7 %", "Smoke completed; full campaign cells have no output"],
    ["B06", "DGX, 10.23M raw rows, 10 epochs claimed", "claimed test specialist F1 0.8139, severity 0.8831", "CLAIMED-ONLY: best_model.pt and logs not on disk; the forensic report marks it unresolved"]],
    widths=[1.1, 5.0, 6.3, 3.6], caption="Stream B experiments.", font=8.5)
D.fig(F("b_ablation.png"), "Six-arm ablation (30 runs). Differences are within seed variation on a 114-row validation set, and the AMCO arm ran as STATIC.", 13.5, "archive/origin_main/analysis/results/ablation_summary/ablation_results.csv")
D.callout("Implementation is not successful training.", "The B06 figures (specialist F1 0.8139) must not be quoted as results. The corresponding DGX checkpoint and logs are not available, the forensic report itself flags them unresolved, and the dataset behind the run was later found to be 99.63% English.")
D.h2("6.4 Findings")
D.bullets(["The architecture is complete and tested at the unit level, but no experiment shows that its modules help.",
           "Smoke-scale models collapse to one or two classes, which is expected at 25 steps and says nothing about the design.",
           "No post-fix ablation was run, so AMCO and DCCF effects are untested. DWA and GRADNORM do not exist in the code.",
           "Missing DGX evidence is the single largest gap in this stream."])

# ------------------------------------------------------------------ 7 Stream C
D.h1("7. Stream C: MEDiTRIAGEAI-HX")
D.h2("7.1 Dataset construction and versions")
D.p("HX is a synthetic urgency dataset built to test multilingual triage text under controlled conditions. It contains no real patient text and is authored by an AI model, not by clinicians. Scenarios are generated by a seeded generator (seed 20261211) from an authored lexicon of fictional complaints; labels are assigned from a frozen specification before wording, and the same specification is rendered in four languages: English, Hindi (Devanagari), Romanized Hindi and Hinglish. Romanized text receives random spelling variants.")
D.table(["Version", "File", "Content", "Status"], [
    ["v1.0", "pilot_v1.jsonl", "367 scenarios, 86 concept families, 4 variants each (1,468 texts)", "Frozen, hash-checked"],
    ["v1.1", "pilot_v1_1_revised.jsonl", "+ one independently authored phrasing per family and language; age attribute; review fields", "Frozen"],
    ["v1.2", "pilot_v1_2_style_balanced.jsonl", "+ style counterfactuals and label-neutral surface variants (4,892 documents in v1.2, per the project data summary)", "Used for baselines and XLM-R; all partitions exposed"],
    ["S2", "splits_S2_family_map.json", "Family-level split: 45 / 16 / 25 families (train / dev / eval)", "No sealed test set"]],
    widths=[1.6, 4.4, 7.4, 2.6], caption="HX versions and split.", font=8.5)
D.p("Urgency classes are U1 to U5, INSUFF (insufficient information) and OOS (out of scope). Scenario counts per class are U1 40, U2 76, U3 88, U4 71, U5 60, INSUFF 24, OOS 8. Specialist labels cover 13 groups, but reliable 13-class evaluation is infeasible: some specialists have only 4 to 5 families, and the Wilson 95% half-width at recall 0.8 is 0.29 at five families.")
D.h2("7.2 Scenario and family-level splitting")
D.bullets(["The first split (S1) stratified by urgency only. It left 7 of 13 specialists without a test family and had one U1 family in each of test and challenge.",
           "S2 is a family-level split chosen by a seeded search over related-family clusters to maximise specialist and urgency coverage in eval. Zero clusters span partitions, and a TF-IDF near-duplicate check found no pair at or above cosine 0.5 (maximum 0.271).",
           "All language variants and paraphrases inherit their family's partition (checked in tests/test_hx_gate4b.py).",
           "Dev has no INSUFF or OOS family. Every partition, including S2 eval, was inspected during dataset review and is exposed; results are development diagnostics, not sealed-test estimates."])
D.h2("7.3 Shortcut and counterfactual audits")
D.p("Leave-family-out classifiers on train and dev only measured how much urgency could be predicted without reading the clinical content. Bag-of-words English macro-F1 fell from 0.515 (v1.0) to 0.433 (v1.1) and 0.366 (v1.2), and a structure-only classifier from 0.404 to 0.315 and 0.359, against a label-permuted control of 0.13 to 0.175. Observer or third-person wording marked U1 in 85% of v1.0 documents, a shortcut reduced by pooling counterfactuals; the person-style association (Cramér's V) fell from 0.607 to 0.550 to 0.177. Structural cues such as length, negation, time words and final punctuation still associate with class (V 0.24 to 0.53).")
D.p("The style counterfactuals are a negative result when used alone: they are reverse-confounded (U1 0% observer, U2 to U5 95 to 100%), are reused across all scenarios of a family, and add 86 distinct texts per language rather than new concepts. Structure-only macro-F1 rose from 0.315 to 0.359 after adding them.")
D.h2("7.4 Baselines and XLM-R fine-tuning")
D.table(["Setting", "Value"], [
    ["Model", "xlm-roberta-base, sequence classification head, 7 classes, original vocabulary (no injected tokens)"],
    ["Training", "CPU, 3 epochs, learning rate 2e-5, batch 16, max length 64, weighted cross-entropy (balanced), word embeddings frozen"],
    ["Parameters", "85,650,439 trainable of 278,049,031"],
    ["Seed and runs", "Single run; config.json seed 20261214. Epoch 3 selected on dev"],
    ["Training data", "2,532 documents (U1 272, U2 488, U3 548, U4 528, U5 480, INSUFF 160, OOS 56); 0 truncated"],
    ["Time", "about 36 minutes (train_log.json: 597 s, 1,383 s, 2,184 s cumulative)"],
    ["Checkpoint", "results/xlmr_base_hx_urgency/best_checkpoint.pt, 1,112,263,112 bytes, SHA-256 be8086677b83c02a35fe0f7b649bef3ee81e39bc68892d2bfe851c5308246372 (git-ignored; present in both local workspaces and hash-verified)"]],
    widths=[3.2, 12.8], caption="XLM-R fine-tuning configuration (config.json, manifest.json).", font=9)
D.fig(F("HX_DATASET_AND_SPLIT_PIPELINE.png"), "Stream C dataset and split pipeline (draw.io source: diagrams/HX_DATASET_AND_SPLIT_PIPELINE.drawio).", 13)
D.fig(F("c_training_curve.png"), "Dev macro-F1 and accuracy over the three epochs.", 10.5, "results/xlmr_base_hx_urgency/train_log.json")
D.h2("7.5 Results")
X, T = hxe["xlmr_base_finetuned"], hxe["tfidf_word"]; Xd, Td = hxd["xlmr_base_finetuned"], hxd["tfidf_word"]
D.table(["Model", "dev macro-F1", "eval macro-F1", "eval 95% CI (family bootstrap)", "eval accuracy", "under-triage dev / eval"], [
    ["Word TF-IDF + logistic regression", f"{Td['macro_f1_present_classes']:.3f}", f"{T['macro_f1_present_classes']:.3f}", f"{T['macro_f1_ci95_family_bootstrap'][0]:.3f} to {T['macro_f1_ci95_family_bootstrap'][1]:.3f}", f"{T['accuracy']:.3f}", f"{Td['under_triage']['under_triage_any']*100:.1f}% / {T['under_triage']['under_triage_any']*100:.1f}%"],
    ["XLM-R base, fine-tuned", f"{Xd['macro_f1_present_classes']:.3f}", f"{X['macro_f1_present_classes']:.3f}", f"{X['macro_f1_ci95_family_bootstrap'][0]:.3f} to {X['macro_f1_ci95_family_bootstrap'][1]:.3f}", f"{X['accuracy']:.3f}", f"{Xd['under_triage']['under_triage_any']*100:.1f}% / {X['under_triage']['under_triage_any']*100:.1f}%"]],
    widths=[4.2, 2.0, 2.2, 3.4, 1.9, 2.5], caption="Stream C headline results (dev n=956, eval n=1,404; macro-F1 over present classes).", font=9)
D.p("The two models' eval intervals overlap (0.415 to 0.609 for TF-IDF, 0.508 to 0.706 for XLM-R), so the data do not show that XLM-R is better. The result is a single seed on exposed partitions of a synthetic set. On the U1 to U5 rows only, eval macro-F1 is 0.572 (XLM-R) and 0.521 (TF-IDF).")
D.fig(F("c_baseline_vs_xlmr.png"), "Macro-F1 of the baseline and XLM-R on dev and eval; the vertical bar is the XLM-R eval 95% family-bootstrap interval.", 10.5, "metrics_dev.json, metrics_eval.json")
D.fig(F("c_confusion_eval.png"), "XLM-R confusion matrix on the S2 eval partition.", 11, "metrics_eval.json")
D.table(["Class", "Support", "Precision", "Recall"], [[k, v["support"], f"{v['precision']:.3f}", f"{v['recall']:.3f}"] for k, v in X["per_class"].items()],
        widths=[3, 3, 3, 3], caption="XLM-R per-class results on eval.", font=9)
D.fig(F("c_by_language.png"), "Eval macro-F1 by language variant (351 documents each).", 11, "metrics_eval.json")
D.h2("7.6 Error analysis and the under-triage limitation")
D.bullets([("Definition.", "Urgent means true U1 or U2. 'Any' under-triage means predicted U3 to U5; 'severe' means predicted U4 or U5. Document-level; only 2 to 7 families stand behind each urgent class. This is a project definition, not a clinician-validated one."),
           ("Size of the problem.", f"XLM-R under-triages {X['under_triage']['under_triage_any']*100:.1f}% of the 440 urgent eval documents ({X['under_triage']['under_triage_severe']*100:.1f}% severely); TF-IDF {T['under_triage']['under_triage_any']*100:.1f}% ({T['under_triage']['under_triage_severe']*100:.1f}%). Neither model is a safe triage component."),
           ("INSUFF handling.", "66 of 160 INSUFF eval documents were predicted U1, so INSUFF recall is only 0.50 although precision is 0.964. The error is on the cautious side for urgency but wrong for information handling."),
           ("Middle classes.", "U1 versus U2 and U2 versus U3 account for most remaining errors; U3 recall is 0.373."),
           ("Language.", "Romanized Hindi is the weakest variant for XLM-R (0.549); the language gaps are small and based on 351 documents per variant.")])
D.fig(F("c_under_triage.png"), "Share of truly urgent (U1/U2) documents predicted less urgent.", 10, "metrics_dev.json, metrics_eval.json")
D.h2("7.7 Embedding and vocabulary experiments")
D.p("A separate, earlier experiment injected 39 new vocabulary tokens into a legacy XLM-R-base model (7 anchored to existing words, 32 unanchored). The workbench's embedding laboratory reads a real export of 48 embedding rows from the untrained step-0 checkpoint (SHA-256 4479b86d...). The index records that the 32 unanchored tokens hold only 26 distinct vectors; recomputing the cosine structure over all 39 injected tokens in the export gives 31 distinct vectors. These rows are initialisation, not trained representations, and they belong to the legacy checkpoint only.")
D.fig(F("c_embedding_custom_tokens.png"), "Cosine similarity among the injected tokens in the legacy step-0 export (untrained).", 9, "reports/final_submission/workbench/legacy_step0_embedding_rows.npz")
D.callout("Do not mix.", "The fine-tuned HX model above uses the original XLM-R vocabulary and frozen word embeddings, with no token injection. Vocabulary injection and these embedding rows belong to the legacy step-0 model and say nothing about the trained HX model.", fill="E8F4F2")
D.h2("7.8 Working research demonstration")
D.p("The Streamlit research workbench (prototype/app.py) is organised in nine sections: A overview, B dataset explorer, C baseline experiments, D XLM-R experiment lab, E embedding laboratory, F architecture and pipeline, G live research demo, H error analysis and safety, I evidence library. It loads the TF-IDF model and, only if the file exists and its SHA-256 matches the manifest, the fine-tuned XLM-R checkpoint; otherwise it reports 'not available' rather than inventing output. A hand-written keyword screen raises a red-flag emergency banner independently of the model; it is not machine learning and has no measured sensitivity or specificity. An offline TF-IDF explainer and template-based explanations (English, Hindi, Hinglish) accompany predictions. An optional external AI step requires an API key and explicit consent and has not been tested with a live key. At the time of this report, the demo and safety test subset gave 94 passed and 7 skipped (checkpoint-dependent legacy tests).")

# ------------------------------------------------------------------ 8 Stream D
D.h1("8. Stream D: TriageSafe (main experimental contribution)")
D.h2("8.1 Data and design")
D.p("Stream D uses real ED records. MIMIC-IV-ED and MC-MED are credentialed PhysioNet resources and remain local; NHAMCS is public-use survey data; the Yale ED data (three sites, 560,486 visits) was used for a replication protocol. The input available at triage is a chief-complaint embedding (frozen multilingual MiniLM-L12, 384 dimensions), six triage vitals, sex and arrival mode. Age was removed in the age-free models. The urgency label is the Emergency Severity Index (ESI) assigned by triage staff, so a model partly learns the nurses' rule; agreement would not prove clinical benefit.")
D.h2("8.2 TriageSafe and ALC-FS (D1)")
D.p("D1 trained a LightGBM model on MiniLM text embeddings plus vitals (with retrieval features) on MIMIC-IV-ED and tested it externally. The best text-plus-vitals model had critical AUROC 0.873 on MIMIC test, 0.782 on MC-MED and 0.749 on NHAMCS, and 47 reported numbers were independently recomputed. The ALC-FS rule (order-statistic and Clopper-Pearson, alpha 0.05, delta 0.10, minimum 45 critical calibration visits) aims to control critical under-triage with high probability. It is an applied statistical study and makes no novelty claim; Wilks (1941), Clopper and Pearson (1934), Vovk (2013) and Learn-then-Test are close prior work.")
D.fig(F("d1_auroc.png"), "Critical AUROC of the D1 text-plus-vitals model across datasets.", 9.5, "EXPERIMENT_INDEX D01; results/triagesafe/SUMMARY_final.md")
D.table(["Check", "Result"], [
    ["MC-MED attainment of the guarantee", "0.96 (300 visits) falling to 0.92 (2,500 visits)"],
    ["NHAMCS hospital-year clusters", "0.91 falling to 0.84 to 0.86 against a 0.90 target: no guarantee under clustering"],
    ["v6.2 clustered extension (M1)", "0.93 for model C but 0.89 for model A; decision 'promising but insufficient evidence'; no manuscript"],
    ["Yale replication (protocol frozen 2026-12-09, 5 splits)", "Pre-set 0.88 criterion NOT met: site C (n=360) mean 0.851; cross-site range 0.637 to 0.996"],
    ["Yale site C diagnostic (post hoc, 15 splits)", "mean 0.881, sd 0.136, 2 of 15 below 0.80; not pre-registered"],
    ["5% threshold at MC-MED", "actually misses 0.063 of critical cases"]],
    widths=[6, 10], caption="ALC-FS and replication results (EXPERIMENT_INDEX D02 to D05).", font=9)
D.fig(F("d1_alcfs.png"), "Attainment against the 0.90 target in MC-MED and under NHAMCS clustering (values from the index).", 10, "EXPERIMENT_INDEX D02")
D.h2("8.3 The eight-architecture multimodal study (D2)")
D.p("D2 compared eight architectures on MC-MED (patient-grouped train, validation and test splits) and then transferred them to MIMIC-IV-ED with age removed. Each architecture ran with three seeds (AdamW 2e-3, 30 epochs, patience 5), giving 24 original and 24 age-free checkpoints: 48 in total.")
D.fig(F("TRIAGESAFE_D2_FUSION_ARCHITECTURE.png"), "D2 fusion architecture family (draw.io source: diagrams/TRIAGESAFE_D2_FUSION_ARCHITECTURE.drawio).", 13)
D.fig(F("TRIAGESAFE_EVALUATION_AND_AUDIT_PIPELINE.png"), "TriageSafe evaluation and audit pipeline (draw.io source: diagrams/TRIAGESAFE_EVALUATION_AND_AUDIT_PIPELINE.drawio).", 13)
rows = []
for k in ARCH:
    m = mm["models"][k]
    rows.append([DESC[k], pm(m["urg_macro_f1"]), pm(m["critical_recall"]), pm(m["under_triage"]), pm(m["highcrit_auroc"])])
D.table(["Architecture", "urgency macro-F1", "critical recall", "under-triage", "high-critical AUROC"], rows, widths=[6.0, 2.8, 2.8, 2.6, 2.6],
        caption="MC-MED test, with age (mean ± sd over 3 seeds; source: results/mm/summary.json).", font=8.5)
D.fig(F("d_arch_mcmed.png"), "Urgency macro-F1 and critical recall of the eight architectures on the MC-MED test set.", 16, "archive/old_workspace/results/mm/summary.json")
D.h2("8.4 External validation and the under-triage problem")
rows = []
for k in ARCH:
    a = ag["archs"][k]
    rows.append([DESC[k], pm(a["af_mcmed"]["macro_f1"]), pm(a["af_mcmed"]["crit_recall"]), pm(a["af_mimic"]["macro_f1"]), pm(a["af_mimic"]["crit_recall"]), pm(a["af_mimic"]["under_triage"])])
D.table(["Architecture", "MC-MED macro-F1", "MC-MED crit. recall", "MIMIC macro-F1", "MIMIC crit. recall", "MIMIC under-triage"], rows,
        widths=[4.4, 2.3, 2.3, 2.3, 2.3, 2.4], caption="Age-free models on MC-MED test and external MIMIC-IV-ED (mean ± sd over 3 seeds; summary_agefree.json).", font=8)
D.fig(F("d_external_undertriage.png"), "Critical recall (left) and external under-triage rate (right) for the age-free models.", 16, "archive/old_workspace/reports/transfer_mimic/agefree_v1/summary_agefree.json")
D.callout("The external under-triage problem.", "On external MIMIC-IV-ED, the age-free models recover only 5% to 9% of critical cases at argmax (MC-MED: 14% to 44%), and 65% to 77% of critical cases are under-triaged. Macro-F1 drops by 0.09 to 0.19. Prevalence reweighting recovers only about 0.02 of a 0.14 to 0.19 drop, so prior shift is not the main explanation and the cause is unidentified. These models must not be described as clinically safe, and no deployment claim can rest on them.", fill="FBE9E5")
D.h2("8.5 Independent audit of the 48 checkpoints")
D.bullets(["All 24 original and 24 age-free checkpoints were re-inferred. The largest absolute probability difference was 1.8e-7 and there were 0 argmax disagreements; 48 of 48 checkpoint hash prefixes match the audit file.",
           "72 metric sets were independently recomputed and reproduce exactly; the bootstrap is patient-level and correctly implemented. No leakage into inputs was found: no diagnosis, disposition or outcome field enters the model, and splits are patient-grouped with zero patient overlap.",
           "Verdict: PASS WITH LIMITATIONS (reports/final_research_audit/08_FINAL_RESEARCH_READINESS.md)."])
D.h2("8.6 Statistical findings")
pr = mm["paired_differences"]
sel = [("proposed_mt - concat_mt", "proposed minus concat"), ("proposed_mt - gated_plain_mt", "proposed minus gated"), ("proposed_mt - text_mt", "proposed minus text only"),
       ("concat_mt - text_mt", "concat minus text only"), ("concat_mt - struct_mt", "concat minus vitals only"), ("proposed_mt - concat_ind_aug_mt", "proposed minus concat+ind+aug")]
rows = []
for key, lab in sel:
    v = pr[key]
    rows.append([lab] + [f"{v[m][0]:+.3f} ({v[m][1]:+.3f}, {v[m][2]:+.3f})" for m in ("urg_macro_f1", "critical_recall", "under_triage")])
D.table(["Paired difference (MC-MED, with age)", "urgency macro-F1 (95% CI)", "critical recall (95% CI)", "under-triage (95% CI)"], rows, widths=[5.2, 3.8, 3.8, 3.2],
        caption="Paired bootstrap differences (summary.json, patient-grouped resamples).", font=8.5)
D.bullets([("Fusion beats a single modality.", "Concatenation beats text only (+0.074 macro-F1) and vitals only (+0.127), and the intervals exclude zero."),
           ("Gating is not shown to beat concatenation.", "The proposed gated model differs from concatenation by +0.003 macro-F1 (interval includes zero) and has lower critical recall. The audit concludes the architectural advantage is not demonstrated; +0.012 to +0.013 appears only in the indicator-plus-augmentation pair."),
           ("Uncertainty.", "Narrow MIMIC intervals (about ±0.002) reflect test-sample size only; the seed spread (0.004 to 0.015 over 3 seeds) is the relevant uncertainty. Augmentation and fusion versus a single modality are the only effects consistent in every seed."),
           ("Age removal.", "Removing age changes macro-F1 by about 0.02 at most; two models change by -0.015 and -0.018 with intervals excluding zero (audit correction to an earlier 'about 0.01' wording)."),
           ("Hospital shift.", "AUROC transfers better than F1 but on a different scale, and ranking degrades too (about 0.81 to 0.75). Critical-precision differences across datasets are partly prevalence artefacts.")])
D.h2("8.7 Limitations of Stream D")
D.bullets(["External critical recall of 0.05 to 0.09 is far too low for any safety use.",
           "ESI labels are nurse-assigned from the same inputs, so agreement is partly circular.",
           "Under hospital-year clustering the ALC-FS guarantee is not attained (0.84 to 0.86 vs 0.90); the Yale pre-set criterion was not met; the site C diagnostic was post hoc.",
           "Direction conflict to reconcile in any manuscript: the D2 study trains on MC-MED and validates on MIMIC-IV-ED, whereas TriageSafe v6.x trains on MIMIC and tests on MC-MED. 'Sealed test' wording in v6.x conflicts with the note that the MIMIC test partition was exposed.",
           "Credentialed data cannot be redistributed; reproduction needs PhysioNet access."])

# ------------------------------------------------------------------ 9 cross-stream
D.h1("9. Discussion, limitations and conclusion")
D.h2("9.1 Cross-stream findings")
D.table(["Theme", "Evidence", "Stream"], [
    ["Evaluation validity decides conclusions", "A02/A03 'results' came from random stand-ins and a slicing bug; the corrected run reversed the headline. The HX counterfactuals fixed one shortcut and created another.", "A, C"],
    ["Fusion helps, gating unproven", "Concat beats single modalities in every seed; gate vs concat not shown.", "D"],
    ["Under-triage persists across settings", "HX: 21.5% dev / 30.0% eval; D2 external: 65% to 77%.", "C, D"],
    ["Claims need artifacts", "B06 (F1 0.8139) is claimed-only; the A05 pretrained loading is inferred; D2 is recomputed and hash-verified.", "A, B, D"],
    ["Multilingual claims need multilingual data", "The 10.23M-row set was 99.63% English; HX is the first controlled multilingual set, but AI-authored.", "A, C"]],
    widths=[4.5, 9.3, 2.2], caption="Cross-stream contributions (streams are compared qualitatively; no metrics are pooled).", font=9)
D.h2("9.2 Limitations")
D.bullets(["Synthetic, AI-authored HX data; no clinician or native-speaker review; all partitions exposed; single seed for XLM-R; 2 to 7 families per urgent class.",
           "Stream A transformer runs lack stored epochs, seeds and paired statistics, and most checkpoints are missing.",
           "Stream B lacks any converged training evidence; DWA and GRADNORM are unimplemented.",
           "Stream D external recall is very low; credentialed data prevents public replication; ESI labels are partly circular.",
           "The prototype's red-flag screen is not validated. The optional AI step ran once with a live key (13 Dec 2026, synthetic text) and has not been evaluated.",
           "Some earlier public commits may still contain third-party dataset samples removed from the current tree."])
D.h2("9.3 Conclusion")
D.p("MediTriageAI delivers a documented, audited research programme with a working multilingual demonstration, a rigorous multimodal evaluation, and a clear record of what failed. The strongest results are methodological: valid comparisons require stored artifacts, family-level and patient-level splitting, independent recomputation and visible under-triage reporting. The models themselves are not safe for clinical use.")
D.h2("9.4 Future scope")
D.p("Future work, not performed here: obtain native-speaker and clinician review of HX; build a sealed held-out set and run multiple seeds; run the E-PATH ablation after the AMCO fix; and pursue prospective, clinician-supervised evaluation before any claim about use.")

# ------------------------------------------------------------------ 10 literature
D.h1("10. Literature review")
D.p("The literature index separates sources by how they were checked. Only the first group is cited as verified in the manuscripts; the others are listed so that nothing is silently treated as verified. No full-text reading is claimed unless a row says so.")
D.h2("10.1 Research themes")
D.table(["Theme", "What the sources contribute", "Used in"], [
    ["Multilingual and cross-lingual encoders", "XLM-R [1] provides the base encoder used in Streams A to C.", "A, B, C"],
    ["Code-mixed language", "GLUECoS [2] and CoSDA-ML [3] motivate Hindi-English code-switching evaluation and augmentation.", "C"],
    ["Triage scales and validity", "ACEM Australasian Triage Scale policy [4], ESI handbook [5], WHO triage guidance [6][7], Manchester Triage validity [8][9], CTAS 2016 revisions [10] ground the urgency taxonomy and the under-triage framing.", "C, D"],
    ["Statistical guarantees", "Wilks 1941, Clopper-Pearson 1934, Vovk 2013, conformal and Learn-then-Test methods underpin ALC-FS (machine-matched, Section 10.3).", "D"],
    ["ED triage machine learning", "Recent triage-model papers and the TriageSafe bibliography (28 entries, machine-checked).", "D"],
    ["Indian health context and code-mixed datasets", "Historical leads (eSanjeevani, ASHABot, COMI-LINGUA and others) kept separate and not cited in any manuscript.", "Context only"]],
    widths=[4.0, 9.5, 2.5], caption="Literature themes.", font=9)
D.h2("10.2 Verified sources")
ver = lit[lit.verification_status.str.startswith("VERIFIED")]
rows = []
for i, r in ver.iterrows():
    rows.append([f"[{len(rows)+1}]", f"{r.authors}. {r.title}. {r.venue}, {r.year}. {r.doi_or_url}", r.verification_status])
D.table(["Ref", "Citation (as recorded)", "Verification status"], rows, widths=[1.0, 11.3, 3.7], caption="Primary-source and record-level verified references (numbering used in the text).", font=8)
D.p("Primary-source verified: XLM-R, GLUECoS, CoSDA-ML, ACEM P06, Zachariasse 2017 and 2019, Bullard 2017. Record-level verified only (full text not read): ESI handbook and the two WHO documents. Unverified: ACEM G24 (version conflict) and the NHSRC / MoHFW guideline (year and edition unconfirmed). The CoSDA-ML check covers a multilingual setting, not Hindi-English specifically.", italic=True, size=9.5)
D.h2("10.3 Machine-matched references (TriageSafe bibliography)")
D.p("These entries were matched to a DOI or arXiv identifier by an automated title check (audit_v1). A match is not a reading of the full text. One entry was only a weak match, and three could not be checked.", size=10)
mm_rows = lit[lit.source_document.str.startswith("paper/v6_1")]
rows = [[f"M{j+1}", r.authors, r.doi_or_url, r.verification_status] for j, (i, r) in enumerate(mm_rows.iterrows())]
D.table(["No.", "Reference text as recorded in the manuscript source", "DOI / arXiv", "Check status"], rows, widths=[1.0, 8.6, 3.2, 3.2], caption="TriageSafe bibliography with automated check status.", font=7.5)
D.h2("10.4 Historical unverified leads")
D.p("The original July literature survey listed about 22 search-found items that its own text calls unverified, and no later audit verified them. They were cited in no final manuscript and are not used as evidence in this report. They are listed for transparency only.", size=10)
hist = lit[lit.verification_status.str.startswith("HISTORICAL")]
D.table(["No.", "Title as recorded", "Year / venue"], [[f"H{j+1}", r.title, f"{r.year} {r.venue}".strip()] for j, (i, r) in enumerate(hist.iterrows())], widths=[1.0, 11.5, 3.5],
        caption="Historical leads (not verified, not cited).", font=7.5)
D.h2("10.5 Open citation issues")
D.bullets(["The Script Gap arXiv identifier conflicts between 2512.10780 and 2602.04518.",
           "The MIMIC-IV-ED and MC-MED dataset DOIs could not be machine-checked (lookup failed).",
           "Eight references used in TriageSafe (Devlin, Lin, Loshchilov, Caruana, Pedregosa, Menon, Reimers, Ke) have no recorded check; the CRS-Triage full text has not been read.",
           "No source-paper PDFs are stored locally."])

D.h2("10.6 Additional record-matched references")
import csv as _csv
_ref = [x for x in _csv.DictReader(open(os.path.join(REL, "REFERENCE_VERIFICATION.csv"), encoding="utf-8")) if x["status"] == "MATCHED"]
D.p(f"{len(_ref)} further works were checked against Crossref or arXiv metadata (title, first author, year; titles and DOIs only were sent). They are used in the separate review paper (MediTriageAI_IEEE_Review_Paper_v2) with in-text citations. Full texts were not read.", size=10)
D.table(["No.", "First authors", "Title (record)", "Year", "Venue / DOI"], [[f"R{j+1}", x["record_first_authors"], x["expected_title"], x["record_year"], (x["record_venue"] + " " + x["doi"]).strip()] for j, x in enumerate(_ref)], widths=[1.0, 3.2, 7.0, 1.0, 3.8], caption="Record-matched additional references.", font=7)
# ------------------------------------------------------------------ 11 references
D.h1("11. References")
D.p("Numbers refer to Section 10.2. All other entries are in Sections 10.3 and 10.4 with their verification status.", size=10)
for j, (i, r) in enumerate(ver.iterrows()):
    D.p(f"[{j+1}] {r.authors}. {r.title}. {r.venue}, {r.year}. {r.doi_or_url}. ({r.verification_status})", size=9)

# ------------------------------------------------------------------ appendices
D.h1("Appendix A. Experiment evidence locations")
D.p("Every experiment recorded in EXPERIMENT_INDEX.csv, with its status and the repository path of its evidence. Paths under archive/old_workspace and archive/origin_main are restored copies inside this repository; model checkpoints are not in Git.", size=9.5)
rows = [[r.experiment_id, r.stream, r.evaluation_status, str(r.evidence_paths).replace("; ", "\n")] for r in exp.itertuples()]
D.table(["ID", "Stream", "Status", "Evidence path(s)"], rows, widths=[2.6, 1.2, 4.6, 7.6], caption="Experiment index (45 rows).", font=7)
D.h1("Appendix B. Checkpoint inventory")
D.p(f"Checkpoint manifest summary: {len(ck)} rows. Hash prefixes are the first 12 hexadecimal characters of the SHA-256 recorded in CHECKPOINT_MANIFEST.csv (full values in the CSV). 'In GitHub' is 'no' for all large weights: they are local files.", size=9.5)
cs = ck.copy(); cs["gb"] = (pd.to_numeric(cs.bytes, errors="coerce") / 1e6).round(1)
rows = [[r["name"], r.architecture[:70], f"{r.gb}", str(r.sha256)[:12], str(r.training_status)[:70], str(r.in_github)[:22]] for _, r in cs.iterrows()]
D.table(["Name", "Architecture", "MB", "SHA-256", "Training status", "In GitHub"], rows, widths=[3.6, 4.0, 1.2, 2.0, 3.6, 1.6], caption="Checkpoint inventory (CHECKPOINT_MANIFEST.csv).", font=6.5)
D.h1("Appendix C. Reproducibility and checks run")
D.bullets(["Release figure script: reports/final_submission/final_package/final_viva_release/build/make_figures.py (reads result files and asserts the plotted numbers against the index).",
           "Tests run before this release: pytest on test_app_ui, test_prototype_demo, test_prototype_safety, test_hx_gate4b, test_hx_pilot, test_alc_fs, test_alc_fs_v61, test_amco: 94 passed, 7 skipped. The full legacy suite was not run (it writes about 6 GB of checkpoints).",
           "Document checks: check_links.py over the final package (0 broken links at the previous check); the release checks are listed in the release notes.",
           "Data safety: on 2026-12-13 eleven third-party dataset copies were untracked from the public tree and three JSON files were sanitised; the seven v62 .npz arrays were verified unchanged (FINAL_RESEARCH_HANDOVER.md, section 5a).",
           "Companion documents (unchanged): the official internship report, the internship certificate, the original IEEE review paper and the earlier research paper are separate files and were not edited (the expanded MediTriageAI_IEEE_Review_Paper_v2 is a new file)."])

out = os.path.join(REL, "MediTriageAI_Complete_Research_Report.docx")
D.save(out); print("saved", out, "figures", D.fig_n, "tables", D.tab_n)
