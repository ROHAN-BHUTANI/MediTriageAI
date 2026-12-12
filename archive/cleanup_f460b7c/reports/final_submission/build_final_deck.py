# -*- coding: utf-8 -*-
"""Builds reports/final_submission/MediTriageAI_Final_Presentation.pptx (14 slides). Every number comes from
reports/final_submission/experiments/results.json or the audited documents. The legacy deck is NOT modified or reused."""
import json
from pathlib import Path

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

HERE = Path(__file__).resolve().parent
R = json.load(open(HERE / "experiments/results.json", encoding="utf-8"))["results"]
NAVY, TEAL, RED, GREY, LIGHT, AMBER = RGBColor(0x14, 0x2B, 0x4D), RGBColor(0x1F, 0x7A, 0x8C), RGBColor(0xB0, 0x2A, 0x2A), RGBColor(0x55, 0x5F, 0x6B), RGBColor(0xEE, 0xF2, 0xF6), RGBColor(0xC2, 0x7C, 0x0E)
prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
FOOT = "Synthetic AI-authored data · TF-IDF is the only trained HX model · app XLM-R tabs untrained · fine-tuned XLM-R is a separate single-seed run · red-flag screen is rule-based · no clinical or native-speaker validation · partitions exposed"


def box(s, x, y, w, h, text="", size=16, bold=False, color=NAVY, fill=None, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, shape=MSO_SHAPE.RECTANGLE):
    sh = s.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if fill is None:
        sh.fill.background()
    else:
        sh.fill.solid()
        sh.fill.fore_color.rgb = fill
    sh.line.fill.background()
    tf = sh.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.1)
    lines = text if isinstance(text, list) else [text]
    for i, ln in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        r = p.add_run()
        r.text = ln
        r.font.size, r.font.bold, r.font.color.rgb, r.font.name = Pt(size), bold, color, "Calibri"
        p.space_after = Pt(6)
    return sh


def slide(title, n, sub=None):
    s = prs.slides.add_slide(BLANK)
    box(s, 0, 0, 13.333, 1.05, title, 30, True, RGBColor(255, 255, 255), NAVY, anchor=MSO_ANCHOR.MIDDLE)
    if sub:
        box(s, 0.5, 1.1, 12.3, 0.5, sub, 15, False, GREY)
    box(s, 0, 7.05, 13.333, 0.45, f"{FOOT}    [{n}/16]", 10, False, GREY, LIGHT, anchor=MSO_ANCHOR.MIDDLE)
    return s


def bullets(s, items, x=0.6, y=1.7, w=12.1, h=5.2, size=19):
    return box(s, x, y, w, h, ["• " + i for i in items], size, False, NAVY)


def table(s, rows, x, y, w, h, colw=None, size=14, header=True):
    t = s.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(h)).table
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            c = t.cell(i, j)
            c.text = str(v)
            for p in c.text_frame.paragraphs:
                for r in p.runs:
                    r.font.size = Pt(size)
                    r.font.bold = (i == 0 and header)
                    r.font.color.rgb = RGBColor(255, 255, 255) if (i == 0 and header) else NAVY
            c.fill.solid()
            c.fill.fore_color.rgb = TEAL if (i == 0 and header) else (LIGHT if i % 2 else RGBColor(255, 255, 255))
    if colw:
        for j, cw in enumerate(colw):
            t.columns[j].width = Inches(cw)
    return t


g = lambda k, f="macro_f1_present_classes": R[k][f]
f3 = lambda x: f"{x:.3f}"

# 1 Title
s = prs.slides.add_slide(BLANK)
box(s, 0, 0, 13.333, 7.5, "", fill=NAVY)
box(s, 0.8, 1.5, 11.7, 1.6, "MediTriageAI: Towards Multilingual Clinical Complaint Understanding", 38, True, RGBColor(255, 255, 255))
box(s, 0.8, 3.2, 11.7, 1.0, "A preliminary study: synthetic dataset development, honest baselines and a research-oriented triage-support prototype (English, Hindi, Romanized Hindi, Hinglish)", 20, False, RGBColor(0xD6, 0xE4, 0xF0))
box(s, 0.8, 4.6, 11.7, 1.3, ["Research prototype. Not a medical device. Not clinically validated. Does not replace a clinician or emergency assessment.", "Graphic Era · final project showcase · 14 December 2026"], 17, True, RGBColor(0xFF, 0xD2, 0x7F))
box(s, 0.8, 6.9, 11.7, 0.4, "[1/14]", 10, False, RGBColor(0xD6, 0xE4, 0xF0))

# 2 Problem
s = slide("Healthcare problem", 2)
bullets(s, ["Patients and relatives describe complaints in English, Hindi (Devanagari), Romanized Hindi and Hinglish.",
            "Published triage scales (ATS, ESI, WHO ETAT, CTAS, Indian primary-care emergency guidance) are built for trained clinicians using vital signs and discriminators, not free-text classification.",
            "The costly error is under-triage: rating a truly urgent complaint as less urgent.",
            "Open question for this project: what can simple models learn from multilingual complaint text, and is it real understanding or superficial correlation?"])

# 3 Motivation / objectives
s = slide("Research motivation and objectives", 3)
bullets(s, ["Build a reproducible, documented synthetic resource with scenario-linked variants in four language forms.",
            "Audit it for shortcuts (style, structure, words) and report negative results.",
            "Define a family-level evaluation design and run only exploratory baselines.",
            "Provide a prototype with input validation, a separate rule-based emergency screen and clear disclaimers.",
            "Not an objective: clinical validation, deployment, or proving novelty (prior-art search is incomplete)."])

# 4 Scope
s = slide("Proposed system and scope", 4)
box(s, 0.6, 1.5, 6.0, 0.5, "In scope (implemented)", 20, True, TEAL)
bullets(s, ["HX synthetic dataset v1.0 → v1.2 and split S2", "Shortcut audits and style counterfactuals", "TF-IDF baselines with family-level CIs", "Streamlit research prototype", "Separate English ED application (FastAPI + React)"], 0.6, 2.0, 6.0, 4.5, 17)
box(s, 6.9, 1.5, 6.0, 0.5, "Not in scope / not done", 20, True, RED)
bullets(s, ["Clinician or native-speaker review", "Sealed independent test set", "Integrating the fine-tuned XLM-R into any app", "Consistency-learning (H1) experiment", "Clinical validation, deployment, accounts, database"], 6.9, 2.0, 6.0, 4.5, 17)

# 5 Two tracks
s = slide("Two separate application tracks (not one model)", 5)
table(s, [["", "Track A: HX Streamlit prototype", "Track B: FastAPI + React app"],
          ["Data", "Synthetic HX, 4 language forms", "English ED complaints + vitals (credentialed MIMIC-IV-ED; local artifacts only)"],
          ["Trained model", "TF-IDF + logistic regression on HX", "LightGBM + retrieval features + conformal threshold"],
          ["Labels", "U1–U5 + flags, 13 specialist groups (rule-derived)", "ESI 1–5"],
          ["Emergency screen", "Rule-based keyword screen (not ML)", "none"],
          ["Transformer", "XLM-R tabs: UNTRAINED step-0 checkpoint, mechanics only", "none"],
          ["Hindi / Hinglish", "accepted as input; bag-of-words baseline", "lexical re-rendering of English input, not multilingual inference"]],
      0.5, 1.5, 12.3, 4.6, [2.2, 5.0, 5.1], 14)
box(s, 0.5, 6.3, 12.3, 0.6, "No database, authentication or cloud deployment in either track.", 16, True, RED)

# 6 Architecture
s = slide("System architecture (as implemented)", 6)
def node(x, y, w, h, t, fill=TEAL):
    return box(s, x, y, w, h, t, 14, True, RGBColor(255, 255, 255), fill, PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE, MSO_SHAPE.ROUNDED_RECTANGLE)
box(s, 0.4, 1.3, 7.4, 0.4, "Track A (Streamlit, localhost:8791)", 16, True, NAVY)
node(0.4, 1.8, 1.8, 0.9, "Browser input")
node(2.5, 1.8, 2.2, 0.9, "safety.py: validate, script detect, RED-FLAG rule", RED)
node(5.0, 1.8, 2.7, 0.9, "hx_demo.py: TF-IDF + LR (abstain p<0.35)")
node(2.5, 3.1, 2.2, 0.9, "engine.py: XLM-R (UNTRAINED) mechanics", GREY)
node(5.0, 3.1, 2.7, 0.9, "ai_layer.py: optional, off by default", GREY)
box(s, 0.4, 4.4, 7.4, 0.4, "Offline research pipeline", 16, True, NAVY)
node(0.4, 4.9, 1.7, 0.9, "scripts/hx lexicon + generator")
node(2.3, 4.9, 1.7, 0.9, "HX v1.0→v1.2 + hashes")
node(4.2, 4.9, 1.7, 0.9, "Split S2 (families)")
node(6.1, 4.9, 1.7, 0.9, "Baselines + audits")
box(s, 8.3, 1.3, 4.6, 0.4, "Track B (FastAPI + React, localhost:8000)", 16, True, NAVY)
node(8.3, 1.8, 2.1, 0.9, "React SPA (frontend/dist)")
node(10.6, 1.8, 2.3, 0.9, "POST /api/predict (pydantic)")
node(8.3, 3.1, 4.6, 0.9, "MiniLM embeddings + TF-IDF + vitals → LightGBM → P(ESI 1–2) vs conformal λ")
box(s, 8.3, 4.3, 4.6, 1.6, ["Local files only (data/dashboard, git-ignored).", "Hindi/Hinglish = lexicon re-rendering of English."], 15, False, GREY)
box(s, 0.4, 6.2, 12.5, 0.6, "Errors: empty/invalid/over-long/too-short input → message, no inference · API 422 / 400 · missing checkpoint → transformer tabs off, baseline continues", 14, False, NAVY)

# 7 Dataset methodology
s = slide("Dataset development methodology (HX, synthetic)", 7)
steps = ["Authored lexicon: 86 concept families", "Seeded generator + neutral attributes", "Label from specification BEFORE wording", "Render 4 language forms", "Provenance + hash-checked versions"]
for i, t in enumerate(steps):
    box(s, 0.4 + i * 2.55, 1.5, 2.35, 1.2, t, 15, True, RGBColor(255, 255, 255), TEAL, PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE, MSO_SHAPE.PENTAGON)
table(s, [["Version", "Content"], ["v1.0", "367 scenarios, 86 families, 1,468 texts"], ["v1.1", "+ independent phrasing per family"], ["v1.2", "+ style counterfactuals, surface variants"], ["Split S2", "family-level: 45 / 16 / 25 families (train / dev / eval)"]],
      0.6, 3.0, 6.4, 2.6, [1.6, 4.8], 14)
bullets(s, ["Urgency U1–U5 + insufficient-information / out-of-scope flags; 13 specialist groups", "Scenarios: U1 40, U2 76, U3 88, U4 71, U5 60, INSUFF 24, OOS 8", "Labels follow the stated text only and are lexicon-derived", "AI-authored; no clinician or native-speaker review"], 7.3, 3.0, 5.6, 3.6, 16)

# 8 Multilingual representation and limitations
s = slide("Multilingual representation and limitations", 8)
bullets(s, ["Four forms per scenario; Hindi vs Romanized vs Hinglish quality checked only by automated rules (2 of 1,032 worksheet rows flagged; 50 rows hold uncertain terms preserved for review).",
            "Shortcuts found: observer wording marked U1 in 85% of v1.0 texts; structure-only classifier macro-F1 0.404 on v1.0.",
            "Style counterfactuals cut the person-style association (Cramér's V 0.607 → 0.177) only when pooled; alone they are reverse-confounded.",
            f"Cross-script transfer of a bag-of-words model collapses: English→Hindi {R['urg/tfidf_word/cross_language_transfer_dev_macro_f1']['english->hindi']:.3f}, Hindi→English {R['urg/tfidf_word/cross_language_transfer_dev_macro_f1']['hindi->english']:.3f} (dev macro-F1).",
            f"Cross-language agreement {R['urg/tfidf_word/dev']['cross_language_agreement_original_texts']:.2f} (dev) / {R['urg/tfidf_word/eval']['cross_language_agreement_original_texts']:.3f} (eval) versus 1.0 for a constant predictor: agreement alone is not evidence.",
            "No cross-language generalisation has been demonstrated."], size=17)

# 9 Baseline methodology
s = slide("ML baseline methodology", 9)
bullets(s, ["Train: S2 train families (2,532 documents, 45 families). Report: S2 dev (956 docs, 16 families) and S2 eval (1,404 docs, 25 families).",
            "Models (fixed configs, no tuning, no selection): majority; structure-only logistic regression; word TF-IDF 1–2-gram + LR; char TF-IDF 2–5-gram + LR; label-permuted control.",
            "Metrics: macro-F1 over present classes, balanced accuracy, per-class precision/recall, confusion matrix, under-triage, per-language, family-level bootstrap 95% CI (300 resamples).",
            "dev and eval were inspected during review: they are EXPOSED development diagnostics, not an untouched test.",
            "Dev has no INSUFF/OOS family; CARDIO has no eval family.",
            "XLM-R-base fine-tuning: separate exploratory run (next two slides). Consistency learning (H1): NOT run."], size=17)

# 10 Results chart
s = slide("Actual experimental results: urgency macro-F1", 10, "S2 dev and eval, exploratory, synthetic data, exposed partitions")
cd = CategoryChartData()
cd.categories = ["Majority", "Structure-only", "TF-IDF word", "TF-IDF char", "Permuted label"]
keys = ["urg/majority", "urg/structure_only", "urg/tfidf_word", "urg/tfidf_char", "urg/permuted_label_control_tfidf_word"]
cd.add_series("dev", [round(g(k + "/dev"), 3) for k in keys])
cd.add_series("eval", [round(g(k + "/eval"), 3) for k in keys])
ch = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.5), Inches(1.7), Inches(7.4), Inches(5.2), cd).chart
ch.has_legend = True
ch.legend.position = XL_LEGEND_POSITION.BOTTOM
ch.legend.include_in_layout = False
ch.legend.font.size = Pt(14)
pl = ch.plots[0]
pl.has_data_labels = True
pl.data_labels.font.size = Pt(12)
pl.data_labels.number_format = "0.00"
pl.data_labels.number_format_is_linked = False
ch.category_axis.tick_labels.font.size = Pt(12)
ch.value_axis.tick_labels.font.size = Pt(12)
ch.value_axis.maximum_scale = 0.8
w, wd = R["urg/tfidf_word/eval"]["macro_f1_ci95_family_bootstrap"], R["urg/tfidf_word/dev"]["macro_f1_ci95_family_bootstrap"]
bullets(s, [f"TF-IDF word: {f3(g('urg/tfidf_word/dev'))} dev {wd}; {f3(g('urg/tfidf_word/eval'))} eval {w}",
            f"TF-IDF char: {f3(g('urg/tfidf_char/dev'))} / {f3(g('urg/tfidf_char/eval'))}",
            f"Specialist macro-F1 (word): {f3(g('spec/tfidf_word/dev'))} / {f3(g('spec/tfidf_word/eval'))}",
            "CIs are over only 16–25 families and overlap between the two TF-IDF variants.",
            "Above majority and permuted control, but structure alone scores 0.26–0.28: shortcuts remain.",
            "Not evidence of clinical or cross-language understanding."], 8.1, 1.7, 4.9, 5.2, 15)

# 10b XLM-R
s = slide("Exploratory XLM-R-base fine-tuning (separate from the apps)", 11, "Pretrained xlm-roberta-base, fine-tuned on S2 train; same 7 classes and same records as TF-IDF")
X = json.load(open(HERE.parent.parent / "results/xlmr_base_hx_urgency/metrics_eval.json"))
XD = json.load(open(HERE.parent.parent / "results/xlmr_base_hx_urgency/metrics_dev.json"))
xm, tm = X["xlmr_base_finetuned"], X["tfidf_word"]
xm0d, tm0d = XD["xlmr_base_finetuned"], XD["tfidf_word"]
table(s, [["Macro-F1 (present classes)", "XLM-R-base", "TF-IDF word"],
          ["dev (5 classes)", f"{xm0d['macro_f1_present_classes']:.3f} {xm0d['macro_f1_ci95_family_bootstrap']}", f"{tm0d['macro_f1_present_classes']:.3f} {tm0d['macro_f1_ci95_family_bootstrap']}"],
          ["eval (7 classes)", f"{xm['macro_f1_present_classes']:.3f} {xm['macro_f1_ci95_family_bootstrap']}", f"{tm['macro_f1_present_classes']:.3f} {tm['macro_f1_ci95_family_bootstrap']}"],
          ["eval, U1-U5 rows only", f"{xm['U1_U5_only_rows_macro_f1']:.3f}", f"{tm['U1_U5_only_rows_macro_f1']:.3f}"],
          ["urgent under-triage dev / eval", f"{xm0d['under_triage']['under_triage_any']:.3f} / {xm['under_triage']['under_triage_any']:.3f}", f"{tm0d['under_triage']['under_triage_any']:.3f} / {tm['under_triage']['under_triage_any']:.3f}"]],
      0.5, 1.8, 7.6, 2.8, [3.0, 2.6, 2.0], 13)
bullets(s, ["Intervals overlap: no superiority claim", "Single seed; 3 epochs; lr 2e-5; batch 16; max 64 tokens", "CPU only; word embeddings frozen (85.65 M of 278.05 M parameters trained) because only ~2.6 GB RAM was free", "Checkpoint chosen on dev (epoch 3); eval scored once", "A duplicate training process was started by mistake and stopped; not re-run", "NOT loaded by Streamlit or FastAPI; H1 not tested"], 8.3, 1.8, 4.7, 5.0, 14)
box(s, 0.5, 4.8, 7.6, 1.9, ["Partitions are exposed, labels are lexicon-derived, no clinician or native-speaker review.", "Part of the eval gain comes from INSUFF/OOS classes that dev does not contain."], 15, True, RED)

# 10c INSUFF
s = slide("Finding: insufficient-information texts predicted as most urgent", 12, "XLM-R, S2 eval: 160 INSUFF documents from only 3 families")
table(s, [["True INSUFF predicted as", "XLM-R", "TF-IDF"], ["INSUFF (correct)", "80", "84"], ["U1 (most urgent)", "66", "15"], ["U2", "8", "11"], ["U3-U5 / OOS", "6", "50"]], 0.5, 1.8, 6.0, 2.8, [3.2, 1.4, 1.4], 14)
bullets(s, ["All 66 come from 3 families; 40 are third-person style variants (e.g. 'He says something is wrong with him but cannot explain what')", "Consistent with the observer-wording shortcut found in the dataset audit (hypothesis: no ablation run)", "Why it matters: INSUFF should trigger a request for more information, not a critical alert", "Only 3 families: do not over-interpret the count"], 6.8, 1.8, 6.2, 5.0, 15)

# 11 Under-triage
s = slide("Under-triage and error analysis (TF-IDF models)", 13, "Project definition (not clinician-validated): urgent = true U1/U2; document-level; only 2–7 families behind each urgent class")
ut = lambda k, p, f: R[f"urg/{k}/{p}"]["under_triage"][f]
table(s, [["Model", "split", "urgent predicted U3–U5", "predicted U4/U5", "predicted INSUFF/OOS"],
          ["Majority", "eval", f3(ut("majority", "eval", "under_triage_any")), f3(ut("majority", "eval", "under_triage_severe")), f3(ut("majority", "eval", "urgent_predicted_insuff_or_oos"))],
          ["Structure-only", "eval", f3(ut("structure_only", "eval", "under_triage_any")), f3(ut("structure_only", "eval", "under_triage_severe")), f3(ut("structure_only", "eval", "urgent_predicted_insuff_or_oos"))],
          ["TF-IDF word", "dev", f3(ut("tfidf_word", "dev", "under_triage_any")), f3(ut("tfidf_word", "dev", "under_triage_severe")), f3(ut("tfidf_word", "dev", "urgent_predicted_insuff_or_oos"))],
          ["TF-IDF word", "eval", f3(ut("tfidf_word", "eval", "under_triage_any")), f3(ut("tfidf_word", "eval", "under_triage_severe")), f3(ut("tfidf_word", "eval", "urgent_predicted_insuff_or_oos"))],
          ["TF-IDF char", "dev", f3(ut("tfidf_char", "dev", "under_triage_any")), f3(ut("tfidf_char", "dev", "under_triage_severe")), f3(ut("tfidf_char", "dev", "urgent_predicted_insuff_or_oos"))],
          ["TF-IDF char", "eval", f3(ut("tfidf_char", "eval", "under_triage_any")), f3(ut("tfidf_char", "eval", "under_triage_severe")), f3(ut("tfidf_char", "eval", "urgent_predicted_insuff_or_oos"))]],
      0.5, 1.8, 12.3, 3.0, [2.4, 1.2, 3.2, 2.7, 2.8], 14)
pc = R["urg/tfidf_word/eval"]["per_class"]
bullets(s, [f"Word model, eval recall: U1 {pc['U1']['recall']:.3f}, U2 {pc['U2']['recall']:.3f}, U3 {pc['U3']['recall']:.3f}; 28 of 156 U1 documents were predicted U5.",
            "Largest confusion: U2 ↔ U3 (82 of 284 U2 predicted U3; 101 of 324 U3 predicted U2).",
            "About 28–36% of truly urgent synthetic documents are rated less urgent by the word baseline: it is not a safe triage component.",
            "This is why the emergency warning is a separate rule, not a model output."], 0.6, 5.0, 12.2, 2.0, 15)

# 12 Demo
s = slide("Prototype demonstration (Track A, 'Research demo' tab)", 14)
table(s, [["Case", "Input", "Observed output"],
          ["Mild Hinglish", "Mera bhut dard ho raha hai aur bukhar bhi hai", "no red flag; urgency U2 (over-triage); specialist abstains"],
          ["Emergency-style", "my father is not breathing and his lips are blue", "RED-FLAG banner (rule-based) + emergency text (India: 112); U1"],
          ["Disagreement", "Devanagari chest pain + sweating", "red-flag banner AND classifier U3; warning: follow the emergency warning"],
          ["Insufficient", "dard  /  Tabiyat theek nahi lag rahi", "'insufficient information' (under 3 words) / INSUFF class"],
          ["Invalid", "empty, digits only, over 500 characters", "clear message, no inference"]],
      0.5, 1.5, 12.3, 3.8, [2.2, 5.0, 5.1], 14)
box(s, 0.5, 5.5, 12.3, 1.4, ["Do not demonstrate the XLM-R tabs as predictions (untrained, mechanics only). Synthetic text only.", "The red-flag screen is rule-based, small and not clinically validated; no banner never means safe."], 16, True, RED)

# 13 Limitations / future
s = slide("Research limitations and future work", 15)
box(s, 0.6, 1.4, 6.0, 0.5, "Limitations", 20, True, RED)
bullets(s, ["Synthetic, AI-authored data; labels from the same lexicon", "No clinician review; no native-speaker review", "All partitions exposed; no sealed test set", "Only 86 families; wide CIs; single seed", "Weak baseline with substantial under-triage", "XLM-R: single seed, frozen embeddings, not integrated; no cross-language test", "Two unharmonised taxonomies (HX vs ESI)"], 0.6, 1.9, 6.0, 5.0, 15)
box(s, 6.9, 1.4, 6.0, 0.5, "Future work (not done)", 20, True, TEAL)
bullets(s, ["Author new families; create a sealed challenge set", "Native-speaker and clinician review", "Choose and validate an encoder for Romanized Hindi/Hinglish", "Repeat XLM-R with ≥5 seeds, unfrozen; then matched H1 comparison", "Complete the prior-art search before any novelty claim", "Measure red-flag sensitivity/specificity"], 6.9, 1.9, 6.0, 5.0, 15)

# 14 Conclusion
s = slide("Conclusion", 16)
bullets(s, ["Built and audited a reproducible synthetic multilingual triage-text resource and a research prototype.",
            "Honest findings: shortcuts and tiny family counts limit what the data support; TF-IDF (0.537) and fine-tuned XLM-R (0.625) are above controls with overlapping intervals; both under-triage urgent synthetic cases (28–36% and 22–30%).",
            "Not delivered: an integrated trained multilingual model, clinical or native-speaker validation, a sealed test set, cross-language generalisation, a statistically established XLM-R advantage, or novelty claims.",
            "Value: a documented methodology with negative results and a concrete path to a valid evaluation.",
            "Research prototype only: not a medical device; follow emergency services (India: 112) in any real emergency."], size=19)

out = HERE / "MediTriageAI_Final_Presentation_v2_xlmr.pptx"
prs.save(out)
print("saved", out, len(prs.slides), "slides")
