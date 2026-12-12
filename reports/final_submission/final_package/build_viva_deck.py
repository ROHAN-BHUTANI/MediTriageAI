# -*- coding: utf-8 -*-
"""Builds MediTriageAI_Final_Viva_Presentation.pptx (16 slides + speaker notes) and VIVA_PRESENTATION_SCRIPT.md.
Numbers come from results/xlmr_base_hx_urgency/metrics_*.json and the revised report."""
import json
from pathlib import Path
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent.parent
D = HERE / "diagrams"
E = json.load(open(ROOT / "results/xlmr_base_hx_urgency/metrics_eval.json"))
V = json.load(open(ROOT / "results/xlmr_base_hx_urgency/metrics_dev.json"))
xe, te, xd, td = E["xlmr_base_finetuned"], E["tfidf_word"], V["xlmr_base_finetuned"], V["tfidf_word"]
assert round(xe["macro_f1_present_classes"], 3) == 0.625 and round(xd["macro_f1_present_classes"], 3) == 0.525
assert round(te["macro_f1_present_classes"], 3) == 0.537 and round(td["macro_f1_present_classes"], 3) == 0.489

NAVY, TEAL, RED, GREY, LIGHT, AMBER, WHITE = (RGBColor(0x14, 0x2B, 0x4D), RGBColor(0x1F, 0x7A, 0x8C), RGBColor(0xB0, 0x2A, 0x2A),
    RGBColor(0x55, 0x5F, 0x6B), RGBColor(0xEE, 0xF2, 0xF6), RGBColor(0xC2, 0x7C, 0x0E), RGBColor(255, 255, 255))
prs = Presentation(); prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
FOOT = "Research prototype - synthetic data - exploratory, single seed - no clinical validation - not a medical device"
N = 16; SCRIPT = []

def box(s, x, y, w, h, text="", size=16, bold=False, color=NAVY, fill=None, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
    sh = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    if fill is None: sh.fill.background()
    else: sh.fill.solid(); sh.fill.fore_color.rgb = fill
    sh.line.fill.background(); tf = sh.text_frame; tf.word_wrap = True; tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.1)
    for i, ln in enumerate(text if isinstance(text, list) else [text]):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph(); p.alignment = align; p.space_after = Pt(7)
        r = p.add_run(); r.text = ln; r.font.size = Pt(size); r.font.bold = bold; r.font.color.rgb = color; r.font.name = "Calibri"
    return sh

def slide(n, title, notes, sub=None):
    s = prs.slides.add_slide(BLANK)
    box(s, 0, 0, 13.333, 1.0, title, 28, True, WHITE, NAVY, anchor=MSO_ANCHOR.MIDDLE)
    if sub: box(s, 0.5, 1.05, 12.3, 0.45, sub, 15, False, GREY)
    box(s, 0, 7.1, 13.333, 0.4, f"{FOOT}    [{n}/{N}]", 10, False, GREY, LIGHT, anchor=MSO_ANCHOR.MIDDLE)
    s.notes_slide.notes_text_frame.text = notes; SCRIPT.append((n, title, notes)); return s

def bullets(s, items, x=0.6, y=1.6, w=12.1, h=5.3, size=19):
    return box(s, x, y, w, h, ["• " + i for i in items], size)

def table(s, rows, x, y, w, h, colw, size=14):
    t = s.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(h)).table
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            c = t.cell(i, j); c.text = str(v)
            for p in c.text_frame.paragraphs:
                for r in p.runs: r.font.size = Pt(size); r.font.bold = i == 0; r.font.color.rgb = WHITE if i == 0 else NAVY
            c.fill.solid(); c.fill.fore_color.rgb = TEAL if i == 0 else (LIGHT if i % 2 else WHITE)
    for j, cw in enumerate(colw): t.columns[j].width = Inches(cw)

def pic(s, path, x, y, maxw, maxh):
    w, h = Image.open(path).size; sc = min(maxw / w, maxh / h)
    s.shapes.add_picture(str(path), Inches(x + (maxw - w * sc) / 2), Inches(y), Inches(w * sc), Inches(h * sc))

def card(s, x, y, w, h, title, body, fill=TEAL, tsize=17, bsize=14, dashed=False):
    sh = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid(); sh.fill.fore_color.rgb = fill; sh.line.fill.background()
    tf = sh.text_frame; tf.word_wrap = True; tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = Inches(0.08)
    for i, (t, sz, b) in enumerate([(title, tsize, True)] + [(l, bsize, False) for l in body]):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph(); p.alignment = PP_ALIGN.CENTER; p.space_after = Pt(2)
        r = p.add_run(); r.text = t; r.font.size = Pt(sz); r.font.bold = b; r.font.color.rgb = WHITE; r.font.name = "Calibri"

def arrow(s, x, y, w=0.4, h=0.4):
    a = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x), Inches(y), Inches(w), Inches(h))
    a.fill.solid(); a.fill.fore_color.rgb = GREY; a.line.fill.background()

# 1 Title
s = prs.slides.add_slide(BLANK); box(s, 0, 0, 13.333, 7.5, "", fill=NAVY)
box(s, 0.8, 1.4, 11.7, 1.7, "MediTriageAI: Multilingual Clinical Complaint Triage Support", 38, True, WHITE)
box(s, 0.8, 3.2, 11.7, 1.0, "Industrial interaction project report and viva: from a dual-head proposal to an audited TF-IDF versus XLM-RoBERTa study", 20, False, RGBColor(0xD6, 0xE4, 0xF0))
box(s, 0.8, 4.5, 11.7, 1.2, ["Rohan Bhutani | Roll no. 2023571 | B.Tech CSE | Graphic Era", "Organisation: MLRG | Viva: 14 December 2026"], 18, True, WHITE)
box(s, 0.8, 5.9, 11.7, 0.9, "Research prototype. Not a medical device. Not clinically validated.", 17, True, RGBColor(0xFF, 0xD2, 0x7F))
s.notes_slide.notes_text_frame.text = ("Good morning. I am Rohan Bhutani. My project is MediTriageAI, a multilingual research prototype for understanding "
    "short clinical complaints. In this talk I show what I proposed, what I actually built, what the experiments showed, and what they do not show.")
SCRIPT.append((1, "Title", s.notes_slide.notes_text_frame.text))

s = slide(2, "The healthcare problem",
    "Patients describe complaints in English, Hindi, Romanized Hindi and Hinglish. Triage scales such as ESI are designed for trained clinicians. "
    "The costly error is under-triage, so any model has to be judged on it, not only on accuracy.")
bullets(s, ["Complaints arrive in English, Devanagari Hindi, Romanized Hindi and Hinglish.",
            "Standard triage scales (ESI, ATS, CTAS, WHO ETAT) are applied by trained clinicians using vital signs, not free text.",
            "Costly error: under-triage, an urgent case rated less urgent.",
            "Question: what can text models learn from multilingual complaints, and is it understanding or correlation?"])

s = slide(3, "Objectives",
    "Four objectives: build and audit a documented synthetic dataset, compare an honest baseline with a fine-tuned multilingual transformer, "
    "report failures, and keep a prototype that is clearly labelled as research. Clinical validation is explicitly out of scope.")
bullets(s, ["Build a documented synthetic dataset in four language forms and audit it for shortcuts.",
            "Compare a TF-IDF baseline with a fine-tuned XLM-RoBERTa-base on the same records.",
            "Report under-triage and failure cases, not only the best score.",
            "Provide a prototype with input validation and clear disclaimers.",
            "Out of scope: clinical validation, deployment, proving novelty."])

s = slide(4, "Literature review",
    "XLM-R by Conneau and colleagues is the multilingual backbone. GLUECoS by Khanuja and colleagues is the code-mixed Hindi-English benchmark, "
    "which motivates the Hinglish focus. Triage scales are clinician instruments. I have not completed a full prior-art search, so I do not claim novelty.")
table(s, [["Topic", "Source", "Used for"],
          ["Multilingual encoder", "Conneau et al., ACL 2020 (XLM-R)", "Backbone: xlm-roberta-base"],
          ["Code-mixed benchmark", "Khanuja et al., ACL 2020 (GLUECoS)", "Why Hinglish is hard"],
          ["Linear text baseline", "Pedregosa et al., JMLR 2011 (scikit-learn)", "TF-IDF + logistic regression"],
          ["Triage scales", "ESI, ATS, CTAS, WHO ETAT", "Urgency taxonomy motivation"]],
      0.6, 1.7, 12.1, 3.0, [3.0, 5.2, 3.9], 16)
box(s, 0.6, 5.2, 12.1, 1.2, "Prior-art search is incomplete: no novelty claim is made.", 18, True, RED)

s = slide(5, "Original proposed architecture (Fig. 3.1)",
    "This is the architecture in my original report: tokenizer extension, warm-start anchoring, XLM-R-base encoder, CLS pooling and two heads. "
    "It is a proposal. The audit found five differences from the code, which I correct in the report.", "Amber dashed boxes = proposed, not verified as implemented")
pic(s, D / "ORIGINAL_PROPOSED_ARCHITECTURE.png", 0.4, 1.55, 8.4, 5.5)
bullets(s, ["Tokenizer +7 tokens", "Anchors: drd to pain, bkar to fever", "Heads 768-256-ReLU, 10 classes", "Batch 8, 15,996 / 2,000 rows"], 9.0, 1.7, 4.0, 4.0, 17)
box(s, 9.0, 5.3, 4.0, 1.5, "None of these four details matches the code or the saved files.", 16, True, RED)

s = slide(6, "Evolution of the architecture",
    "I compare the original claims with what the audit found. 39 tokens, not 7; anchors are canonical Hinglish spellings; single linear heads; "
    "13 specialist classes; the 89.9 and 88.0 percent figures could not be reproduced. The work was then rebuilt on a new, documented dataset.")
table(s, [["Item", "Original report", "Audit finding"],
          ["Added tokens", "7", "39 variants (3 overlap the original 7)"],
          ["Warm-start anchors", "pain, fever, breath", "canonical Hinglish spellings (nahin to nahi)"],
          ["Heads", "MLP 768-256-ReLU", "single linear layers"],
          ["Specialist classes", "10", "13"],
          ["Data", "17,996 logs", "no such file; legacy MTSamples-derived data"],
          ["Accuracy", "89.9% / 88.0%", "not reproducible; only checkpoint is untrained"]],
      0.5, 1.6, 12.3, 3.9, [2.6, 3.8, 5.9], 15)
box(s, 0.5, 5.8, 12.3, 1.0, "Result: the project was rebuilt as a documented research test-bed (HX dataset, baselines, XLM-R run).", 18, True, TEAL)

s = slide(7, "Dataset provenance",
    "Three data generations. The legacy data came from public MTSamples transcriptions with a regex severity label, 96 percent in one class. "
    "The current MEDiTRIAGEAI-HX data is synthetic and AI-authored: 86 concept families in four language forms. The split is by family so variants of one family never cross partitions. "
    "All partitions have been inspected, so there is no sealed test set.")
table(s, [["Dataset", "Size", "Status"],
          ["Legacy processed", "16,030 rows (12,853 / 1,587 / 1,590)", "MTSamples-derived, regex severity, superseded"],
          ["HX v1.0", "367 scenarios, 1,468 texts", "synthetic, 86 families"],
          ["HX v1.2, split S2", "2,532 / 956 / 1,404 docs (45 / 16 / 25 families)", "current; exposed, no sealed test"]],
      0.5, 1.6, 12.3, 2.4, [2.7, 5.2, 4.4], 15)
bullets(s, ["Labels fixed from the scenario specification before the text is written (lexicon-derived).",
            "Classes: U1-U5, INSUFF, OOS. Dev has no INSUFF/OOS; eval does.",
            "No clinician or native-speaker review."], 0.6, 4.3, 12.1, 2.6, 17)

s = slide(8, "Multilingual preprocessing and embeddings",
    "Informal Hinglish breaks standard tokenisation. The XLM-R sentencepiece tokenizer splits drd into dr and d. "
    "The vocabulary-extension code adds 39 spelling variants and warm-starts each from the embedding of its canonical spelling. "
    "The fine-tuned experiment does not use this extension; it uses the pretrained tokenizer unchanged.")
bullets(s, ["Informal spellings fragment: 'drd' becomes '▁dr' + 'd'.",
            "src/vocab_injection.py adds 39 variants; each starts from the embedding of its canonical spelling (nahin to nahi).",
            "Benefit of warm-starting was not measured: a design expectation, not a result.",
            "The reported XLM-R run uses the standard tokenizer (max length 64) with the word-embedding matrix frozen.",
            "Four input forms: English, Devanagari Hindi, Romanized Hindi, Hinglish."], size=18)

s = slide(9, "TF-IDF baseline",
    "The baseline is word one-to-two-gram TF-IDF into class-balanced logistic regression. Controls: majority, structure-only and label-permuted. "
    "Dev macro-F1 0.489, eval 0.537, under-triage 35.7 percent on eval. Structure alone scores 0.26 to 0.28, so shortcuts are present.")
table(s, [["Model", "Dev macro-F1", "Eval macro-F1"],
          ["Majority class", "0.096", "0.054"], ["Structure-only", "0.264", "0.282"],
          ["TF-IDF word 1-2-gram (baseline)", "0.489", "0.537"], ["Label-permuted control", "0.158", "0.120"]],
      0.5, 1.7, 7.4, 3.2, [3.9, 1.8, 1.7], 16)
bullets(s, ["Fixed settings, seed 20261214, no tuning.", "Under-triage (urgent predicted U3-U5): dev 27.9%, eval 35.7%.", "Above controls, but structure-only is not zero: shortcuts remain."], 8.2, 1.7, 4.8, 4.5, 16)

s = slide(10, "XLM-R training pipeline",
    "Pipeline: HX v1.2, family split, tokenisation, frozen word embeddings, pretrained XLM-R-base, CPU fine-tuning, checkpoint chosen on development macro-F1, exploratory evaluation. "
    "The diagram is editable in draw.io. The fine-tuned checkpoint is not integrated into any application.", "Implemented as an exploratory run; single seed")
STEPS = [("1. Data", ["HX v1.2 synthetic", "4 language forms"], TEAL), ("2. Split S2", ["by family", "45 / 16 / 25 families"], TEAL),
         ("3. Tokenise", ["XLM-R sentencepiece", "max length 64"], TEAL), ("4. Frozen embeddings", ["word-embedding matrix", "frozen (~192 M)"], GREY),
         ("5. Backbone", ["pretrained xlm-roberta-base", "278,049,031 params"], TEAL), ("6. Fine-tune (CPU)", ["85,650,439 trainable", "3 epochs, lr 2e-5, batch 16"], TEAL),
         ("7. Select on dev", ["macro-F1 0.426 / 0.499 / 0.525", "epoch 3 chosen"], TEAL), ("8. Evaluate once", ["eval 0.625 macro-F1", "exposed partition"], AMBER)]
for i, (t, body, col) in enumerate(STEPS):
    r, c = divmod(i, 4); x = 0.45 + c * 3.2; y = 1.75 + r * 1.95
    card(s, x, y, 2.7, 1.55, t, body, col, 18, 14)
    if c < 3: arrow(s, x + 2.74, y + 0.55, 0.4, 0.4)
box(s, 0.45, 5.65, 12.4, 0.55, "Result: eval macro-F1 0.625 | U1-U5 0.572 | under-triage 30.0% | 66 of 160 INSUFF predicted U1 | not integrated in any app", 16, True, NAVY, LIGHT, anchor=MSO_ANCHOR.MIDDLE)
box(s, 0.45, 6.3, 12.4, 0.6, "Disclosed: duplicate training process stopped, no clean re-run; one seed. Full diagram: diagrams/XLMR_TRAINING_PIPELINE.drawio", 15, True, RED)

s = slide(11, "XLM-R fine-tuning methodology",
    "I fine-tuned the pretrained xlm-roberta-base for seven-class urgency classification on CPU. I froze the word-embedding matrix to fit memory, leaving 85,650,439 trainable parameters. "
    "Three epochs, learning rate 2e-5, batch 16, max length 64, class-weighted cross-entropy, one seed. Epoch 3 was selected on development macro-F1, which went 0.426, 0.499, 0.525. "
    "I must disclose that I accidentally started two identical training processes; I stopped one, and I did not do a clean re-run.")
table(s, [["Setting", "Value"],
          ["Model", "pretrained xlm-roberta-base + sequence-classification head, 7 classes"],
          ["Parameters", "278,049,031 total; 85,650,439 trainable (word embeddings frozen)"],
          ["Schedule", "3 epochs, lr 2e-5, weight decay 0.01, 10% warm-up, batch 16, max length 64"],
          ["Loss", "class-weighted cross-entropy; seed 20261214; CPU, about 36 min"],
          ["Selection", "dev macro-F1 by epoch 0.426 / 0.499 / 0.525; epoch 3 chosen"],
          ["Disclosure", "duplicate training process started by mistake and stopped; no clean re-run"]],
      0.5, 1.6, 12.3, 4.6, [2.4, 9.9], 15)

s = slide(12, "Results and comparison",
    "XLM-R reaches 0.525 dev and 0.625 eval macro-F1 against 0.489 and 0.537 for TF-IDF; on the five urgency classes alone, 0.572 against 0.521. Under-triage is 30.0 versus 35.7 percent. "
    "But the confidence intervals overlap, there is one seed, and the partitions are exposed. So I do not claim XLM-R is better.")
fm = lambda m: f"{m['macro_f1_present_classes']:.3f} {m['macro_f1_ci95_family_bootstrap']}"
table(s, [["Metric", "XLM-R-base", "TF-IDF word"],
          ["Dev macro-F1 [95% CI]", fm(xd), fm(td)],
          ["Eval macro-F1 [95% CI]", fm(xe), fm(te)],
          ["Eval macro-F1, U1-U5 only", f"{xe['U1_U5_only_rows_macro_f1']:.3f}", f"{te['U1_U5_only_rows_macro_f1']:.3f}"],
          ["Under-triage dev / eval", f"{xd['under_triage']['under_triage_any']:.1%} / {xe['under_triage']['under_triage_any']:.1%}", f"{td['under_triage']['under_triage_any']:.1%} / {te['under_triage']['under_triage_any']:.1%}"]],
      0.5, 1.6, 12.3, 3.0, [4.0, 4.2, 4.1], 16)
bullets(s, ["Intervals overlap: no superiority claim. One seed, one configuration.", "Exposed partitions; no sealed test; exploratory only."], 0.6, 5.0, 12.1, 1.8, 18)

s = slide(13, "Working prototypes (two separate tracks)",
    "There are two applications and they are not one system. Track A is the Streamlit research prototype: input validation, a rule-based red-flag screen, a TF-IDF classifier that abstains at low confidence, "
    "and an untrained XLM-R demonstration path. Track B is FastAPI plus React for English emergency-department text with LightGBM. Neither loads the fine-tuned XLM-R checkpoint. "
    "In the demo I will show Track A. Track A also has a newly added AI-assisted Response Explanation. It sits after the classifier and the red-flag screen and only explains their output: the original prediction is shown separately and cannot be changed by it. "
    "By default it is a deterministic offline template generator in English, Hindi and Hinglish; it is not a generative AI. Optionally, with an API key and the user's consent, an Anthropic model may add one restatement line of the complaint to the first section. "
    "It cannot touch the urgency label, the red flags or the emergency warning. I did not have an API key, so the live provider call has not been verified. The Hindi and Hinglish templates have not been reviewed by native speakers. "
    "This is an interface feature outside the evaluated experiments: it changes no reported metric and shows no clinical benefit.", "Two separate systems; neither loads the fine-tuned checkpoint")
box(s, 0.45, 1.55, 6.1, 0.5, "Track A: Streamlit research prototype", 20, True, TEAL)
A = [("Input", ["validation: empty, too short,", "over 500 chars"], TEAL), ("Red-flag screen", ["rule-based keywords", "NOT machine learning"], RED),
     ("TF-IDF classifier", ["HX baseline, abstains", "if p < 0.35"], TEAL), ("XLM-R tabs", ["UNTRAINED step-0 checkpoint", "mechanics only"], GREY)]
for i, (t, body, col) in enumerate(A):
    r, c = divmod(i, 2); card(s, 0.45 + c * 3.1, 2.15 + r * 1.7, 2.95, 1.5, t, body, col, 17, 14)
box(s, 6.9, 1.55, 6.0, 0.5, "Track B: FastAPI + React (separate system)", 20, True, TEAL)
B = [("React SPA", ["browser front end", "frontend/dist"], TEAL), ("FastAPI", ["/api/health, /map,", "/search, /predict"], TEAL),
     ("LightGBM", ["English ED text + vitals", "ESI 1-5, conformal threshold"], TEAL), ("Hindi / Hinglish", ["lexicon re-rendering", "NOT multilingual inference"], GREY)]
for i, (t, body, col) in enumerate(B):
    r, c = divmod(i, 2); card(s, 6.9 + c * 3.05, 2.15 + r * 1.7, 2.95, 1.5, t, body, col, 17, 14)
box(s, 0.45, 5.65, 12.4, 0.6, "The fine-tuned XLM-R is loaded by neither app. Run: streamlit run prototype/app.py (localhost:8791).", 17, True, RED)
box(s, 0.45, 6.3, 12.4, 0.6, "Track A also has a UI-only Response Explanation layer (template offline; optional LLM restatement, live call unverified; not evaluated). Diagrams: diagrams/*.drawio", 14, False, GREY)

s = slide(14, "Challenges, limitations and error analysis",
    "Main failures. Under-triage of 30 percent. XLM-R predicted U1, the most urgent class, for 66 of 160 insufficient-information documents, all from three families, mostly third-person wording; "
    "that is a hypothesis, not a tested cause. Data are synthetic and unreviewed by clinicians or native speakers. Partitions are exposed. "
    "For the new explanation layer: the optional LLM call was never run against a real provider, and its Hindi and Hinglish templates have no native-speaker review.")
bullets(s, ["Under-triage: 30.0% (XLM-R) and 35.7% (TF-IDF) of urgent eval documents predicted less urgent.",
            "66 of 160 INSUFF documents predicted U1 by XLM-R; all from 3 families, mostly third-person wording (hypothesis, no ablation).",
            "U2 and U3 confuse each other (XLM-R: 83 of 284 U2 to U3; 101 of 324 U3 to U2).",
            "Synthetic AI-authored data; lexicon-derived labels; no clinician or native-speaker review.",
            "Exposed partitions, one seed, overlapping intervals; cross-language generalisation not established.",
            "Response Explanation layer: live LLM call unverified (no key); Hindi/Hinglish templates not native-reviewed; not part of the evaluated experiments."], size=17)

s = slide(15, "Future scope",
    "Next steps in priority order: a sealed evaluation set, clinician and native-speaker review, several seeds, and a cross-language transfer test. "
    "Integration of any model into an application only after those. I do not claim these are done.")
bullets(s, ["Sealed, untouched evaluation set from independent authors.",
            "Clinician review of labels and native-speaker review of Hindi and Hinglish text.",
            "Multiple seeds and a clean re-run; ablation of the third-person wording hypothesis.",
            "Cross-language transfer test (train on one form, test on another).",
            "Only then: integrate a checkpoint into the prototype."], size=19)

s = slide(16, "Conclusion",
    "In conclusion: a research test-bed with honest results. A documented synthetic dataset, a baseline, and one exploratory fine-tuned run. The numbers are 0.489 and 0.537 for TF-IDF and 0.525 and 0.625 for XLM-R, "
    "with overlapping intervals. It under-triages and is not clinically validated. The main contribution is the audited methodology and the corrected record of earlier claims.")
bullets(s, ["Rebuilt a legacy proposal into a documented, audited research test-bed.",
            "TF-IDF 0.489 / 0.537; XLM-R 0.525 / 0.625 (dev / eval macro-F1); intervals overlap.",
            "Both under-triage (35.7% and 30.0%); neither is safe for patient care.",
            "Contribution: methodology, corrected claims and reproducible evidence, not a deployable product.",
            "Thank you. Questions?"], size=20)

out = HERE / "MediTriageAI_Final_Viva_Presentation.pptx"; prs.save(out); print("saved", out, len(prs.slides))
with open(HERE / "VIVA_PRESENTATION_SCRIPT.md", "w", encoding="utf-8") as f:
    f.write("# Viva presentation script (speaker notes, ~12 minutes)\n\nThe same text is in the PPTX speaker notes.\n\n")
    for n, t, no in SCRIPT: f.write(f"## Slide {n}: {t}\n{no}\n\n")
