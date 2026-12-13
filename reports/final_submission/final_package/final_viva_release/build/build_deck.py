"""Build MediTriageAI_Final_Research_Viva.pptx (python-pptx). Metrics are read from the result files.
Run from the repo root: python reports/final_submission/final_package/final_viva_release/build/build_deck.py
"""
import json, os
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 5))
REL = os.path.join(ROOT, "reports", "final_submission", "final_package", "final_viva_release")
def F(n):
    p = os.path.join(REL, "figures", n)
    return p if os.path.exists(p) else os.path.join(REL, "diagrams", n)   # draw.io-derived PNGs live in diagrams/
def J(p):
    with open(os.path.join(ROOT, p), encoding="utf-8") as f: return json.load(f)
hxe, hxd = J("results/xlmr_base_hx_urgency/metrics_eval.json"), J("results/xlmr_base_hx_urgency/metrics_dev.json")
X, T, Xd, Td = hxe["xlmr_base_finetuned"], hxe["tfidf_word"], hxd["xlmr_base_finetuned"], hxd["tfidf_word"]

NAVY, TEAL, AMBER, RED, GREY, LIGHT, INK = (RGBColor(0x1F, 0x3A, 0x5F), RGBColor(0x2A, 0x9D, 0x8F), RGBColor(0xE9, 0xA2, 0x3B), RGBColor(0xC8, 0x55, 0x3D),
                                            RGBColor(0x8A, 0x94, 0xA6), RGBColor(0xEE, 0xF2, 0xF7), RGBColor(0x22, 0x2B, 0x38))
WHITE = RGBColor(255, 255, 255)
STREAM_COL = {"A": AMBER, "B": GREY, "C": TEAL, "D": RGBColor(0x3E, 0x6F, 0xA8), "All": INK}

prs = Presentation(); prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
state = {"n": 0}

def tb(slide, x, y, w, h, text="", size=18, bold=False, color=INK, align=None, anchor=None, font="Calibri"):
    s = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)); tf = s.text_frame; tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.05)
    if anchor: tf.vertical_anchor = anchor
    p = tf.paragraphs[0]; r = p.add_run(); r.text = text; r.font.size = Pt(size); r.font.bold = bold; r.font.color.rgb = color; r.font.name = font
    if align: p.alignment = align
    return s

def bullets(slide, x, y, w, h, items, size=18, color=INK, gap=6):
    s = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)); tf = s.text_frame; tf.word_wrap = True
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph(); p.space_after = Pt(gap)
        if isinstance(it, tuple):
            r = p.add_run(); r.text = "▪ " + it[0] + " "; r.font.bold = True; r.font.size = Pt(size); r.font.color.rgb = NAVY; r.font.name = "Calibri"
            r2 = p.add_run(); r2.text = it[1]; r2.font.size = Pt(size); r2.font.color.rgb = color; r2.font.name = "Calibri"
        else:
            r = p.add_run(); r.text = "▪ " + it; r.font.size = Pt(size); r.font.color.rgb = color; r.font.name = "Calibri"
    return s

def rect(slide, x, y, w, h, fill, line=None, shape=MSO_SHAPE.RECTANGLE):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h)); s.fill.solid(); s.fill.fore_color.rgb = fill
    if line is None: s.line.fill.background()
    else: s.line.color.rgb = line
    s.shadow.inherit = False
    return s

def new(title, stream="All", notes="", subtitle=None):
    state["n"] += 1
    s = prs.slides.add_slide(BLANK)
    rect(s, 0, 0, 13.333, 0.95, NAVY)
    tb(s, 0.5, 0.12, 10.9, 0.75, title, size=28, bold=True, color=WHITE, anchor=MSO_ANCHOR.MIDDLE)
    chip = rect(s, 11.55, 0.27, 1.3, 0.42, STREAM_COL.get(stream, INK) if stream != "All" else GREY, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    tf = chip.text_frame; tf.paragraphs[0].alignment = PP_ALIGN.CENTER
    r = tf.paragraphs[0].add_run(); r.text = ("Stream " + stream) if stream != "All" else "Overview"; r.font.size = Pt(14); r.font.bold = True; r.font.color.rgb = WHITE
    if subtitle: tb(s, 0.5, 1.05, 12.3, 0.5, subtitle, size=17, color=GREY)
    tb(s, 0.5, 7.08, 9.5, 0.3, "MediTriageAI research prototype. Not a medical device. Not clinically validated.", size=10, color=GREY)
    tb(s, 12.0, 7.08, 0.9, 0.3, str(state["n"]), size=10, color=GREY, align=PP_ALIGN.RIGHT)
    s.notes_slide.notes_text_frame.text = notes
    return s

def pic(slide, name, x, y, w=None, h=None):
    kw = {}
    if w: kw["width"] = Inches(w)
    if h: kw["height"] = Inches(h)
    return slide.shapes.add_picture(F(name), Inches(x), Inches(y), **kw)

def table(slide, x, y, w, rows, col_w, size=13, row_h=0.4, header=True):
    nr, nc = len(rows), len(rows[0])
    gt = slide.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(w), Inches(row_h * nr)); t = gt.table
    for j, cw in enumerate(col_w): t.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        t.rows[i].height = Inches(row_h)
        for j, v in enumerate(row):
            c = t.cell(i, j); c.text = ""; p = c.text_frame.paragraphs[0]; r = p.add_run(); r.text = str(v); r.font.size = Pt(size); r.font.name = "Calibri"
            c.margin_left = c.margin_right = Inches(0.06); c.margin_top = c.margin_bottom = Inches(0.03); c.vertical_anchor = MSO_ANCHOR.MIDDLE
            c.fill.solid()
            if header and i == 0:
                c.fill.fore_color.rgb = NAVY; r.font.color.rgb = WHITE; r.font.bold = True
            else:
                c.fill.fore_color.rgb = LIGHT if i % 2 == 0 else WHITE; r.font.color.rgb = INK
    return t

def callout(slide, x, y, w, h, title, text, fill=RGBColor(0xFB, 0xE9, 0xE5), edge=RED, size=15):
    rect(slide, x, y, w, h, fill, line=edge)
    s = slide.shapes.add_textbox(Inches(x + .1), Inches(y + .05), Inches(w - .2), Inches(h - .1)); tf = s.text_frame; tf.word_wrap = True; tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]; r = p.add_run(); r.text = title + " "; r.font.bold = True; r.font.size = Pt(size); r.font.color.rgb = edge; r.font.name = "Calibri"
    r2 = p.add_run(); r2.text = text; r2.font.size = Pt(size); r2.font.color.rgb = INK; r2.font.name = "Calibri"

# =========================================================== 1 title
state["n"] += 1
s = prs.slides.add_slide(BLANK); rect(s, 0, 0, 13.333, 7.5, NAVY); rect(s, 0.6, 3.55, 2.2, 0.07, AMBER)
tb(s, 0.6, 1.2, 12, 1.2, "MediTriageAI", size=60, bold=True, color=WHITE)
tb(s, 0.6, 2.35, 12, 1.1, "Complete Research, Experimental Evaluation and System Development", size=30, color=WHITE)
tb(s, 0.6, 3.85, 12, 0.6, "Four research streams, six months, one honest evaluation", size=22, color=RGBColor(0xC9, 0xD6, 0xE8))
tb(s, 0.6, 5.0, 12, 0.5, "Rohan Bhutani  |  B.Tech CSE, Graphic Era  |  Final viva, 14 December 2026", size=18, color=WHITE)
tb(s, 0.6, 6.5, 12, 0.5, "Research prototype for education and research. Not a medical device. Not clinically validated.", size=14, color=RGBColor(0xC9, 0xD6, 0xE8))
s.notes_slide.notes_text_frame.text = ("Say: Good morning. My project is MediTriageAI. Over six months it became four separate research streams, not one app. "
    "I will show a live demo of one stream, present a larger real-data study as my main experimental contribution, and be open about experiments that failed. "
    "Everything is research. Nothing here is clinically validated.")

# =========================================================== 2 problem
s = new("Problem and motivation", "All", notes=(
    "Say: Triage decides who is seen first. Under-triage, calling a critical patient less urgent, is the dangerous error. Many Indian patients write in Hindi, Romanized Hindi or Hinglish, "
    "but public triage data is mostly English. I asked two questions: how far can multilingual and multimodal models go, and how can an evaluator tell a trustworthy result from a convenient one? "
    "The second question ended up shaping the whole project."))
bullets(s, 0.6, 1.4, 7.4, 5.4, [("Triage:", "assign urgency before a full assessment."),
    ("Dangerous error:", "under-triage (a critical case rated as less urgent)."),
    ("Language gap:", "patients write Hindi, Romanized Hindi, Hinglish; public data is mostly English."),
    ("Question 1:", "how far do multilingual and multimodal models go?"),
    ("Question 2:", "how do we tell a trustworthy result from a convenient one?")], size=22, gap=14)
rect(s, 8.5, 1.5, 4.3, 4.9, LIGHT, line=NAVY)
tb(s, 8.7, 1.65, 3.9, 0.6, "What this is", size=20, bold=True, color=NAVY)
bullets(s, 8.7, 2.25, 3.9, 4.0, ["A research programme with audited results", "Working demo (Stream C)", "Honest negative findings"], size=17)
tb(s, 8.7, 4.35, 3.9, 0.5, "What this is not", size=20, bold=True, color=RED)
bullets(s, 8.7, 4.9, 3.9, 1.5, ["A clinical tool", "Validated or deployable"], size=17)

# =========================================================== 3 roadmap
s = new("Six-month research roadmap", "All", notes=(
    "Say: These are the dated milestones I can document. July: model zoo and the E-PATH architecture. August: a forensic audit found the big dataset was 99.63 percent English, which reset the multilingual work. "
    "September: a transformer on real ED data collapsed. Late November to December: the real-data TriageSafe studies, the Yale replication with a frozen protocol, then the controlled multilingual HX dataset and its XLM-R run. "
    "On 13 December I removed third-party dataset copies from the public repository."))
pic(s, "RESEARCH_ROADMAP.png", 1.4, 1.25, w=10.5)
tb(s, 0.7, 5.95, 12, 0.9, "Each failure changed the plan: the forensic audit (14 Aug) is why the controlled multilingual set (Stream C) exists.", size=20, color=NAVY, bold=True)

# =========================================================== 4 streams
s = new("Four research streams", "All", notes=(
    "Say: There are four separate streams. A is the original model zoo. B is a new architecture that was implemented but only smoke-trained. C is a synthetic multilingual dataset with a trained XLM-R and the live demo. "
    "D is the real-data study with 48 checkpoints. They are not one model. I never combine their metrics, and the app only shows stream C."))
pic(s, "FOUR_STREAMS_OVERVIEW.png", 2.1, 1.05, w=9.1)
tb(s, 0.6, 6.45, 12.2, 0.6, "Viva order: C live demo  >  D main experimental contribution  >  A negative findings  >  B architecture research", size=17, bold=True, color=NAVY, align=PP_ALIGN.CENTER)

# =========================================================== 5 A zoo
s = new("Stream A: model zoo and baselines", "A", notes=(
    "Say: Stream A compared classical baselines with four multilingual transformers on an MTSamples-derived task: 13 departments and 5 severity levels. "
    "The classical models reached specialist macro-F1 around 10 percent. In the 25 July run the transformers reached 0.11 to 0.31 on specialists. "
    "Be careful: severity labels came from regex rules, so the high severity scores are not clinical performance. The labels 'XLM-R large' and 'IndicBERT' are really xlm-roberta-base and MuRIL. "
    "Pretrained loading for this run is inferred, not logged, and only a step-zero XLM-R checkpoint survives."))
pic(s, "a_zoo.png", 0.4, 1.25, w=7.6)
bullets(s, 8.2, 1.4, 4.8, 5.4, [("Data:", "MTSamples-derived, 13 departments x 5 severity, test n=1,999."),
    ("Baselines:", "LR 10.40, SVM 11.01, RF 8.26 specialist macro-F1 (%)."),
    ("Zoo (07-25):", "XLM-R base 0.305, DistilBERT 0.255, mBERT 0.246, MuRIL 0.110."),
    ("Caveat:", "severity labels are regex-derived."),
    ("Caveat:", "no epochs, seeds or paired statistics stored.")], size=16, gap=8)

# =========================================================== 6 A negatives
s = new("Stream A: negative findings and corrections", "A", notes=(
    "Say: This is where I learned the most. Early runs used tiny random stand-ins, not pretrained models, so they are invalid. "
    "A slicing bug made the first 3,000 training rows 80.6 percent SURGERY with 8 empty classes; the headline 2.81 percent came from that bug. After the fix the SVM beat mBERT, 17.84 versus 3.68, p about 1e-5. "
    "A leakage audit found 27 to 28 percent of top features overlapped the regex that made the severity labels. The clinician subset used regex output, not clinicians. "
    "And a forensic audit showed the large dataset was 99.63 percent English and the multilingual augmentation never ran."))
pic(s, "a_corrections.png", 0.4, 1.25, w=7.4)
bullets(s, 8.0, 1.35, 5.0, 5.6, [("Random stand-ins (A02):", "invalid as transformer evidence."),
    ("Slicing bug (A03):", "80.6% SURGERY, 8 empty classes; headline wrong."),
    ("Corrected (A04):", "SVM 17.84 vs mBERT 3.68 F1, p = 1.03e-5."),
    ("Leakage (A07):", "27-28% of top features overlap the label regex."),
    ("Labels (A08):", "'clinician' subset was regex output."),
    ("Forensic (A10):", "99.63% English; augmentation never ran.")], size=15, gap=7)

# =========================================================== 7 B arch
s = new("Stream B: E-PATH-CO-REASON architecture", "B", notes=(
    "Say: E-PATH-CO-REASON wraps an XLM-R encoder with modules that imitate staged reading: a Clinical Evidence Synthesizer splitting the complaint into symptom, anatomical, temporal and systemic aspects; "
    "a Reasoning Router using Gumbel-softmax; Clinical Thought Blocks; dual heads for specialist and severity; a consistency projection and a confidence framework. "
    "AMCO balances the losses. All of this is implemented in code with unit tests. That is implementation, not successful training."))
pic(s, "EPATH_CO_REASON_ARCHITECTURE.png", 2.55, 1.1, w=8.2)
bullets(s, 0.7, 5.95, 12, 1.0, [("Code:", "models/emergent_path_triage/ (dces, dcrr, ctb, heads, dcp, dccf, amco). Unit tests exist; unit tests are not training evidence.")], size=17)

# =========================================================== 8 B status
s = new("Stream B: AMCO and implementation status", "B", notes=(
    "Say: AMCO, Adaptive Multi-Task Clinical Optimization, has two implemented strategies: static weights and homoscedastic uncertainty weighting. DWA and GradNorm appear in the config validation but are not implemented, and anything else silently falls back to static. "
    "The July ablation of 30 runs actually ran the AMCO arm as static, so it tells us nothing about AMCO. Local training was smoke scale, 800 rows and 25 steps. "
    "A claimed DGX run with specialist F1 0.8139 has no checkpoint or logs on disk, so I do not present it as a result."))
table(s, 0.5, 1.3, 6.6, [["Component", "Implemented", "Trained", "Evidence"],
    ["E-PATH modules", "Yes", "Smoke only", "F1 0.03-0.05"],
    ["AMCO STATIC / HOMOSC.", "Yes", "Smoke only", "No effect seen"],
    ["AMCO DWA / GRADNORM", "No", "No", "Not in code"],
    ["DGX 10-epoch run", "n/a", "CLAIMED", "No artifacts"]], [2.4, 1.3, 1.4, 1.5], size=13, row_h=0.55)
callout(s, 0.5, 4.3, 6.6, 1.9, "Implementation is not training.", "The DGX numbers (specialist F1 0.8139) are claimed-only and are not reported as results.")
pic(s, "b_ablation.png", 7.3, 1.3, w=5.7)
tb(s, 7.3, 5.2, 5.7, 1.0, "30 runs, about 114 validation rows. The AMCO arm ran as STATIC. Differences are within seed variation.", size=14, color=GREY)

# =========================================================== 9 C dataset
s = new("Stream C: MEDiTRIAGEAI-HX multilingual dataset", "C", notes=(
    "Say: After the forensic audit I built HX, a controlled multilingual urgency dataset. It is synthetic and AI-authored, with no real patient text and no clinician or native-speaker review. "
    "367 scenarios from 86 concept families, each rendered in English, Hindi, Romanized Hindi and Hinglish, 4,892 documents. Labels come from a frozen rule before wording. "
    "The key design decision is the family-level split: 45, 16 and 25 families for train, dev and eval, so paraphrases and language variants never cross partitions. "
    "All partitions are exposed, there is no sealed test, and shortcut audits showed wording cues I had to reduce."))
table(s, 0.5, 1.3, 6.3, [["Item", "HX v1.2"], ["Scenarios / families", "367 / 86"], ["Documents", "4,892"], ["Languages", "EN, Hindi, Romanized, Hinglish"],
    ["Classes", "U1-U5, INSUFF, OOS"], ["Split (S2, families)", "45 / 16 / 25"], ["Docs train/dev/eval", "2,532 / 956 / 1,404"], ["Authorship", "AI-authored, synthetic"]], [2.6, 3.7], size=14, row_h=0.5)
bullets(s, 7.1, 1.3, 5.9, 5.2, [("Split by family:", "no paraphrase or language variant crosses partitions."),
    ("Shortcut audit:", "wording cues found (observer wording marked U1 in 85% of v1.0); reduced, not removed."),
    ("Counterfactuals:", "fix one shortcut alone, create another (reverse-confounded)."),
    ("Exposed:", "all partitions inspected; no sealed test.")], size=17, gap=9)
callout(s, 7.1, 5.3, 5.9, 1.2, "No clinician or native-speaker review.", "Results are development diagnostics.", fill=RGBColor(0xFD, 0xF1, 0xDC), edge=AMBER, size=15)

# =========================================================== 10 C baseline
s = new("Stream C: baseline comparison", "C", notes=(
    "Say: First the baselines. Word TF-IDF with logistic regression gives macro-F1 0.489 on dev and 0.537 on eval, with under-triage of 27.9 and 35.7 percent. "
    "Majority, structure-only and character TF-IDF baselines were also run. The point of the baseline is honesty: any transformer result has to be compared with this."))
table(s, 0.5, 1.4, 7.2, [["Word TF-IDF + LR", "dev", "eval"],
    ["macro-F1", f"{Td['macro_f1_present_classes']:.3f}", f"{T['macro_f1_present_classes']:.3f}"],
    ["accuracy", f"{Td['accuracy']:.3f}", f"{T['accuracy']:.3f}"],
    ["under-triage", f"{Td['under_triage']['under_triage_any']*100:.1f}%", f"{T['under_triage']['under_triage_any']*100:.1f}%"],
    ["eval 95% CI", "", f"{T['macro_f1_ci95_family_bootstrap'][0]:.3f}-{T['macro_f1_ci95_family_bootstrap'][1]:.3f}"]], [3.2, 2.0, 2.0], size=16, row_h=0.6)
bullets(s, 0.6, 4.7, 7.0, 2.2, [("Model:", "word TF-IDF + logistic regression (trained, in the live demo)."),
    ("Also run:", "majority, structure-only, character TF-IDF."),
    ("Purpose:", "the bar any transformer must beat.")], size=16)
pic(s, "c_by_language.png", 8.0, 1.3, w=5.0)
tb(s, 8.0, 4.75, 5.0, 1.4, "Eval macro-F1 by language, 351 docs per variant. The TF-IDF baseline is weakest on Hindi (0.477 on eval).", size=14, color=GREY)

# =========================================================== 11 C xlmr
s = new("Stream C: XLM-R training methodology", "C", notes=(
    "Say: I fine-tuned xlm-roberta-base for 7-class urgency on the CPU for three epochs, learning rate 2e-5, batch 16, max length 64, with class-weighted cross-entropy and frozen word embeddings. "
    "85.65 million of 278 million parameters were trainable. It took about 36 minutes. It is one run, seed 20261214 in the config, and I selected epoch 3 on dev. "
    "The checkpoint is 1.1 GB, git-ignored, and its SHA-256 starting be8086 is checked by the app before it loads. It uses the original XLM-R vocabulary, no injected tokens."))
table(s, 0.5, 1.3, 7.3, [["Setting", "Value"], ["Model", "xlm-roberta-base, 7 classes"], ["Hardware", "CPU, about 36 min"], ["Schedule", "3 epochs, lr 2e-5, batch 16"],
    ["Max length", "64 tokens"], ["Loss", "weighted cross-entropy"], ["Embeddings", "word embeddings frozen"], ["Trainable params", "85,650,439 / 278,049,031"],
    ["Runs", "1 seed (20261214)"], ["Checkpoint SHA-256", "be8086677b83...5246372"]], [2.6, 4.7], size=14, row_h=0.46)
pic(s, "c_training_curve.png", 8.1, 1.3, w=4.9)
tb(s, 8.1, 4.4, 4.9, 1.6, "Dev macro-F1 rises 0.426, 0.499, 0.526 over three epochs. Epoch 3 was selected on dev.", size=15, color=INK)

# =========================================================== 12 C results
s = new("Stream C: results and error analysis", "C", notes=(
    "Say: XLM-R reaches macro-F1 0.525 on dev and 0.625 on eval, TF-IDF 0.489 and 0.537. But the 95 percent intervals overlap, 0.508 to 0.706 against 0.415 to 0.609, so I cannot claim XLM-R is better. "
    "The important number is under-triage: XLM-R rates 30 percent of truly urgent eval documents, U1 or U2, as U3 to U5. Also 66 of 160 insufficient-information documents were pushed to U1. "
    "So neither model is a safe triage component. Romanized Hindi is the weakest variant."))
pic(s, "c_confusion_eval.png", 0.4, 1.2, w=5.6)
table(s, 6.3, 1.3, 6.6, [["", "TF-IDF", "XLM-R"], ["dev macro-F1", f"{Td['macro_f1_present_classes']:.3f}", f"{Xd['macro_f1_present_classes']:.3f}"],
    ["eval macro-F1", f"{T['macro_f1_present_classes']:.3f}", f"{X['macro_f1_present_classes']:.3f}"],
    ["eval 95% CI", f"{T['macro_f1_ci95_family_bootstrap'][0]:.3f}-{T['macro_f1_ci95_family_bootstrap'][1]:.3f}", f"{X['macro_f1_ci95_family_bootstrap'][0]:.3f}-{X['macro_f1_ci95_family_bootstrap'][1]:.3f}"],
    ["under-triage dev/eval", f"{Td['under_triage']['under_triage_any']*100:.1f}/{T['under_triage']['under_triage_any']*100:.1f}%", f"{Xd['under_triage']['under_triage_any']*100:.1f}/{X['under_triage']['under_triage_any']*100:.1f}%"]], [2.7, 1.9, 2.0], size=14, row_h=0.5)
callout(s, 6.3, 4.0, 6.6, 1.15, "Intervals overlap.", "The data do not show that XLM-R beats TF-IDF.", fill=RGBColor(0xFD, 0xF1, 0xDC), edge=AMBER, size=15)
bullets(s, 6.3, 5.25, 6.7, 1.8, [("Under-triage:", "30.0% of urgent eval docs predicted U3-U5."), ("INSUFF:", "66 of 160 predicted U1 (recall 0.50)."), ("Weakest language:", "Romanized Hindi (0.549).")], size=15, gap=4)

# =========================================================== 13 C embedding
s = new("Stream C: embedding and vocabulary research", "C", notes=(
    "Say: Careful, this slide is about the legacy model, not the fine-tuned one. An earlier experiment injected 39 new tokens into XLM-R. I exported 48 embedding rows from the untrained step-zero checkpoint. "
    "Of 39 injected tokens, 31 distinct vectors remain; the index records 32 unanchored tokens holding only 26 distinct vectors. These are initialisation rows, not learned meaning. "
    "The fine-tuned HX model uses the original vocabulary with frozen word embeddings, so these rows say nothing about it."))
pic(s, "c_embedding_custom_tokens.png", 0.5, 1.25, w=5.6)
bullets(s, 6.5, 1.4, 6.5, 3.6, [("Legacy experiment:", "39 injected tokens in a step-0 XLM-R-base checkpoint."), ("Finding:", "31 distinct vectors among the 39 (index: 32 unanchored tokens hold 26)."),
    ("Meaning:", "untrained initialisation rows, no learned semantics.")], size=17, gap=10)
callout(s, 6.5, 4.9, 6.5, 1.6, "Do not mix.", "The fine-tuned HX model uses the original vocabulary, frozen word embeddings and no injected tokens.", fill=RGBColor(0xE8, 0xF4, 0xF2), edge=TEAL, size=16)

# =========================================================== 14 C demo
s = new("Stream C: live prototype demonstration", "C", notes=(
    "Say: This is the live demo. Start from the repository folder with the Streamlit command in my demo guide. Open section G, Live research demo, and use the built-in synthetic examples. "
    "First the red banner: research prototype. Then press the Emergency-style example: the keyword screen fires, independent of the model. Then the Hindi chest-pain example: the red flag fires but both models say U3. "
    "That is the point: follow the emergency warning, not the model, because under-triage is the main risk. Then sections D, E and H for evidence, embeddings and error analysis. "
    "Never say the screen is validated and never enable the optional AI step."))
table(s, 0.5, 1.3, 6.9, [["Workbench section", "Show"], ["G  Live research demo", "5 synthetic examples, TF-IDF + XLM-R"], ["D  XLM-R experiment lab", "config, curves, hashes"],
    ["C  Baseline experiments", "TF-IDF results"], ["E  Embedding laboratory", "legacy step-0 rows"], ["H  Error analysis and safety", "confusion matrix, under-triage"], ["I  Evidence library", "artifact catalogue"]], [3.2, 3.7], size=14, row_h=0.52)
bullets(s, 7.7, 1.3, 5.3, 4.2, [("Synthetic inputs only.", ""), ("Emergency-style:", "red-flag banner (rules, not ML)."), ("Hindi chest pain:", "red flag fires; models say U3."),
    ("Message:", "follow the warning, not the model.")], size=16, gap=8)
callout(s, 0.5, 5.2, 12.5, 1.3, "Live checkpoint:", "results/xlmr_base_hx_urgency/best_checkpoint.pt, loaded only if its SHA-256 matches manifest.json. Optional AI step: Gemini second opinion run once on 13 Dec (synthetic text), accuracy not evaluated.", fill=RGBColor(0xE8, 0xF4, 0xF2), edge=TEAL, size=15)

# =========================================================== 15 D design
s = new("Stream D: multimodal research design", "D", notes=(
    "Say: Stream D is my main experimental contribution, on real emergency data. D1 is an audited LightGBM on text embeddings plus vitals with a statistical rule, ALC-FS, to control critical under-triage. "
    "Critical AUROC was 0.873 on MIMIC test, 0.782 on MC-MED and 0.749 on NHAMCS. D2 is the multimodal study: eight architectures, three seeds, trained on MC-MED and tested externally on MIMIC-IV-ED with age removed. "
    "The credentialed data stays local; the repository holds only aggregate results."))
pic(s, "TRIAGESAFE_D2_FUSION_ARCHITECTURE.png", 1.0, 1.15, w=6.7)
table(s, 8.9, 1.3, 4.1, [["D1 critical AUROC", ""], ["MIMIC test", "0.873"], ["MC-MED", "0.782"], ["NHAMCS", "0.749"]], [2.4, 1.7], size=15, row_h=0.55)
bullets(s, 8.9, 3.8, 4.1, 3.0, ["MIMIC-IV-ED, MC-MED, NHAMCS, Yale", "Credentialed data stays local", "ESI labels are nurse-assigned (partly circular)"], size=16, gap=8)
bullets(s, 0.6, 5.0, 8.0, 1.9, [("D2:", "8 architectures x 3 seeds; train MC-MED, test external MIMIC-IV-ED (age removed)."), ("Inputs:", "MiniLM text embedding, 6 vitals, sex, arrival mode.")], size=19, gap=12)

# =========================================================== 16 D 48 ckpt
s = new("Stream D: the 48-checkpoint experiments", "D", notes=(
    "Say: Eight architectures times three seeds gives 24 checkpoints, plus 24 age-free versions, 48 in total. An independent audit re-ran all 48 and recomputed 72 metric sets; they reproduce exactly. "
    "The finding is clear: fusion beats a single modality. Concatenation beats text-only by 0.074 macro-F1 and vitals-only by 0.127. But my proposed gated model is not shown to beat plain concatenation, difference plus 0.003 with an interval that includes zero. "
    "Audit verdict: pass with limitations."))
pic(s, "d_arch_mcmed.png", 0.3, 1.2, w=8.4)
bullets(s, 8.9, 1.3, 4.2, 5.6, [("48 checkpoints:", "24 original + 24 age-free."), ("Audit:", "72 metric sets recomputed; 48/48 hashes match; max prob diff 1.8e-7."),
    ("Fusion wins:", "concat beats text (+0.074) and vitals (+0.127)."), ("Gate unproven:", "proposed vs concat +0.003 (CI includes 0)."), ("Verdict:", "PASS WITH LIMITATIONS.")], size=15, gap=7)

# =========================================================== 17 D ALC-FS / external
s = new("Stream D: ALC-FS and external validation", "D", notes=(
    "Say: This is the slide I want you to remember. On external MIMIC-IV-ED, with age removed, the models recover only 5 to 9 percent of critical cases at argmax, compared with 14 to 44 percent on MC-MED. "
    "65 to 77 percent of critical cases are under-triaged. Prevalence reweighting explains only about 0.02 of the drop, so the cause is unidentified. "
    "For ALC-FS, the guarantee holds in MC-MED, 0.96 falling to 0.92, but under hospital-year clustering it falls to 0.84 to 0.86 against a 0.90 target. The pre-registered Yale criterion of 0.88 was not met. "
    "These models are not clinically safe and I do not claim deployment readiness."))
pic(s, "d_external_undertriage.png", 0.3, 1.2, w=8.2)
callout(s, 8.7, 1.3, 4.3, 2.9, "External under-triage.", "Critical recall 0.05-0.09 on MIMIC (MC-MED 0.14-0.44). Under-triage 0.65-0.77. Macro-F1 drops 0.09-0.19.", size=15)
bullets(s, 8.7, 4.4, 4.3, 2.6, [("ALC-FS MC-MED:", "attainment 0.96 to 0.92."), ("Clustered NHAMCS:", "0.84-0.86 vs 0.90 target."), ("Yale:", "pre-set 0.88 criterion not met.")], size=14, gap=5)
tb(s, 0.5, 5.0, 8.0, 1.8, "Not clinically safe. No deployment claim.", size=26, bold=True, color=RED)

# =========================================================== 18 contributions
s = new("Cross-stream research contributions", "All", notes=(
    "Say: Across the streams the contributions are methodological. Evaluation validity decided conclusions: a slicing bug flipped a headline. Fusion helps while gating is unproven. Under-triage persists in every setting. "
    "Claims need artifacts: the DGX result is claimed-only, while Stream D is recomputed and hash-verified. And multilingual claims need multilingual data. I compare streams qualitatively only; I never pool metrics."))
table(s, 0.5, 1.35, 12.3, [["Theme", "Evidence", "Stream"],
    ["Evaluation validity decides conclusions", "Slicing bug flipped a headline; counterfactuals fixed one shortcut and created another", "A, C"],
    ["Fusion helps, gating unproven", "Concat beats single modalities in every seed; gate vs concat not shown", "D"],
    ["Under-triage persists", "HX 21.5% / 30.0%; D2 external 65-77%", "C, D"],
    ["Claims need artifacts", "DGX claimed-only; D2 recomputed and hash-verified", "B, D"],
    ["Multilingual claims need multilingual data", "10.23M-row set was 99.63% English; HX is controlled but AI-authored", "A, C"]], [3.9, 7.1, 1.3], size=15, row_h=0.8)

# =========================================================== 19 limitations
s = new("Limitations and scientific integrity", "All", notes=(
    "Say: I want to be explicit. HX is synthetic and AI-authored with no clinician or native-speaker review and all partitions exposed. XLM-R is a single seed. Stream A lacks stored seeds and most checkpoints. "
    "Stream B has no converged training evidence. Stream D external recall is far too low for safety use. The red-flag screen is not validated, and the AI second opinion ran once (13 Dec, synthetic text) with no accuracy test. "
    "On integrity: I removed third-party dataset copies from the public repository; older commits may still contain them because I did not rewrite history."))
bullets(s, 0.6, 1.35, 6.2, 5.6, [("C:", "synthetic, AI-authored; no clinician or native-speaker review; exposed partitions; 1 seed."), ("A:", "no stored seeds or paired statistics; most checkpoints missing."),
    ("B:", "no converged training evidence; DWA, GRADNORM not implemented."), ("D:", "external critical recall 0.05-0.09; ESI labels partly circular.")], size=21, gap=16)
bullets(s, 7.0, 1.35, 6.0, 5.6, [("Prototype:", "red-flag screen not validated; optional AI second opinion run once (13 Dec), accuracy not evaluated."), ("Data safety:", "third-party dataset copies removed from the public tree (13 Dec); older commits may still hold them."),
    ("No claims of:", "clinical validity, safety, generalisability or deployment readiness."), ("Credentialed data:", "stays local; aggregates only.")], size=21, gap=16)

# =========================================================== 20 conclusion
s = new("Conclusion and future research", "All", notes=(
    "Say: In conclusion: four separate streams, one working multilingual demo, one rigorous real-data study, and a clear record of what failed. The strongest results are methodological. "
    "Future work, not done here: clinician and native-speaker review of the HX data, a sealed held-out set with multiple seeds, the E-PATH ablation after the AMCO fix, and prospective clinician-supervised evaluation before any claim about use. Thank you."))
bullets(s, 0.6, 1.35, 6.3, 5.6, [("Delivered:", "documented four-stream programme, working demo, audited 48-checkpoint study."), ("Strongest results:", "methodological: artifacts, family and patient-level splits, independent recomputation, visible under-triage."),
    ("Not delivered:", "a clinically safe or deployable triage model.")], size=19, gap=14)
rect(s, 7.3, 1.45, 5.6, 4.9, LIGHT, line=NAVY); tb(s, 7.5, 1.55, 5.2, 0.5, "Future research (not done here)", size=20, bold=True, color=NAVY)
bullets(s, 7.5, 2.15, 5.2, 4.0, ["Clinician and native-speaker review of HX", "Sealed held-out set, multiple seeds", "E-PATH ablation after the AMCO fix", "Prospective, clinician-supervised evaluation"], size=17, gap=10)

# =========================================================== 21 backup metrics
s = new("Backup: key metrics (do not mix across streams)", "All", notes="Backup slide. Use only if asked for exact numbers. Streams are never combined.")
table(s, 0.4, 1.2, 12.5, [["Stream", "Result", "Value", "Source"],
    ["A", "Zoo specialist macro-F1 (07-25): XLM-R / mBERT / DistilBERT / MuRIL", "0.305 / 0.246 / 0.255 / 0.110", "EXPERIMENT_INDEX A05"],
    ["A", "A04 corrected: SVM vs mBERT specialist F1", "17.84 vs 3.68 (p 1.03e-5)", "A04"],
    ["B", "Smoke macro-F1 specialist / severity (B01, B02)", "0.027 / 0.197 ; 0.045 / 0.003", "B01, B02"],
    ["B", "DGX run (claimed-only)", "not reported", "B06"],
    ["C", "TF-IDF macro-F1 dev / eval", f"{Td['macro_f1_present_classes']:.3f} / {T['macro_f1_present_classes']:.3f}", "metrics_dev/eval.json"],
    ["C", "XLM-R macro-F1 dev / eval (CI)", f"{Xd['macro_f1_present_classes']:.3f} / {X['macro_f1_present_classes']:.3f} (0.508-0.706)", "metrics_dev/eval.json"],
    ["C", "XLM-R under-triage dev / eval", f"{Xd['under_triage']['under_triage_any']*100:.1f}% / {X['under_triage']['under_triage_any']*100:.1f}%", "metrics_dev/eval.json"],
    ["D1", "Critical AUROC MIMIC / MC-MED / NHAMCS", "0.873 / 0.782 / 0.749", "D01"],
    ["D2", "External MIMIC critical recall / under-triage (age-free)", "0.05-0.09 / 0.65-0.77", "summary_agefree.json"],
    ["D2", "Audit", "72 metric sets recomputed; 48/48 hashes", "08_FINAL_RESEARCH_READINESS.md"]], [0.9, 6.0, 3.3, 2.3], size=12, row_h=0.46)

# =========================================================== 22 backup checkpoints
s = new("Backup: checkpoints and evidence locations", "All", notes="Backup slide for checkpoint and evidence questions. Weights are local files, not in Git.")
table(s, 0.4, 1.2, 12.5, [["Checkpoint", "Status", "SHA-256 (start)"],
    ["HX XLM-R base (results/xlmr_base_hx_urgency/best_checkpoint.pt, 1.11 GB)", "TRAINED: CPU, 3 epochs, 1 seed", "be8086677b83"],
    ["Legacy XLM-R step-0 export (results/xlm_roberta_large/)", "UNTRAINED (epoch 0, step 0)", "4479b86db7eb"],
    ["E-PATH smoke checkpoint (800 rows, 25 steps)", "smoke scale only", "b9cb29469b60"],
    ["XLM-R on MIMIC-IV-ED (A09, 3.3 GB)", "trained 1 epoch; collapsed", "878cefa7ac6a"],
    ["TriageSafe D2: 24 original + 24 age-free (~1 MB each)", "TRAINED, 3 seeds; 48/48 hashes match audit", "see CHECKPOINT_MANIFEST.csv"],
    ["mBERT, DistilBERT, MuRIL (A05)", "NOT FOUND on disk", "n/a"],
    ["E-PATH DGX best_model.pt (B06)", "CLAIMED-ONLY; not on disk", "n/a"]], [6.6, 3.7, 2.2], size=13, row_h=0.5)
tb(s, 0.5, 5.4, 12.3, 1.5, "Evidence: EXPERIMENT_INDEX.csv (45 experiments), CHECKPOINT_MANIFEST.csv (58 rows), LITERATURE_INDEX.csv (63 rows), RESEARCH_ARCHIVE_INDEX.md, FINAL_RESEARCH_HANDOVER.md; full report in the same folder.", size=15, color=NAVY)

out = os.path.join(REL, "MediTriageAI_Final_Research_Viva.pptx"); prs.save(out); print("saved", out, "slides", len(prs.slides))
