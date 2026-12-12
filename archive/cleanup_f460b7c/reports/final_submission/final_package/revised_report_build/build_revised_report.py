"""Build the minimally revised internship report (DOCX) from the original page images + corrected chapters.
Usage: python build_revised_report.py <out.docx> <pages.json>
pages.json maps contents keys -> printed page numbers (written by assemble step; defaults to '00')."""
import sys, json, pathlib, re
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT, WD_TAB_LEADER, WD_BREAK, WD_LINE_SPACING
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

HERE = pathlib.Path(__file__).parent
PKG = HERE.parent
ASSETS = PKG / "document_build" / "assets"
DIAG = PKG / "diagrams"
OUT = sys.argv[1]
PAGES = json.loads(pathlib.Path(sys.argv[2]).read_text()) if len(sys.argv) > 2 else {}
FONT = "Times New Roman"

doc = Document()
st = doc.styles
def setfont(style, size, bold=None):
    style.font.name = FONT; style.font.size = Pt(size)
    rpr = style.element.get_or_add_rPr(); rf = rpr.find(qn("w:rFonts"))
    if rf is None: rf = OxmlElement("w:rFonts"); rpr.append(rf)
    for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"): rf.set(qn(a), FONT)
    if bold is not None: style.font.bold = bold
setfont(st["Normal"], 12)
st["Normal"].paragraph_format.space_after = Pt(0)
for name, size in (("Heading 1", 16), ("Heading 2", 14)):
    setfont(st[name], size, True); st[name].font.color.rgb = RGBColor(0, 0, 0)
    st[name].paragraph_format.keep_with_next = True

INLINE = re.compile(r"(\*\*.+?\*\*|\*[^*\n]+?\*)")
def runs(p, text, size=None):
    for part in INLINE.split(text):
        if not part: continue
        if part.startswith("**"): r = p.add_run(part[2:-2]); r.bold = True
        elif part.startswith("*") and len(part) > 2: r = p.add_run(part[1:-1]); r.italic = True
        else: r = p.add_run(part)
        if size: r.font.size = Pt(size)

def para(text, align=WD_ALIGN_PARAGRAPH.JUSTIFY, size=None, after=6, before=0, keep=False, line=18):
    p = doc.add_paragraph(); runs(p, text, size)
    pf = p.paragraph_format; pf.alignment = align; pf.space_after = Pt(after); pf.space_before = Pt(before)
    pf.line_spacing_rule = WD_LINE_SPACING.EXACTLY; pf.line_spacing = Pt(line)
    pf.keep_with_next = keep
    return p

def bullet(text, size=None):
    p = para("•\t" + text, size=size, after=4)
    pf = p.paragraph_format; pf.left_indent = Pt(29); pf.first_line_indent = Pt(-10)
    pf.tab_stops.add_tab_stop(Pt(29))
    return p

def numbered(n, text):
    p = para(f"{n}.\t" + text, after=3)
    pf = p.paragraph_format; pf.left_indent = Pt(29); pf.first_line_indent = Pt(-18); pf.tab_stops.add_tab_stop(Pt(29))

def chapter(num, title):
    h = doc.add_paragraph(); r = h.add_run(f"Chapter {num}"); r.bold = True; r.font.size = Pt(16)
    h.paragraph_format.space_after = Pt(14); h.paragraph_format.keep_with_next = True
    h.paragraph_format.page_break_before = True
    t = doc.add_heading(level=1); t.text = ""; rr = t.add_run(title); rr.font.size = Pt(18); rr.bold = True
    rr.font.name = FONT; rr.font.color.rgb = RGBColor(0, 0, 0)
    t.alignment = WD_ALIGN_PARAGRAPH.CENTER; t.paragraph_format.space_after = Pt(18)
    t.paragraph_format.keep_with_next = True

def section(num, title):
    h = doc.add_heading(level=2); h.text = ""
    r = h.add_run(f"{num}\t{title}" if num else title); r.bold = True; r.font.size = Pt(14); r.font.name = FONT
    r.font.color.rgb = RGBColor(0, 0, 0)
    h.paragraph_format.tab_stops.add_tab_stop(Pt(31)); h.paragraph_format.space_before = Pt(10)
    h.paragraph_format.space_after = Pt(6); h.paragraph_format.keep_with_next = True

def caption(text, size=11):
    p = para(f"**{text}**", align=WD_ALIGN_PARAGRAPH.CENTER, size=size, after=10, line=14)
    return p

def picture(path, cap, width_cm, alt):
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4); p.paragraph_format.space_after = Pt(4); p.paragraph_format.keep_with_next = True
    run = p.add_run(); run.add_picture(str(path), width=Cm(width_cm))
    run._r.xpath(".//wp:docPr")[0].set("descr", alt)
    caption(cap)

def equation(text, num):
    p = doc.add_paragraph(); pf = p.paragraph_format
    pf.tab_stops.add_tab_stop(Cm(7.65), WD_TAB_ALIGNMENT.CENTER); pf.tab_stops.add_tab_stop(Cm(15.28), WD_TAB_ALIGNMENT.RIGHT)
    pf.space_before = Pt(2); pf.space_after = Pt(8)
    def run(t, sub=False):
        r = p.add_run(t); r.font.name = "Cambria Math"; r.font.size = Pt(12)
        r._element.get_or_add_rPr().rFonts.set(qn("w:hAnsi"), "Cambria Math")
        if sub: r.font.subscript = True
    run("\t")
    for part in re.split(r"(_\([^)]*\)|_[A-Za-z0-9]+)", text):
        if part.startswith("_("): run(part[2:-1], True)
        elif part.startswith("_") and len(part) > 1: run(part[1:], True)
        elif part: run(part)
    run("\t" + num)

def rules_table(rows, widths_cm, size=10.5, align_first_left=True):
    t = doc.add_table(rows=len(rows), cols=len(rows[0])); t.alignment = WD_TABLE_ALIGNMENT.CENTER; t.autofit = False
    tblPr = t._tbl.tblPr
    b = OxmlElement("w:tblBorders")
    for edge, sz in (("top", 12), ("bottom", 12), ("insideH", 4)):
        e = OxmlElement(f"w:{edge}"); e.set(qn("w:val"), "single"); e.set(qn("w:sz"), str(sz)); e.set(qn("w:color"), "000000"); b.append(e)
    tblPr.append(b)
    for ri, row in enumerate(rows):
        tr = t.rows[ri]; trPr = tr._tr.get_or_add_trPr(); trPr.append(OxmlElement("w:cantSplit"))
        for ci, txt in enumerate(row):
            c = tr.cells[ci]; c.width = Cm(widths_cm[ci]); p = c.paragraphs[0]
            runs(p, f"**{txt}**" if ri == 0 else txt, size)
            p.paragraph_format.space_before = Pt(2); p.paragraph_format.space_after = Pt(2); p.paragraph_format.line_spacing = 1.0
    sp = doc.add_paragraph(); sp.paragraph_format.space_after = Pt(6)
    return t

def margins(sec, l, r, t, b, hd=0.5, ft=1.2):
    sec.page_width = Cm(21.0); sec.page_height = Cm(29.7)
    sec.left_margin, sec.right_margin, sec.top_margin, sec.bottom_margin = Cm(l), Cm(r), Cm(t), Cm(b)
    sec.header_distance, sec.footer_distance = Cm(hd), Cm(ft)

def blank_hf(sec):
    sec.footer.is_linked_to_previous = False; sec.header.is_linked_to_previous = False
    for p in sec.footer.paragraphs + sec.header.paragraphs:
        for r in list(p.runs): r._r.getparent().remove(r._r)

def facsimile(n, alt):
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(0); p.paragraph_format.line_spacing = 1.0
    run = p.add_run(); run.add_picture(str(ASSETS / f"orig_page{n:02d}.png"), width=Cm(19.6))
    run._r.xpath(".//wp:docPr")[0].set("descr", alt)

def pagebreak(): doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

def field(p, instr, size=12):
    def mk(kind=None, text=None, ins=None):
        r = p.add_run(); r.font.size = Pt(size); r.font.name = FONT
        if kind:
            fc = OxmlElement("w:fldChar"); fc.set(qn("w:fldCharType"), kind); r._r.append(fc)
        if ins is not None:
            it = OxmlElement("w:instrText"); it.set(qn("xml:space"), "preserve"); it.text = ins; r._r.append(it)
        if text is not None:
            t = OxmlElement("w:t"); t.text = text; r._r.append(t)
    mk("begin"); mk(ins=f" {instr} "); mk("separate"); mk(text="7"); mk("end")

# ====================================================== FRONT MATTER (original pages preserved)
s1 = doc.sections[0]; margins(s1, 0.7, 0.7, 0.5, 0.5, 0.2, 0.2); blank_hf(s1)
facsimile(1, "Original page 1: title page, reproduced unmodified from the original PDF"); pagebreak()
facsimile(2, "Original page 2: candidate's declaration, reproduced unmodified from the original PDF")

# regenerated contents page (same organisation as the original)
s2 = doc.add_section(WD_SECTION.NEW_PAGE); margins(s2, 3.17, 2.54, 3.0, 2.2); blank_hf(s2)
fp = s2.footer.paragraphs[0]; fp.alignment = WD_ALIGN_PARAGRAPH.CENTER; r = fp.add_run("2"); r.font.size = Pt(12)
h = doc.add_paragraph(); r = h.add_run("Contents"); r.bold = True; r.font.size = Pt(25); h.paragraph_format.space_after = Pt(26)
W = 15.28
def toc(level, num, title, key=None):
    p = doc.add_paragraph(); pf = p.paragraph_format
    pf.space_after = Pt(6 if level == 1 else 3); pf.space_before = Pt(6 if level == 1 else 0)
    if level == 0:   # front items
        r = p.add_run(title); r.bold = True
        pf.tab_stops.add_tab_stop(Cm(W), WD_TAB_ALIGNMENT.RIGHT); r2 = p.add_run("\t" + PAGES.get(key, "00")); r2.bold = True
    elif level == 1:
        pf.tab_stops.add_tab_stop(Cm(0.63)); pf.tab_stops.add_tab_stop(Cm(W), WD_TAB_ALIGNMENT.RIGHT)
        r = p.add_run(f"{num}\t{title}"); r.bold = True; r2 = p.add_run("\t" + PAGES.get(key, "00")); r2.bold = True
    else:
        pf.left_indent = Cm(0.63); pf.tab_stops.add_tab_stop(Cm(1.5)); pf.tab_stops.add_tab_stop(Cm(W), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
        p.add_run(f"{num}\t{title}\t" + PAGES.get(num, "00"))
toc(0, "", "Copy of Certificate", "cert"); toc(0, "", "Organizational Personnel Details", "pers"); toc(0, "", "Acknowledgment", "ack")
toc(1, "1", "About the Organization", "ch1"); toc(2, "1.1", "Overview"); toc(2, "1.2", "Core Domain and Tech Stack")
toc(1, "2", "Work Responsibilities", "ch2")
toc(1, "3", "Work Details: Multilingual Embeddings & Model Pipeline", "ch3")
for n, t in (("3.1", "System Architecture"), ("3.2", "Dataset Pipeline & Phonetic Preprocessing"), ("3.3", "Warm-Start Semantic Anchoring"),
             ("3.4", "Dual-Head Multi-Task Neural Network"), ("3.5", "Current Research Experiments: TF-IDF and XLM-RoBERTa"),
             ("3.6", "Application Prototypes"), ("3.7", "Error Analysis and Limitations")): toc(2, n, t)
toc(1, "4", "Skills Learned", "ch4"); toc(2, "4.1", "Technical Competencies"); toc(2, "4.2", "Professional & Research Skills")
toc(1, "5", "Conclusion", "ch5")
p = doc.add_paragraph(); r = p.add_run("References"); r.bold = True; p.paragraph_format.space_before = Pt(6)
p.paragraph_format.tab_stops.add_tab_stop(Cm(W), WD_TAB_ALIGNMENT.RIGHT); r2 = p.add_run("\t" + PAGES.get("refs", "00")); r2.bold = True

# preserved pages 4-7
s3 = doc.add_section(WD_SECTION.NEW_PAGE); margins(s3, 0.7, 0.7, 0.5, 0.5, 0.2, 0.2); blank_hf(s3)
facsimile(4, "Original page 4: copy of certificate, reproduced unmodified"); pagebreak()
facsimile(5, "Original page 5: organizational personnel details, reproduced unmodified"); pagebreak()
facsimile(6, "Original page 6: acknowledgment, reproduced unmodified"); pagebreak()
facsimile(7, "Original page 7: Chapter 1 About the Organization, reproduced unmodified")

# ====================================================== BODY (chapters 2-5, revised)
sb = doc.add_section(WD_SECTION.NEW_PAGE); margins(sb, 3.17, 2.54, 2.54, 2.2)
sb.footer.is_linked_to_previous = False; sb.header.is_linked_to_previous = False
pg = OxmlElement("w:pgNumType"); pg.set(qn("w:start"), "7"); sb._sectPr.find(qn("w:pgMar")).addnext(pg)
fp = sb.footer.paragraphs[0]; fp.alignment = WD_ALIGN_PARAGRAPH.CENTER; field(fp, "PAGE")

# ---- Chapter 2
chapter(2, "Work Responsibilities")
para("During the industrial internship under MLRG (15th June 2026 – 30th July 2026), my primary technical responsibilities included:", keep=True)
bullet("**Data Pipeline Engineering:** Ingesting, cleaning, and formatting colloquial Hinglish and English clinical text for training and evaluation. The legacy data and the later synthetic dataset are described in Section 3.2; the figure of 17,996 medical case logs quoted in the earlier version of this report could not be matched to any file.")
bullet("**Tokenizer Lookup Table Modification:** Extending the XLM-RoBERTa vocabulary matrix with Hinglish spelling variants (39 variant tokens in the implementation; Section 3.2).")
bullet("**Semantic Weight Anchoring:** Implementing warm-start weight copying in PyTorch so that each new spelling variant starts from the embedding of its canonical Hinglish spelling (Section 3.3).")
bullet("**Dual-Head Multi-Task Architecture:** Designing a dual-headed classification pipeline for specialist department routing (13 classes) and urgency severity (5 levels). Its accuracy could not be reproduced in a later audit (Section 3.4).")
bullet("**Live Dashboarding:** Building a low-overhead tracking display with the Python *rich* library (src/dashboard.py). It has not been used in a completed training run.")
bullet("**Baseline and Fine-Tuning Experiments:** Building and auditing a synthetic multilingual dataset (MEDiTRIAGEAI-HX) and comparing a TF-IDF baseline with a fine-tuned XLM-RoBERTa-base classifier (Section 3.5).")

# ---- Chapter 3
chapter(3, "Work Details: Multilingual Embeddings & Model Pipeline")
section("3.1", "System Architecture")
para("The framework originally proposed for **MediTriageAI** integrates data ingestion, tokenizer expansion, warm-start embedding alignment, shared encoder backbone extraction, and multi-task prediction heads [1]. Fig. 3.1 shows this design exactly as it appeared in the first version of this report. It is kept unchanged as the **proposed (historical) architecture**.")
picture(PKG / "original_extract" / "page09_img0_Im7.png", "Fig. 3.1 MediTriage End-to-End Multi-Task Architectural Pipeline (original proposed design, preserved unchanged)", 13.2,
        "Original Fig. 3.1 reproduced unmodified: proposed MediTriage multi-task architecture")
para("A later audit of the code and the saved files compared the implementation with this figure. Five details differ, and the sections below correct them: (i) 39 variant tokens were implemented instead of 7; (ii) the warm-start anchors are canonical Hinglish spellings, not English words such as *pain*; (iii) the two heads are single linear layers, not 768→256→ReLU networks; (iv) the specialist head has 13 classes, not 10; (v) no file with 15,996 training and 2,000 validation rows exists, and the configuration file uses batch size 32 rather than 8. The encoder (XLM-RoBERTa-base, 768-d), [CLS] pooling, MAX_LEN 64, two heads and joint loss were implemented as described.")
para("The dual-head model was never trained to a reportable result: its only checkpoint is an untrained export (epoch 0, step 0). The experiments reported in Section 3.5 use a simpler design, a single-task urgency classifier, and do not test the original dual-head proposal. Figure 3.3 (Section 3.6) shows what the prototype actually contains.")

section("3.2", "Dataset Pipeline & Phonetic Preprocessing")
para("The pipeline ingests informal clinical complaints written in Romanized Hindi (e.g., *“drd ho rha hai”*, *“bkar aa rha hai”*). Standard tokenizers fail by breaking these words into meaningless sub-word pieces: the unmodified XLM-RoBERTa tokenizer splits “drd” into “▁dr” + “d” and “bkar” into “▁b” + “kar”.")
para("**Legacy data.** The training text of the first version was not real patient messages. It was built from 4,999 public, de-identified medical transcriptions (MTSamples), each expanded into one English and three synthetic Hinglish-perturbed rows (19,996 raw rows), and cleaned to 16,030 rows (12,853 / 1,587 / 1,590 for training, validation and test) in data/processed/improved/. Department labels come from mapped specialty metadata. Severity labels come from a regular-expression heuristic, and 96.1% of the rows are S4. The earlier figure of 17,996 case logs could not be matched to any file.")
para("**Synthetic multilingual data (current).** Because real complaints in four language forms were not available, the work moved to MEDiTRIAGEAI-HX, a synthetic dataset written from 86 hand-authored concept families and rendered in English, Devanagari Hindi, Romanized Hindi and Hinglish. A label is fixed from each scenario specification before the text is written, so labels follow the authored lexicon. Automated checks were used; no clinician or native speaker reviewed the data. The split is by family, so all variants of one family stay in one partition (Table 3.1).", keep=False)
caption("Table 3.1 Datasets used in this work")
rules_table([["Dataset", "Content", "Size", "Status"],
             ["Legacy CSV files", "Synthetic Hinglish / English text", "4,593 + 13,779 rows (15,141 unique texts)", "Legacy, superseded"],
             ["Legacy processed", "MTSamples-derived, regex severity", "16,030 rows (12,853 / 1,587 / 1,590)", "Legacy, superseded"],
             ["HX v1.0", "Synthetic, 86 concept families", "367 scenarios, 1,468 texts", "Current, then extended (v1.1, v1.2)"],
             ["HX split S2 (v1.2)", "Train / development / evaluation families", "2,532 / 956 / 1,404 documents (45 / 16 / 25 families)", "Current; all partitions exposed, no sealed test"]],
            [3.2, 4.4, 4.8, 3.0], size=10)
para("The first version of this report stated that 7 custom phonetic tokens were injected into the XLM-RoBERTa lookup table:", keep=True)
equation("V_(new) = V_(base) ∪ {“drd”, “bkar”, “shans”, “bhut”, “darad”, “tabiyat”, “shikayat”}", "(3.1)")
para("The implementation (src/vocab_injection.py, driven by the variant table in src/hinglish_perturbation.py) initialises **39 variant tokens** (42 chunks planned), written as spelling variants of canonical words such as *nahin* and *nhi* for *nahi*. Only three of the seven listed words (*bhut*, *darad*, *tabiyat*) appear among them; *drd*, *bkar*, *shans* and *shikayat* do not. Equation (3.1) is therefore kept as the original proposal, and the 39-token list is what the code uses.")

section("3.3", "Warm-Start Semantic Anchoring")
para("Newly added tokens default to randomly initialised vectors. To prevent loss spikes, PyTorch weight cloning copies an existing, pre-trained embedding into the row of each new token. The first version of this report gave the anchors as *v*(drd) ← *v*(pain), *v*(bkar) ← *v*(fever) and *v*(shans) ← *v*(breath).")
para("The audit confirmed the mechanism: the function inject_vocabulary_and_init_embeddings clones the embedding of an anchor token into the new token. The anchors, however, are not English translations. Each variant is anchored to the **canonical Hinglish spelling of the same word**, for example:", keep=True)
equation("v(nahin) ← v(nahi)", "(3.2)")
para("The pain, fever and breath mappings were part of the proposal and were not implemented. No experiment measured whether warm-starting reduced loss spikes, so the benefit is a design expectation, not a result.")

section("3.4", "Dual-Head Multi-Task Neural Network")
para("The core network extracts a contextual representation from XLM-RoBERTa-base (d_model = 768) [1] using the [CLS] position and routes it to two independent classification heads. Each head is a single linear layer:", keep=True)
numbered(1, "**Specialist head (h_spec):** predicts **13** medical-department classes (CARDIO_PULM, ED, ENT_OPHTHALMO, GEN_MED, GI, NEURO, OBGYN, ONCOLOGY_HEME, ORTHO, PEDS, PSYCH, RENAL_URO, SURGERY). The earlier text gave 10 classes and a 768→256→ReLU design; neither matches the code.")
numbered(2, "**Severity head (h_sev):** predicts 5 triage urgency levels (S1–S5).")
para("The joint loss weights the two tasks with scalar weights. These are the defaults in src/model.py:", keep=True)
equation("L_(total) = 1.0 · L_(spec) + 1.2 · L_(sev)", "(3.3)")
para("**Legacy results.** The first version of this report quoted about 89.9% specialist accuracy and 88.0% severity accuracy. These figures **cannot be reproduced** and are not reported here as results. The only checkpoint is untrained; a 25-step checkpoint scores 0.185 (specialist) and 0.192 (severity) on 800 rows; and on the legacy validation split a majority-class guess already reaches 0.956 severity accuracy, because 96% of the labels are one class, so such an accuracy would not demonstrate triage skill. If a training log from another machine exists, it would be needed to revisit this point.")

section("3.5", "Current Research Experiments: TF-IDF and XLM-RoBERTa")
para("The current experiments classify the urgency of a short complaint into seven classes: U1 (most urgent) to U5, insufficient information (INSUFF) and out-of-scope text (OOS). They use the HX dataset and the family-level split S2 (Table 3.1). Both models were trained on the training partition only and compared on identical records. Macro-F1 is the average of the per-class F1 scores over the classes present in the split, so a rare class counts as much as a common one.")
para("**TF-IDF baseline.** Word 1–2-gram TF-IDF features feed a class-balanced logistic regression (scikit-learn [2]). Majority-class, structure-only and label-permuted controls were run with fixed settings and no tuning.")
para("**XLM-RoBERTa-base.** The pretrained backbone *xlm-roberta-base* [1] (278,049,031 parameters) was fine-tuned for the seven-class urgency task; it was not trained from scratch. Training ran on a CPU. The word-embedding matrix (about 192 million parameters) was frozen because of memory limits, leaving **85,650,439 trainable parameters**. Settings: three epochs, learning rate 2×10⁻⁵, batch 16, maximum length 64, class-weighted cross-entropy, one seed (20261214), one configuration. Epoch 3 was selected using development macro-F1 (0.426, 0.499, 0.525 for epochs 1–3). The evaluation partition was scored once, after selection.")
picture(DIAG / "XLMR_TRAINING_PIPELINE.png", "Fig. 3.2 XLM-RoBERTa-base urgency fine-tuning pipeline (exploratory CPU experiment)", 15.2,
        "Pipeline: synthetic dataset, family-level split, tokenisation, frozen embeddings, pretrained backbone, fine-tuning, development checkpoint selection, exploratory evaluation")
caption("Table 3.2 Urgency classification on the synthetic HX data (split S2)")
rules_table([["Model", "Dev macro-F1", "Eval macro-F1", "Eval macro-F1 (U1–U5)", "Under-triage (eval)"],
             ["Majority class", "0.096", "0.054", "–", "–"],
             ["TF-IDF (word)", "0.489", "0.537", "0.521", "35.7%"],
             ["XLM-RoBERTa-base", "0.525", "0.625", "0.572", "30.0%"]],
            [3.9, 2.6, 2.6, 3.4, 2.9], size=10.5)
para("Under-triage means that a document whose true level is U1 or U2 is predicted U3, U4 or U5; it is the project's own definition and is not clinically validated. The 95% family-level bootstrap intervals for macro-F1 are 0.366–0.647 (XLM-R, development), 0.508–0.706 (XLM-R, evaluation), 0.333–0.599 (TF-IDF, development) and 0.415–0.609 (TF-IDF, evaluation). They overlap, so the data do not show that XLM-RoBERTa is better than the TF-IDF baseline. The result is exploratory.")

section("3.6", "Application Prototypes")
para("The repository contains two separate applications; they are not one system. **Track A** is a Streamlit research prototype (prototype/app.py). It validates the input, applies a rule-based keyword red-flag screen (not machine learning and not clinically validated), and shows the urgency predicted by the TF-IDF baseline, with abstention at low confidence. Its XLM-R path loads the untrained step-0 checkpoint and demonstrates tokenisation and tensor shapes only. **Track B** is a FastAPI and React application for English emergency-department text with a LightGBM model; its Hindi and Hinglish output is a lexicon re-rendering of the English input. The fine-tuned XLM-R checkpoint of Section 3.5 is not loaded by either application.")
picture(DIAG / "MEDITRIAGEAI_HX_ACTUAL_ARCHITECTURE.png", "Fig. 3.3 Architecture of the Streamlit research prototype (Track A), as implemented", 15.2,
        "Streamlit prototype: input validation, text processing, red-flag screen, TF-IDF classifier, untrained XLM-R demonstration path, research outputs")

section("3.7", "Error Analysis and Limitations")
bullet("**Under-triage.** 30.0% (XLM-R) and 35.7% (TF-IDF) of urgent evaluation documents were predicted less urgent. Neither model is safe as a triage component.")
bullet("**Insufficient information.** XLM-R predicted U1 for 66 of the 160 INSUFF evaluation documents (80 were predicted INSUFF). All 66 come from three families, mostly third-person wording; this fits an authoring shortcut but was not tested.")
bullet("**Evidence strength.** One seed and one configuration; a duplicate training process was started by mistake and stopped (the log and checkpoint come from one process, but a clean re-run was not done); intervals overlap.")
bullet("**Data.** Synthetic, AI-authored data with lexicon-derived labels; no clinician or native-speaker review; all partitions were inspected, so there is no sealed test set.")
bullet("**Scope.** Cross-language generalisation has not been established, and no claim of clinical validity, clinical safety or deployment readiness is made. This is a research prototype and not a medical device.")

# ---- Chapter 4
chapter(4, "Skills Learned")
section("4.1", "Technical Competencies")
bullet("**Deep Learning Frameworks:** PyTorch multi-task network construction, loss scaling, and tensor slicing.")
bullet("**NLP & Transformer Optimization:** Vocabulary expansion, embedding warm-starting, and the use of cross-lingual pretrained representations from XLM-RoBERTa.")
bullet("**Hardware-Conscious Experimentation:** Running a CPU-only fine-tuning experiment with the word-embedding matrix frozen to fit memory (Section 3.5).")
section("4.2", "Professional & Research Skills")
bullet("Practical exposure to research paper workflows within the Machine Learning Research Group (MLRG).")
bullet("Communicating architectural decisions, loss equations, and vector space dynamics clearly to technical review panels.")
bullet("Auditing earlier claims against code and data, and reporting limitations and negative results openly.")

# ---- Chapter 5
chapter(5, "Conclusion")
para("The internship at MLRG offered extensive practical experience in constructing, refining, and fine-tuning deep NLP models. The original work, a vocabulary extension with warm-start anchoring and a dual-head model, was implemented in code, but a later audit could not reproduce the accuracy first reported (about 89.9% and 88.0%), and the legacy data were synthetic text with heuristic severity labels.")
para("The project was therefore rebuilt as a documented research test-bed: a synthetic four-language dataset (MEDiTRIAGEAI-HX) with a family-level split, a TF-IDF baseline (urgency macro-F1 0.489 development, 0.537 evaluation; under-triage 35.7%) and one exploratory fine-tuned XLM-RoBERTa-base run (0.525 and 0.625; under-triage 30.0%). The XLM-R result rests on one seed, frozen embeddings and CPU training, its intervals overlap the baseline's, and the evaluation partitions had already been inspected. Both models under-triage urgent cases, and XLM-R labelled 66 of 160 insufficient-information documents as most urgent.")
para("MediTriageAI is therefore a research prototype and a methodology with honest negative results. It is not clinically validated, no claim of clinical safety is made, and it must not be used for patient care. The next steps are a sealed evaluation set, clinician and native-speaker review, repeated runs with several seeds, and a cross-language transfer test before any new claim is made.")

# ---- References
h = doc.add_paragraph(); r = h.add_run("References"); r.bold = True; r.font.size = Pt(16)
h.paragraph_format.page_break_before = True; h.paragraph_format.space_after = Pt(14)
for tag, txt in (("[1]", "Conneau A, et al. Unsupervised Cross-lingual Representation Learning at Scale. Proc. ACL 2020, pp. 8440–8451. DOI 10.18653/v1/2020.acl-main.747."),
                 ("[2]", "Pedregosa F, et al. Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research 12:2825–2830, 2011.")):
    p = para(f"{tag}\t{txt}", after=6, size=12); p.paragraph_format.left_indent = Pt(29); p.paragraph_format.first_line_indent = Pt(-29)
    p.paragraph_format.tab_stops.add_tab_stop(Pt(29))
para("Project evidence: HISTORICAL_CLAIMS_AUDIT.md, reports/final_submission/XLMR_*.md, results/xlmr_base_hx_urgency/ and reports/final_submission/experiments/results.json in the project repository.", size=11, after=0)

cp = doc.core_properties; cp.title = "MediTriageAI: Multilingual Emergency Triage Framework (Industrial Interaction Report, revised)"; cp.author = ""
doc.save(OUT); print("saved", OUT)
