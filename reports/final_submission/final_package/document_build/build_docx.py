"""Build the DOCX from report_source.md and the preserved original page images.
Usage: python build_docx.py <out.docx>
Word (COM) is used afterwards by finalize_word.py to refresh the contents page and export the PDF."""
import re, sys, math, pathlib, os
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT, WD_BREAK
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

HERE = pathlib.Path(__file__).parent
SRC = (HERE / "report_source.md").read_text(encoding="utf-8")
OUT = sys.argv[1]
BODY_FONT = "Times New Roman"
MONO = "Consolas"
NAVY = RGBColor(0x1F, 0x2D, 0x4D)

doc = Document()

# ------------------------------------------------------------------ styles
def set_font(style, name, size, bold=None, color=None, italic=None):
    style.font.name = name
    style.font.size = Pt(size)
    rpr = style.element.get_or_add_rPr()
    rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts"); rpr.append(rf)
    for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rf.set(qn(a), name)
    if bold is not None: style.font.bold = bold
    if italic is not None: style.font.italic = italic
    if color is not None: style.font.color.rgb = color

st = doc.styles
set_font(st["Normal"], BODY_FONT, 11)
st["Normal"].paragraph_format.space_after = Pt(6)
st["Normal"].paragraph_format.line_spacing = 1.15
for name, size, before, after in (("Heading 1", 17, 0, 12), ("Heading 2", 13, 12, 5), ("Heading 3", 11.5, 8, 3)):
    s = st[name]
    set_font(s, BODY_FONT, size, bold=True, color=NAVY, italic=False)
    s.paragraph_format.space_before = Pt(before)
    s.paragraph_format.space_after = Pt(after)
    s.paragraph_format.keep_with_next = True
st["Heading 1"].paragraph_format.page_break_before = True

# ------------------------------------------------------------------ helpers
INLINE = re.compile(r"(\*\*.+?\*\*|`[^`]+`|\*[^*\n]+?\*)")

def add_runs(p, text, size=None, bold=False):
    for part in INLINE.split(text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**") and len(part) > 4:
            r = p.add_run(part[2:-2]); r.bold = True
        elif part.startswith("`") and part.endswith("`"):
            r = p.add_run(part[1:-1]); r.font.name = MONO
            r._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), MONO)
            r.font.size = Pt((size or 11) - 1.5)
            if bold: r.bold = True
            continue
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            r = p.add_run(part[1:-1]); r.italic = True
            if bold: r.bold = True
        else:
            r = p.add_run(part)
            if bold: r.bold = True
        if size: r.font.size = Pt(size)

def para(text, style=None, align=None, size=None, bold=False, keep_next=False, indent=None, hanging=None, space_after=None):
    p = doc.add_paragraph(style=style)
    add_runs(p, text, size=size, bold=bold)
    if align: p.alignment = align
    pf = p.paragraph_format
    if keep_next: pf.keep_with_next = True
    if indent is not None: pf.left_indent = Cm(indent)
    if hanging is not None: pf.first_line_indent = Cm(-hanging)
    if space_after is not None: pf.space_after = Pt(space_after)
    return p

def shade(cell, hexcolor):
    tcPr = cell._tc.get_or_add_tcPr()
    sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), hexcolor)
    tcPr.append(sh)

def field(p, instr, size=None):
    """Insert a complex field as separate runs (begin, instr, separate, result, end)."""
    def mk(kind=None, text=None, instr=None):
        r = p.add_run()
        if size: r.font.size = Pt(size)
        if kind:
            fc = OxmlElement("w:fldChar"); fc.set(qn("w:fldCharType"), kind); r._r.append(fc)
        if instr is not None:
            it = OxmlElement("w:instrText"); it.set(qn("xml:space"), "preserve"); it.text = instr; r._r.append(it)
        if text is not None:
            t = OxmlElement("w:t"); t.text = text; r._r.append(t)
    mk("begin"); mk(instr=" " + instr + " "); mk("separate"); mk(text="1"); mk("end")

def usable_width_cm(sec):
    return (sec.page_width - sec.left_margin - sec.right_margin) / 360000.0

def table(rows, sec):
    header, body = rows[0], rows[1:]
    ncol = len(header)
    texts = [header] + body
    lens = []
    for c in range(ncol):
        m = max(len(re.sub(r"[*`]", "", r[c])) if c < len(r) else 0 for r in texts)
        lens.append(max(6, min(m, 90)))
    weights = [math.sqrt(l) for l in lens]
    total_w = usable_width_cm(sec)
    widths = [max(1.6, total_w * w / sum(weights)) for w in weights]
    k = total_w / sum(widths); widths = [w * k for w in widths]
    fs = 9 if ncol <= 4 else 8.5
    t = doc.add_table(rows=len(texts), cols=ncol)
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    tblPr = t._tbl.tblPr
    for ri, r in enumerate(texts):
        row = t.rows[ri]
        trPr = row._tr.get_or_add_trPr()
        cs = OxmlElement("w:cantSplit"); trPr.append(cs)
        if ri == 0:
            th = OxmlElement("w:tblHeader"); trPr.append(th)
        for ci in range(ncol):
            cell = row.cells[ci]
            cell.width = Cm(widths[ci])
            txt = r[ci] if ci < len(r) else ""
            p = cell.paragraphs[0]
            add_runs(p, txt, size=fs, bold=(ri == 0))
            p.paragraph_format.space_after = Pt(1)
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.line_spacing = 1.0
            if ri == 0: shade(cell, "D9E2F3")
    sp = doc.add_paragraph(); sp.paragraph_format.space_after = Pt(4)
    return t

def picture(path, caption, max_w_cm):
    img = (HERE / path).resolve()
    from PIL import Image
    w, h = Image.open(img).size
    max_h_cm = 20.0
    wcm = max_w_cm
    if wcm * h / w > max_h_cm: wcm = max_h_cm * w / h
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    run = p.add_run()
    run.add_picture(str(img), width=Cm(wcm))
    dp = run._r.xpath(".//wp:docPr")[0]
    dp.set("descr", caption); dp.set("title", caption.split(" ", 3)[0] + " " + caption.split(" ", 3)[1] if caption.startswith("Figure") else caption[:40])
    cp = para(caption, align=WD_ALIGN_PARAGRAPH.CENTER, size=9.5, bold=True, space_after=10)
    cp.runs[0].italic = False

def equation(text, num, sec):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    w = usable_width_cm(sec)
    pf.tab_stops.add_tab_stop(Cm(w / 2), WD_TAB_ALIGNMENT.CENTER)
    pf.tab_stops.add_tab_stop(Cm(w), WD_TAB_ALIGNMENT.RIGHT)
    pf.space_before = Pt(4); pf.space_after = Pt(8)
    def run(t, sub=False):
        r = p.add_run(t)
        r.font.name = "Cambria Math"; r.font.size = Pt(11)
        r._element.get_or_add_rPr().rFonts.set(qn("w:hAnsi"), "Cambria Math")
        if sub: r.font.subscript = True
    run("\t")
    for part in re.split(r"(_\([^)]*\)|_[A-Za-z0-9]+)", text):
        if part.startswith("_("): run(part[2:-1], True)
        elif part.startswith("_") and len(part) > 1: run(part[1:], True)
        elif part: run(part)
    run("\t" + num)

def set_margins(sec, l, r, t, b, header=1.0, footer=1.0):
    sec.page_width = Cm(21.0); sec.page_height = Cm(29.7)
    sec.left_margin, sec.right_margin = Cm(l), Cm(r)
    sec.top_margin, sec.bottom_margin = Cm(t), Cm(b)
    sec.header_distance, sec.footer_distance = Cm(header), Cm(footer)

def clear_hf(sec):
    sec.footer.is_linked_to_previous = False
    sec.header.is_linked_to_previous = False
    for p in sec.footer.paragraphs + sec.header.paragraphs:
        for r in list(p.runs): r._r.getparent().remove(r._r)

def facsimile(n, alt):
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(0); p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.line_spacing = 1.0
    run = p.add_run()
    run.add_picture(str(HERE / f"assets/orig_page{n:02d}.png"), width=Cm(19.6))
    run._r.xpath(".//wp:docPr")[0].set("descr", alt)

# ================================================================== FRONT MATTER
s1 = doc.sections[0]
set_margins(s1, 0.7, 0.7, 0.5, 0.5, 0.2, 0.2)
clear_hf(s1)
facsimile(1, "Original report page 1: title page, reproduced unmodified from the original PDF")
doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
facsimile(2, "Original report page 2: candidate's declaration and student signature, reproduced unmodified from the original PDF")

# contents section
s2 = doc.add_section(WD_SECTION.NEW_PAGE)
set_margins(s2, 2.3, 2.3, 2.2, 2.0)
clear_hf(s2)
cp = para("Contents", size=20, bold=True, space_after=10)
cp.runs[0].font.color.rgb = NAVY
note = para("Notes on this front matter. The pages before and after this contents page that carry the title page, the candidate's declaration, "
            "the copy of the certificate, the organizational personnel details and the acknowledgment are unmodified page images of the original "
            "12-page PDF (original pages 1, 2, 4, 5 and 6); they keep their original printed page numbers and are not renumbered. "
            "The original contents page (original page 3) is replaced by this page, because the revised report has different sections. "
            "Page numbers below refer to the numbered pages that follow the front matter.", size=8, space_after=0)
note.paragraph_format.space_after = Pt(8)
for r in note.runs: r.italic = True

p = doc.add_paragraph()
field(p, 'TOC \\o "1-2" \\h \\z \\u')
# certificate etc. section
s3 = doc.add_section(WD_SECTION.NEW_PAGE)
set_margins(s3, 0.7, 0.7, 0.5, 0.5, 0.2, 0.2)
clear_hf(s3)
facsimile(4, "Original report page 4: copy of the Internship Completion Certificate, reproduced unmodified from the original PDF")
doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
facsimile(5, "Original report page 5: organizational personnel details, reproduced unmodified from the original PDF")
doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
facsimile(6, "Original report page 6: acknowledgment, reproduced unmodified from the original PDF")

# ================================================================== BODY
sb = doc.add_section(WD_SECTION.NEW_PAGE)
set_margins(sb, 2.5, 2.5, 2.3, 2.2)
sb.footer.is_linked_to_previous = False
sb.header.is_linked_to_previous = False
pg = OxmlElement("w:pgNumType"); pg.set(qn("w:start"), "1"); sb._sectPr.find(qn("w:pgMar")).addnext(pg)
fp = sb.footer.paragraphs[0]; fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
fr = fp.add_run("Page "); fr.font.size = Pt(9)
field(fp, "PAGE", size=9)
hp = sb.header.paragraphs[0]; hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
hr = hp.add_run("MediTriageAI: Final Internship and Project Report (revised and extended edition)"); hr.font.size = Pt(8); hr.italic = True

# ---- title block + status page (first body page)
t = para("MediTriageAI: Multilingual Emergency Triage Framework", size=22, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=4)
t.runs[0].font.color.rgb = NAVY
t.paragraph_format.space_before = Pt(6)
para("Final Internship and Project Report", size=15, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=2)
para("Revised and extended edition", size=12, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=12)
para("Rohan Bhutani · University Roll No. 2023571", size=11.5, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=2)
para("B.Tech Computer Science and Engineering, Department of Computer Science and Engineering", size=10.5, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=2)
para("Graphic Era (Deemed to be University), Dehradun, Uttarakhand", size=10.5, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=10)

h = doc.add_heading("Document status and items awaiting confirmation", level=1)
h.paragraph_format.page_break_before = False
para("This is a revised and extended technical edition of the original 12-page report. The original title page, declaration, certificate, "
     "personnel details and acknowledgment are reproduced as unmodified images of the original pages. Nothing in them was rewritten, corrected or "
     "recreated. The original PDF file is unchanged. All other content is new or revised and is checked against the code, data and results of the project.")
para("The items below are **open**. They were found while preparing this edition and have **not** been changed. They need confirmation from the student, the "
     "mentor or the department.", keep_next=True)
CAPTION_STATUS = "Table S.1 Items flagged for student or institutional confirmation (nothing in this table has been altered in the preserved pages)"
para(CAPTION_STATUS, size=9.5, bold=True, keep_next=True, align=WD_ALIGN_PARAGRAPH.CENTER)
status_rows = [
    ["#", "Item", "What the preserved pages say", "Action needed"],
    ["1", "Internship dates", "Acknowledgment (original p. 6): 1 June 2026 to 15 July 2026. Original Chapter 2 (p. 8): 15 June 2026 to 30 July 2026. Certificate (p. 4): dated 30 July 2026", "Student and mentor to confirm the correct period. No date was changed or chosen in this edition"],
    ["2", "Declaration wording", "Original p. 2 contains the placeholder wording \"Company Name Machine Learning Research Group (MLRG)\" and the future-tense phrase \"shall be carried out\"", "Department to confirm the intended wording"],
    ["3", "Report title versus certificate", "The report is titled an \"Industrial Interaction Report\"; the certificate is an \"Internship Completion Certificate\"", "Department to confirm which title is required"],
    ["4", "AI-assistance statement", "No such statement exists in the original pages", "Student to add any declaration the institution requires, in the student's own words"],
    ["5", "Personal contribution", "This edition does not describe the student's personal day-to-day activities, because they cannot be derived from the repository", "Student to add in their own words what they implemented, observed and decided (Appendix B)"],
    ["6", "Reference details", "Reference [10], the version of guideline G24 and the further authors of reference [5] are unverified", "Student to confirm or remove (References)"],
    ["7", "Original accuracy figures", "The original conclusion states about 89.9% (specialist) and 88.0% (severity) accuracy. No checkpoint, log or data file reproduces them", "Not presented as results anywhere in this edition. Add a training log only if one exists (Appendix C)"],
]
table(status_rows, sb)

# ---- body from markdown
lines = SRC.split("\n")
i = 0
LIM = int(os.environ.get('LIM', '0'))
while i < len(lines):
    if LIM and i >= LIM: break
    ln = lines[i]
    if not ln.strip():
        i += 1; continue
    if ln.startswith("# "):
        doc.add_heading(ln[2:].strip(), level=1); i += 1; continue
    if ln.startswith("## "):
        hh = doc.add_heading(ln[3:].strip(), level=2)
        if ln[3:].startswith("C.2 "): hh.paragraph_format.page_break_before = True
        i += 1; continue
    if ln.startswith("### "):
        doc.add_heading(ln[4:].strip(), level=3); i += 1; continue
    if ln.startswith("CAPTION: "):
        para(ln[9:].strip(), size=9.5, bold=True, keep_next=True, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=3); i += 1; continue
    if ln.startswith("IMG: "):
        path, cap = [x.strip() for x in ln[5:].split("|", 1)]
        wide = 15.0 if "fig_6_1" in path or "fig_6_2" in path else 14.5
        if "fig_6_3" in path: wide = 15.5
        if "fig_3_2" in path: wide = 10.5
        if "page09" in path: wide = 15.0
        picture(path, cap, wide); i += 1; continue
    if ln.startswith("EQ: "):
        eq, num = [x.strip() for x in ln[4:].split("@@", 1)]
        equation(eq, num, sb); i += 1; continue
    if ln.startswith("|"):
        rows = []
        while i < len(lines) and lines[i].startswith("|"):
            cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
            if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
                rows.append(cells)
            i += 1
        table(rows, sb); continue
    if ln.startswith("> "):
        p = para(ln[2:], indent=0.8, size=10); i += 1; continue
    m = re.match(r"^(\d+)\. (.*)$", ln)
    if m:
        para(f"{m.group(1)}.\t{m.group(2)}", indent=0.9, hanging=0.9, space_after=3)
        doc.paragraphs[-1].paragraph_format.tab_stops.add_tab_stop(Cm(0.9)); i += 1; continue
    m = re.match(r"^(\[\d+\]) (.*)$", ln)
    if m:
        para(f"{m.group(1)}\t{m.group(2)}", indent=1.1, hanging=1.1, space_after=4)
        doc.paragraphs[-1].paragraph_format.tab_stops.add_tab_stop(Cm(1.1)); i += 1; continue
    if ln.startswith("- "):
        para("•\t" + ln[2:], indent=0.9, hanging=0.5, space_after=3)
        doc.paragraphs[-1].paragraph_format.tab_stops.add_tab_stop(Cm(0.9)); i += 1; continue
    para(ln); i += 1

cpz = doc.core_properties
cpz.title = "MediTriageAI: Multilingual Emergency Triage Framework - Final Internship and Project Report"
cpz.author = ""
cpz.subject = "Revised and extended edition"
cpz.comments = "Original front-matter pages 1, 2, 4, 5 and 6 reproduced as unmodified images of the original PDF."
doc.save(OUT)
print("saved", OUT)
