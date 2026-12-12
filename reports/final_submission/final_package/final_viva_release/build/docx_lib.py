"""Small python-docx helpers for the consolidated report."""
import os
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, Cm, RGBColor

NAVY = RGBColor(0x1F, 0x3A, 0x5F)

def shade(cell, hex_):
    tcPr = cell._tc.get_or_add_tcPr(); s = OxmlElement("w:shd")
    s.set(qn("w:val"), "clear"); s.set(qn("w:color"), "auto"); s.set(qn("w:fill"), hex_); tcPr.append(s)

def field(par, code):
    r = par.add_run(); a = OxmlElement("w:fldChar"); a.set(qn("w:fldCharType"), "begin"); r._r.append(a)
    r2 = par.add_run(); t = OxmlElement("w:instrText"); t.set(qn("xml:space"), "preserve"); t.text = code; r2._r.append(t)
    r3 = par.add_run(); c = OxmlElement("w:fldChar"); c.set(qn("w:fldCharType"), "end"); r3._r.append(c)

class Doc:
    def __init__(self):
        self.d = Document()
        sec = self.d.sections[0]
        sec.page_width, sec.page_height = Cm(21), Cm(29.7)
        sec.left_margin = sec.right_margin = Cm(2.2); sec.top_margin = Cm(2.2); sec.bottom_margin = Cm(2.0)
        st = self.d.styles["Normal"]; st.font.name = "Calibri"; st.font.size = Pt(10.5)
        st.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri"); st.paragraph_format.space_after = Pt(6); st.paragraph_format.line_spacing = 1.12
        for n, sz in (("Heading 1", 18), ("Heading 2", 13.5), ("Heading 3", 11.5)):
            h = self.d.styles[n]; h.font.name = "Calibri"; h.font.size = Pt(sz); h.font.bold = True; h.font.color.rgb = NAVY
            h.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
            h.paragraph_format.space_before = Pt(14 if n == "Heading 1" else 10); h.paragraph_format.space_after = Pt(6); h.paragraph_format.keep_with_next = True
        fp = sec.footer.paragraphs[0]; fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = fp.add_run("MediTriageAI: Complete Research Report  |  research prototype, not a medical device  |  page "); r.font.size = Pt(8.5)
        field(fp, "PAGE")
        self.fig_n = 0; self.tab_n = 0

    def h1(self, t, new_page=True):
        if new_page: self.d.add_page_break()
        return self.d.add_heading(t, 1)
    def h2(self, t): return self.d.add_heading(t, 2)
    def h3(self, t): return self.d.add_heading(t, 3)

    def p(self, text, bold_lead=None, italic=False, size=None, align=None):
        par = self.d.add_paragraph()
        if bold_lead:
            r = par.add_run(bold_lead + " "); r.bold = True
        r = par.add_run(text); r.italic = italic
        if size: r.font.size = Pt(size)
        if align == "c": par.alignment = WD_ALIGN_PARAGRAPH.CENTER
        return par

    def bullets(self, items, style="List Bullet"):
        for it in items:
            par = self.d.add_paragraph(style=style); par.paragraph_format.space_after = Pt(2)
            if isinstance(it, tuple):
                r = par.add_run(it[0] + " "); r.bold = True; par.add_run(it[1])
            else:
                par.add_run(it)

    def callout(self, title, text, fill="FDF1DC"):
        t = self.d.add_table(rows=1, cols=1); t.alignment = WD_TABLE_ALIGNMENT.CENTER
        c = t.rows[0].cells[0]; shade(c, fill)
        c.paragraphs[0].add_run(title + "  ").bold = True
        c.paragraphs[0].add_run(text)
        self.d.add_paragraph().paragraph_format.space_after = Pt(2)

    def table(self, header, rows, widths=None, caption=None, font=9, hdr_fill="1F3A5F"):
        if caption:
            self.tab_n += 1
            cp = self.d.add_paragraph(); r = cp.add_run(f"Table {self.tab_n}. {caption}"); r.bold = True; r.font.size = Pt(9.5)
            cp.paragraph_format.keep_with_next = True; cp.paragraph_format.space_after = Pt(2)
        t = self.d.add_table(rows=1, cols=len(header)); t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
        for i, h in enumerate(header):
            c = t.rows[0].cells[i]; shade(c, hdr_fill); c.text = ""
            r = c.paragraphs[0].add_run(str(h)); r.bold = True; r.font.size = Pt(font); r.font.color.rgb = RGBColor(255, 255, 255)
        trPr = t.rows[0]._tr.get_or_add_trPr(); th = OxmlElement("w:tblHeader"); th.set(qn("w:val"), "true"); trPr.append(th)
        for k, row in enumerate(rows):
            cells = t.add_row().cells
            for i, v in enumerate(row):
                cells[i].text = ""; r = cells[i].paragraphs[0].add_run("" if v is None else str(v)); r.font.size = Pt(font)
                cells[i].paragraphs[0].paragraph_format.space_after = Pt(0)
                if k % 2: shade(cells[i], "F2F5F9")
        if widths:
            for row in t.rows:
                for i, w in enumerate(widths): row.cells[i].width = Cm(w)
        self.d.add_paragraph().paragraph_format.space_after = Pt(2)
        return t

    def fig(self, path, caption, width=15.5, source=None):
        self.fig_n += 1
        par = self.d.add_paragraph(); par.alignment = WD_ALIGN_PARAGRAPH.CENTER; par.paragraph_format.keep_with_next = True
        par.add_run().add_picture(path, width=Cm(width))
        cp = self.d.add_paragraph(); cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = cp.add_run(f"Figure {self.fig_n}. {caption}" + (f" Source: {source}." if source else "")); r.italic = True; r.font.size = Pt(9)

    def toc(self):
        par = self.d.add_paragraph(); field(par, 'TOC \\o "1-2" \\h \\z \\u')

    def save(self, path): self.d.save(path)
