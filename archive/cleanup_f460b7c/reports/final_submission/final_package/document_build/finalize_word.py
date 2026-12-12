"""Open the python-built DOCX in Word, refresh fields (contents, page numbers), save the DOCX and export the PDF.
Usage: python finalize_word.py <in.docx> <out.docx> <out.pdf>"""
import sys, os, time
import win32com.client as wc

src, out_docx, out_pdf = [os.path.abspath(a) for a in sys.argv[1:4]]
T0 = time.time()
def log(m): print(f"[{time.time()-T0:6.1f}s] {m}", flush=True)

word = wc.DispatchEx("Word.Application")
word.Visible = False
word.DisplayAlerts = 0
try:
    doc = word.Documents.Open(src); log("opened")
    for sid, size, before, after, indent in ((-20, 9.5, 2, 0, 0), (-21, 9, 0, 0, 0.6)):
        s = doc.Styles(sid)
        s.Font.Name = "Times New Roman"; s.Font.Size = size
        s.ParagraphFormat.SpaceBefore = before; s.ParagraphFormat.SpaceAfter = after
        s.ParagraphFormat.LeftIndent = indent * 28.35
    log("styles set")
    for k in range(2):
        doc.Repaginate(); log(f"repaginated {k}")
        for toc in doc.TablesOfContents:
            toc.Update(); log("toc updated")
        doc.Fields.Update(); log("fields updated")
    log(f"pages: {doc.ComputeStatistics(2)}")
    doc.SaveAs2(out_docx, FileFormat=12); log("docx saved")
    doc.ExportAsFixedFormat(out_pdf, 17, False, 0, 0, 1, 1, 0, True, True, 1, True, True, False); log("pdf exported")
    doc.Close(False)
finally:
    word.Quit()
log("done")
