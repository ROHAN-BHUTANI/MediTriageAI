"""Convert the report DOCX to PDF with Word (updates the table of contents first). Windows only."""
import os, sys
import win32com.client
rel = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
src = os.path.join(rel, "MediTriageAI_Complete_Research_Report.docx"); dst = os.path.join(rel, "MediTriageAI_Complete_Research_Report.pdf")
word = win32com.client.DispatchEx("Word.Application")   # private instance; does not touch the user's Word windows
word.Visible = False; word.DisplayAlerts = 0
try:
    doc = word.Documents.Open(src, ReadOnly=False)
    doc.TablesOfContents(1).Update() if doc.TablesOfContents.Count else None
    doc.Fields.Update()
    doc.Save()
    doc.ExportAsFixedFormat(dst, 17)  # wdExportFormatPDF
    print("pages:", doc.ComputeStatistics(2))
    doc.Close(False)
finally:
    word.Quit()
print("wrote", dst, os.path.getsize(dst))
