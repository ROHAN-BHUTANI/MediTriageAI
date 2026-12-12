"""Replace the five facsimile pages of the Word-exported PDF with the original pages themselves.
Usage: python swap_original_pages.py <word_export.pdf> <original.pdf> <out.pdf>
Final page map: 1<-orig 1, 2<-orig 2, 4<-orig 4, 5<-orig 5, 6<-orig 6 (page 3 is the regenerated contents page)."""
import sys
from pypdf import PdfReader, PdfWriter
w_pdf, o_pdf, out = sys.argv[1:4]
wr = PdfReader(w_pdf); orr = PdfReader(o_pdf)
wt = PdfWriter(clone_from=wr)
for final_idx, orig_idx in ((0, 0), (1, 1), (3, 3), (4, 4), (5, 5)):
    wt.insert_page(orr.pages[orig_idx], final_idx)
    wt.remove_page(final_idx + 1)
wt.add_metadata({"/Title": "MediTriageAI: Multilingual Emergency Triage Framework - Final Internship and Project Report"})
with open(out, "wb") as f: wt.write(f)
print("pages", len(wt.pages))
