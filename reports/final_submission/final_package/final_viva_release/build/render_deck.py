"""Render each slide to PNG with PowerPoint for visual QA (does not touch other open presentations).
usage: python render_deck.py <out_dir>
"""
import os, sys
import win32com.client
rel = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
src = os.path.join(rel, "MediTriageAI_Final_Research_Viva.pptx"); out = os.path.abspath(sys.argv[1]); os.makedirs(out, exist_ok=True)
app = win32com.client.Dispatch("PowerPoint.Application")
n0 = app.Presentations.Count
pres = app.Presentations.Open(src, True, False, False)  # ReadOnly, Untitled=False, WithWindow=False
try:
    print("slides:", pres.Slides.Count)
    for i in range(1, pres.Slides.Count + 1):
        pres.Slides(i).Export(os.path.join(out, f"s{i:02d}.png"), "PNG", 960, 540)
        txt = pres.Slides(i).NotesPage.Shapes.Placeholders(2).TextFrame.TextRange.Text
        assert len(txt) > 30, f"slide {i} missing notes"
finally:
    pres.Close()
    if n0 == 0: app.Quit()
print("rendered to", out)
