"""Build MediTriageAI_Complete_Architecture_Diagrams.pdf directly from the .drawio XML files.

This is NOT a draw.io export. draw.io Desktop is not installed here, so this script reads the same
.drawio XML (boxes, text, colours, arrows) and draws it as vector graphics with matplotlib.
Arrows are re-routed with a simple elbow rule, so they can differ slightly from draw.io's own routing.

Run from this folder:  python render_drawio_pdf.py
"""
import html
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle
from matplotlib.textpath import TextPath

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "MediTriageAI_Complete_Architecture_Diagrams.pdf"
PAGE_W, PAGE_H = 11.69, 8.27  # A4 landscape, inches
FONT = "DejaVu Sans"

# (file stem, short title, explanation, status line)
ITEMS = [
    ("OVERALL_SYSTEM_ARCHITECTURE", "Overall system architecture",
     "The whole project on one page. The top band is the offline research work: build the synthetic HX dataset, split it by concept family, "
     "train the TF-IDF baseline and the XLM-R experiment, and report the results. Track A (Streamlit) and Track B (FastAPI + React) are two separate "
     "applications. The trained XLM-R checkpoint is saved but is not loaded by either application.", "Current"),
    ("STREAMLIT_PROTOTYPE_ARCHITECTURE", "Track A: Streamlit research prototype",
     "The files behind the Streamlit demo (prototype/app.py, localhost:8791). The app checks the input, runs a rule-based red-flag screen, "
     "shows the TF-IDF baseline estimate, and adds the Response Explanation. Its transformer tabs use an untrained XLM-R checkpoint and show mechanics only.", "Current"),
    ("FASTAPI_REACT_ARCHITECTURE", "Track B: FastAPI + React application",
     "A separate English emergency-department demo. The React page sends a complaint and vitals to the FastAPI backend, which uses a LightGBM model "
     "and a conformal threshold built from local, credentialed-data files. It is not the same system as Track A.", "Current"),
    ("DATA_PREPARATION_WORKFLOW", "Data preparation workflow",
     "How the synthetic MEDiTRIAGEAI-HX dataset is made: authored concept families, a seeded generator, labels fixed before wording, four language forms, "
     "then a split by family (S2). All partitions have been inspected, so there is no sealed test set.", "Current"),
    ("TFIDF_XLMR_EXPERIMENT_WORKFLOW", "TF-IDF baseline and XLM-R experiment workflow",
     "Both models use the same records and the same split. The TF-IDF model is the baseline. XLM-R is fine-tuned once (CPU, one seed, three epochs) and "
     "scored once on the evaluation partition. The diagram also lists the results and the limits.", "Current"),
    ("XLMR_TRAINING_PIPELINE", "XLM-R training pipeline (detail)",
     "A closer look at the XLM-R fine-tuning run: pretrained xlm-roberta-base, seven urgency classes, word-embedding matrix frozen, "
     "the best epoch chosen on the dev partition. It is an exploratory experiment, not part of any application.", "Current"),
    ("RESPONSE_ENHANCEMENT_ARCHITECTURE", "AI-assisted Response Explanation layer",
     "A communication feature in Track A. It copies the model's label and the red-flag warning into a locked block, then writes a short explanation "
     "in English, Hindi or Hinglish from fixed templates. An optional API call can add one sentence only, and any problem falls back to the templates. "
     "It does not classify and is outside the evaluated experiments. The live API call has not been tested.", "Current"),
    ("REQUEST_TO_RESPONSE_WORKFLOW", "Request-to-response workflow (Track A)",
     "What happens, step by step, when a user submits a complaint in the Streamlit app: input check, language detection, red-flag screen, "
     "baseline estimate, explanation, and the output shown to the user.", "Current"),
    ("MEDITRIAGEAI_HX_ACTUAL_ARCHITECTURE", "Earlier view of the implemented prototype (Track A)",
     "An earlier flow diagram of what Track A actually implements, drawn before the Response Explanation layer was added. "
     "The Streamlit architecture and request-to-response diagrams are more complete.", "Partly superseded"),
    ("ORIGINAL_PROPOSED_ARCHITECTURE", "Original proposed architecture (historical)",
     "The architecture proposed in the original report (its Fig. 3.1), redrawn for reference. It is a proposal, not the audited implementation, "
     "and it is kept only to show how the project changed.", "Proposed / historical, not the implementation"),
]


def parse_style(s):
    d = {}
    for part in (s or "").split(";"):
        if "=" in part:
            k, v = part.split("=", 1)
            d[k] = v
        elif part:
            d[part] = "1"
    return d


def clean(value):
    v = html.unescape(value or "")
    v = re.sub(r"<br\s*/?>", "\n", v, flags=re.I)
    segs = []  # list of (text, bold)
    pos, bold = 0, False
    for m in re.finditer(r"</?(b|strong)>", v, flags=re.I):
        segs.append((v[pos:m.start()], bold))
        bold = not m.group(0).startswith("</")
        pos = m.end()
    segs.append((v[pos:], bold))
    out = []
    for t, b in segs:
        t = re.sub(r"<[^>]+>", "", t)
        t = html.unescape(t)
        if t:
            out.append((t, b))
    return out


def width_px(text, size, bold):
    fp = FontProperties(family=FONT, weight="bold" if bold else "normal")
    return TextPath((0, 0), text, size=size, prop=fp).get_extents().width if text.strip() else size * 0.3


def wrap_lines(segs, size, maxw, allbold):
    """segs -> list of lines, each a list of (word, bold). Greedy word wrap; '\n' forces a break."""
    lines, cur, curw = [], [], 0.0
    for text, b in segs:
        b = b or allbold
        for li, part in enumerate(text.split("\n")):
            if li > 0:
                lines.append(cur); cur, curw = [], 0.0
            for w in part.split(" "):
                if not w:
                    continue
                ww = width_px(w, size, b)
                sp = width_px("n", size, b) * 0.9 if cur else 0
                if cur and curw + sp + ww > maxw:
                    lines.append(cur); cur, curw = [], 0.0; sp = 0
                cur.append((w, b)); curw += sp + ww
    lines.append(cur)
    return lines


def load(path):
    root = ET.parse(path).getroot()
    cells = {}
    for c in root.iter("mxCell"):
        g = c.find("mxGeometry")
        cells[c.get("id")] = dict(
            id=c.get("id"), value=c.get("value", ""), style=parse_style(c.get("style")),
            vertex=c.get("vertex") == "1", edge=c.get("edge") == "1",
            src=c.get("source"), tgt=c.get("target"),
            x=float(g.get("x", 0)) if g is not None else 0, y=float(g.get("y", 0)) if g is not None else 0,
            w=float(g.get("width", 0)) if g is not None else 0, h=float(g.get("height", 0)) if g is not None else 0,
            pts=[(float(p.get("x")), float(p.get("y"))) for p in g.iter("mxPoint") if p.get("x")] if g is not None else [])
    return cells


def anchor(a, b):
    """Elbow route from box a to box b. Returns polyline points."""
    ax, ay, aw, ah = a["x"], a["y"], a["w"], a["h"]
    bx, by, bw, bh = b["x"], b["y"], b["w"], b["h"]
    acx, acy, bcx, bcy = ax + aw / 2, ay + ah / 2, bx + bw / 2, by + bh / 2
    dx, dy = bcx - acx, bcy - acy
    gx = max(bx - (ax + aw), ax - (bx + bw))
    gy = max(by - (ay + ah), ay - (by + bh))
    if gx > 0 and (gx >= gy or gy <= 0):
        horiz = True
    elif gy > 0:
        horiz = False
    else:
        horiz = abs(dx) / max(aw + bw, 1) > abs(dy) / max(ah + bh, 1)
    if horiz:
        sx = ax + aw if dx > 0 else ax
        ex = bx if dx > 0 else bx + bw
        lo, hi = max(ay, by), min(ay + ah, by + bh)
        if lo < hi:  # overlap vertically -> straight line
            y = (lo + hi) / 2
            return [(sx, y), (ex, y)]
        mx = (sx + ex) / 2
        return [(sx, acy), (mx, acy), (mx, bcy), (ex, bcy)]
    sy = ay + ah if dy > 0 else ay
    ey = by if dy > 0 else by + bh
    lo, hi = max(ax, bx), min(ax + aw, bx + bw)
    if lo < hi:
        x = (lo + hi) / 2
        return [(x, sy), (x, ey)]
    my = (sy + ey) / 2
    return [(acx, sy), (acx, my), (bcx, my), (bcx, ey)]


def draw_diagram(ax, cells):
    verts = [c for c in cells.values() if c["vertex"]]
    minx = min(c["x"] for c in verts); miny = min(c["y"] for c in verts)
    maxx = max(c["x"] + c["w"] for c in verts); maxy = max(c["y"] + c["h"] for c in verts)
    pad = 12
    ax.set_xlim(minx - pad, maxx + pad)
    ax.set_ylim(maxy + pad, miny - pad)
    ax.set_aspect("equal"); ax.axis("off")
    fig = ax.figure
    ax.apply_aspect()
    bb = ax.get_window_extent()
    pt_per_px = min(bb.width / (maxx - minx + 2 * pad), bb.height / (maxy - miny + 2 * pad)) / fig.dpi * 72  # points per diagram pixel
    z = 1
    def put(c, bold_all=False):
        st = c["style"]
        size = float(st.get("fontSize", 12))
        segs = clean(c["value"])
        if not segs:
            return
        is_text = st.get("text") == "1"
        padx = float(st.get("spacingLeft", 6)) if st.get("align") == "left" else 6
        maxw = c["w"] - 2 * padx
        allbold = st.get("fontStyle") == "1" or bold_all
        # shrink to fit height
        s = size
        while True:
            lines = wrap_lines(segs, s, maxw, allbold)
            lh = s * 1.22
            if len(lines) * lh <= c["h"] - 4 or s <= 6:
                break
            s -= 0.5
        total = len(lines) * lh
        va = st.get("verticalAlign", "middle")
        top = c["y"] + 3 if va == "top" else (c["y"] + c["h"] - 3 - total if va == "bottom" else c["y"] + (c["h"] - total) / 2)
        al = st.get("align", "center")
        for i, ln in enumerate(lines):
            y = top + lh * (i + 0.5)
            full = sum(width_px(w, s, b) for w, b in ln) + width_px("n", s, False) * 0.9 * max(len(ln) - 1, 0)
            x = c["x"] + padx if al == "left" else (c["x"] + c["w"] - padx - full if al == "right" else c["x"] + (c["w"] - full) / 2)
            for wi, (w, b) in enumerate(ln):
                ax.text(x, y, w, fontsize=s * pt_per_px, family=FONT, weight="bold" if b else "normal",
                        color=st.get("fontColor", "#000000"), va="center", ha="left", zorder=20)
                x += width_px(w, s, b) + width_px("n", s, False) * 0.9
    for c in verts:
        st = c["style"]
        if st.get("text") == "1":
            continue
        fill = st.get("fillColor", "#FFFFFF"); stroke = st.get("strokeColor", "#000000")
        sw = float(st.get("strokeWidth", 1)) * pt_per_px
        ls = (0, (4, 3)) if st.get("dashed") == "1" else "-"
        if st.get("rounded") == "1":
            r = float(st.get("arcSize", 8)) / 100 * min(c["w"], c["h"])
            p = FancyBboxPatch((c["x"] + r, c["y"] + r), c["w"] - 2 * r, c["h"] - 2 * r, boxstyle=f"round,pad={r},rounding_size={r}",
                               fc=fill, ec=stroke, lw=sw, ls=ls, zorder=z)
        else:
            p = Rectangle((c["x"], c["y"]), c["w"], c["h"], fc=fill, ec=stroke, lw=sw, ls=ls, zorder=z)
        ax.add_patch(p)
    for c in verts:
        put(c)
    for c in cells.values():
        if not c["edge"] or c["src"] not in cells or c["tgt"] not in cells:
            continue
        st = c["style"]
        pts = anchor(cells[c["src"]], cells[c["tgt"]])
        col = st.get("strokeColor", "#333333"); lw = float(st.get("strokeWidth", 1.5)) * pt_per_px
        ls = (0, (4, 3)) if st.get("dashed") == "1" else "-"
        xs, ys = zip(*pts)
        ax.plot(xs, ys, color=col, lw=lw, ls=ls, zorder=5, solid_capstyle="butt")
        (x1, y1), (x2, y2) = pts[-2], pts[-1]
        L = max(((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5, 1e-6)
        ux, uy = (x2 - x1) / L, (y2 - y1) / L
        a = 11
        tri = [(x2, y2), (x2 - ux * a - uy * a * 0.45, y2 - uy * a + ux * a * 0.45), (x2 - ux * a + uy * a * 0.45, y2 - uy * a - ux * a * 0.45)]
        if st.get("endArrow", "block") != "none":
            ax.add_patch(Polygon(tri, closed=True, fc=col, ec=col, lw=0.3, zorder=6))
        if st.get("startArrow", "none") != "none":
            (xa, ya), (xb, yb) = pts[1], pts[0]
            L2 = max(((xb - xa) ** 2 + (yb - ya) ** 2) ** 0.5, 1e-6)
            vx, vy = (xb - xa) / L2, (yb - ya) / L2
            t2 = [(xb, yb), (xb - vx * a - vy * a * 0.45, yb - vy * a + vx * a * 0.45), (xb - vx * a + vy * a * 0.45, yb - vy * a - vx * a * 0.45)]
            ax.add_patch(Polygon(t2, closed=True, fc=col, ec=col, lw=0.3, zorder=6))
        lab = clean(c["value"])
        if lab:
            mid = pts[len(pts) // 2 - 1], pts[len(pts) // 2]
            lx, ly = (mid[0][0] + mid[1][0]) / 2, (mid[0][1] + mid[1][1]) / 2
            ax.text(lx, ly, "".join(t for t, _ in lab), fontsize=float(st.get("fontSize", 11)) * pt_per_px, family=FONT,
                    ha="center", va="center", zorder=15, bbox=dict(fc="white", ec="none", pad=1.2, alpha=0.95))
    # free text cells (titles, legends) last so they sit on top
    for c in verts:
        if c["style"].get("text") == "1":
            put(c)


def text_page(pdf, draw):
    fig = plt.figure(figsize=(PAGE_W, PAGE_H))
    draw(fig)
    pdf.savefig(fig); plt.close(fig)


def wrap_text(s, width):
    import textwrap
    return "\n".join(textwrap.fill(p, width) for p in s.split("\n"))


def main():
    pages = {}
    with PdfPages(OUT) as pdf:
        # cover
        def cover(fig):
            fig.text(0.5, 0.70, "MediTriageAI", ha="center", fontsize=40, weight="bold", family=FONT, color="#1F3A5F")
            fig.text(0.5, 0.60, "Complete Architecture Diagrams", ha="center", fontsize=24, family=FONT, color="#1F3A5F")
            fig.text(0.5, 0.50, "Ten diagrams of the system, the data work and the experiments", ha="center", fontsize=13, family=FONT)
            fig.text(0.5, 0.36, wrap_text(
                "Research prototype and preliminary study. Not a medical device. Not clinically validated. Not for patient care.\n"
                "Track A (Streamlit) and Track B (FastAPI + React) are two separate applications. "
                "The trained XLM-R experiment is separate from both and its checkpoint is not loaded by either.", 95),
                ha="center", va="top", fontsize=11, family=FONT, color="#444444")
            fig.text(0.5, 0.12, "Graphic Era (Deemed to be University)  |  Internship project  |  Submission: 14 December 2026", ha="center", fontsize=10, family=FONT, color="#666666")
        text_page(pdf, cover)

        # table of contents (page numbers: cover=1, toc=2, diagrams start at 3)
        def toc(fig):
            fig.text(0.07, 0.92, "Contents", fontsize=24, weight="bold", family=FONT, color="#1F3A5F")
            y = 0.84
            for i, (stem, title, _, status) in enumerate(ITEMS):
                fig.text(0.07, y, f"{i + 1}.  {title}", fontsize=13, family=FONT)
                fig.text(0.93, y, str(i + 3), fontsize=13, family=FONT, ha="right")
                fig.text(0.10, y - 0.028, f"{stem}.drawio  |  {status}", fontsize=8.5, family=FONT, color="#666666")
                y -= 0.075
            fig.text(0.07, 0.05, wrap_text(
                "How these pages were made: each diagram is drawn from its editable .drawio file by render_drawio_pdf.py. This is not a draw.io export. "
                "Arrows are re-routed by a simple rule and can differ slightly from draw.io's own routing. The .drawio files remain the editable source.", 150),
                fontsize=8, family=FONT, color="#555555", va="bottom")
        text_page(pdf, toc)

        for i, (stem, title, expl, status) in enumerate(ITEMS):
            cells = load(HERE / f"{stem}.drawio")
            fig = plt.figure(figsize=(PAGE_W, PAGE_H))
            fig.text(0.03, 0.965, f"{i + 1}. {title}", fontsize=17, weight="bold", family=FONT, color="#1F3A5F", va="center")
            col = "#B00020" if "historical" in status.lower() or "superseded" in status.lower() else "#2E7D32"
            fig.text(0.97, 0.965, status, fontsize=9.5, family=FONT, color=col, ha="right", va="center")
            fig.text(0.03, 0.935, wrap_text(expl, 175), fontsize=8.6, family=FONT, va="top", color="#222222")
            ax = fig.add_axes([0.02, 0.04, 0.96, 0.80])
            draw_diagram(ax, cells)
            fig.text(0.03, 0.012, f"Source: diagrams/{stem}.drawio   |   Page {i + 3}", fontsize=7.5, family=FONT, color="#777777")
            pdf.savefig(fig); plt.close(fig)
        info = pdf.infodict()
        info["Title"] = "MediTriageAI Complete Architecture Diagrams"
        info["Subject"] = "Rendered from .drawio XML (not a draw.io export)"
    print("wrote", OUT)


if __name__ == "__main__":
    main()
