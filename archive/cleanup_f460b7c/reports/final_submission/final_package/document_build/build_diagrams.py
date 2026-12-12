"""Render the report diagrams (matplotlib; no network, no Mermaid CLI).
Usage: python build_diagrams.py <assets_dir>
Each figure mirrors the Mermaid sources in the Markdown report."""
import sys, textwrap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = sys.argv[1]
FONT = "DejaVu Sans"
C = dict(blue="#DCE9F7", green="#DDF0E1", amber="#FBEBC8", grey="#ECECEC",
         red="#F8D9D5", violet="#E7E0F3", edge="#44546A")


def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis("off")
    return fig, ax


def group(ax, x, y, w, h, title, fc="#FAFAFA"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.08",
                                fc=fc, ec="#8A97A8", lw=1.0, ls="--"))
    ax.text(x + 0.12, y + h - 0.12, title, fontsize=8.5, fontweight="bold",
            va="top", ha="left", color="#1F2D3D", family=FONT)


def box(ax, x, y, w, h, text, fc="blue", fs=7.6, bold_first=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.07",
                                fc=C.get(fc, fc), ec=C["edge"], lw=0.9))
    ax.text(x + w / 2, y + h / 2, text, fontsize=fs, ha="center", va="center",
            family=FONT, color="#111", linespacing=1.25)
    return (x, y, w, h)


def arrow(ax, a, b, label=None, rad=0.0):
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(
        arrowstyle="-|>", color="#33415C", lw=1.1, shrinkA=0, shrinkB=0,
        connectionstyle=f"arc3,rad={rad}"))
    if label:
        ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + 0.07, label, fontsize=6.6,
                ha="center", va="bottom", color="#33415C", family=FONT)


def right(b): return (b[0] + b[2], b[1] + b[3] / 2)
def left(b): return (b[0], b[1] + b[3] / 2)
def top(b): return (b[0] + b[2] / 2, b[1] + b[3])
def bottom(b): return (b[0] + b[2] / 2, b[1])


def wrap(s, n): return "\n".join(textwrap.fill(p, n) for p in s.split("\n"))


# ---------------------------------------------------------------- Figure 6.1
def fig61():
    W, H = 7.4, 8.2
    fig, ax = canvas(W, H)
    # Track A
    group(ax, 0.1, 4.55, 7.2, 3.55, "Track A: Streamlit research prototype (localhost:8791)")
    b_in = box(ax, 0.3, 5.9, 1.1, 0.8, "Browser\ninput", "blue")
    b_sf = box(ax, 1.75, 5.55, 1.95, 1.5, wrap("prototype/safety.py\nvalidation, script detection, RULE-BASED red-flag screen", 22), "red")
    b_hx = box(ax, 4.2, 6.5, 2.9, 0.95, wrap("prototype/hx_demo.py\nTF-IDF + logistic regression; abstains if p < 0.35", 38), "green")
    b_en = box(ax, 4.2, 5.35, 2.9, 1.0, wrap("prototype/engine.py\nXLM-R dual-head path; UNTRAINED step-0 checkpoint (mechanics only)", 30), "amber")
    b_ai = box(ax, 4.2, 4.65, 2.9, 0.6, "prototype/ai_layer.py\noptional external note, off by default", "grey", fs=6.6)
    arrow(ax, right(b_in), left(b_sf))
    for tgt in (b_hx, b_en, b_ai):
        arrow(ax, right(b_sf), left(tgt))
    # Track B
    group(ax, 0.1, 2.1, 7.2, 2.25, "Track B: FastAPI + React, English ED application (localhost:8000)")
    r = box(ax, 0.3, 2.9, 1.1, 0.8, "React\nSPA", "blue")
    a = box(ax, 1.75, 2.75, 1.7, 1.1, wrap("POST /api/predict\npydantic validation", 18), "violet")
    m = box(ax, 3.9, 3.05, 3.2, 1.0, wrap("MiniLM embeddings + TF-IDF + vitals -> LightGBM -> ESI probabilities, conformal threshold", 40), "green")
    l = box(ax, 3.9, 2.25, 3.2, 0.6, wrap("Hindi/Hinglish lexicon re-rendering of the English input", 42), "grey", fs=7)
    arrow(ax, right(r), left(a)); arrow(ax, right(a), left(m)); arrow(ax, right(a), left(l))
    # Experiment
    group(ax, 0.1, 0.1, 7.2, 1.8, "Separate research experiment: NOT loaded by Track A or Track B")
    t = box(ax, 0.3, 0.9, 2.2, 0.65, "scripts/xlmr/train_xlmr.py", "blue", fs=7.2)
    v = box(ax, 0.3, 0.2, 2.2, 0.55, "scripts/xlmr/eval_xlmr.py", "blue", fs=7.2)
    c = box(ax, 3.6, 0.45, 3.5, 1.0, wrap("results/xlmr_base_hx_urgency/\nfine-tuned checkpoint, metrics, predictions", 36), "amber")
    arrow(ax, right(t), left(c)); arrow(ax, right(v), left(c))
    fig.savefig(f"{OUT}/fig_6_1_tracks.png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- Figure 6.2
def fig62():
    W, H = 7.0, 8.4
    fig, ax = canvas(W, H)
    cx = 3.5
    def col(y, h, text, fc, w=4.6):
        return box(ax, cx - w / 2, y, w, h, wrap(text, 62), fc, fs=8)
    b1 = col(7.5, 0.7, "Authored lexicon: 86 concept families", "blue")
    b2 = col(6.55, 0.7, "Seeded scenario generator (367 scenarios in v1.0)", "blue")
    b3 = col(5.6, 0.7, "Label assigned from the specification before wording", "amber")
    b4 = col(4.65, 0.7, "Render: English, Hindi (Devanagari), Romanized Hindi, Hinglish", "blue")
    b5 = col(3.7, 0.7, "HX v1.0 -> v1.1 -> v1.2 (hash-checked)", "blue")
    b6 = col(2.75, 0.7, "Split S2 by family: 45 / 16 / 25 families", "violet")
    for p, q in ((b1, b2), (b2, b3), (b3, b4), (b4, b5), (b5, b6)):
        arrow(ax, bottom(p), top(q))
    tr = box(ax, 0.2, 1.45, 2.1, 0.85, "Train\n2,532 docs", "green", fs=8)
    dv = box(ax, 2.45, 1.45, 2.1, 0.85, wrap("Dev: 956 docs; model and checkpoint selection", 22), "green", fs=7.6)
    ev = box(ax, 4.7, 1.45, 2.1, 0.85, wrap("Eval: 1,404 docs; scored once; EXPOSED, not sealed", 22), "red", fs=7.6)
    for t in (tr, dv, ev):
        arrow(ax, bottom(b6), top(t))
    tf = box(ax, 0.2, 0.25, 3.0, 0.7, "TF-IDF + logistic regression", "grey", fs=8)
    xl = box(ax, 3.8, 0.25, 3.0, 0.7, wrap("xlm-roberta-base fine-tuning (embeddings frozen)", 30), "grey", fs=8)
    arrow(ax, bottom(tr), top(tf)); arrow(ax, bottom(tr), top(xl))
    ax.text(3.5, -0.2, "Both models are scored with macro-F1, under-triage, per-class and per-language metrics",
            ha="center", fontsize=7.4, style="italic", family=FONT, color="#33415C")
    fig.savefig(f"{OUT}/fig_6_2_dataset_pipeline.png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- Figure 6.3
def fig63():
    W, H = 7.2, 3.9
    fig, ax = canvas(W, H)
    x = [0.1, 1.55, 3.0, 4.45, 5.9]
    labs = [("Text\n(max 64\ntokens)", "blue"),
            ("SentencePiece\ntokenizer\n(xlm-roberta-\nbase)", "blue"),
            ("Word\nembeddings\nFROZEN\n(~192 M\nparameters)", "red"),
            ("12 transformer\nlayers\nTRAINABLE", "green"),
            ("Classification\nhead\n(7 outputs)", "green")]
    bs = []
    for xi, (t, fc) in zip(x, labs):
        bs.append(box(ax, xi, 1.9, 1.15, 1.3, t, fc, fs=7.0))
    for p, q in zip(bs, bs[1:]):
        arrow(ax, right(p), left(q))
    out = box(ax, 1.2, 0.55, 4.8, 0.65, "U1   U2   U3   U4   U5   INSUFF   OOS", "amber", fs=8.5)
    arrow(ax, bottom(bs[4]), top(out), rad=0)
    ax.text(3.6, 3.65, "Trainable parameters: 85,650,439 of 278,049,031", ha="center",
            fontsize=8.5, fontweight="bold", family=FONT, color="#1F2D3D")
    fig.savefig(f"{OUT}/fig_6_3_xlmr_model.png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- Figure 3.2
def fig32():
    W, H = 7.2, 8.6
    fig, ax = canvas(W, H)
    stages = [
        ("1. Initial architecture (original report)", "Proposed dual-head XLM-R pipeline with extended vocabulary. Claims of 17,996 records and ~89.9% / ~88.0%.", "amber"),
        ("2. Historical audit", "Claims checked against code, logs and data. Only an untrained step-0 checkpoint exists; data and several details differ.", "red"),
        ("3. Dataset reconstruction", "MEDiTRIAGEAI-HX: 86 concept families, four language forms, shortcut audit, family-level split S2.", "blue"),
        ("4. TF-IDF baseline", "Fixed word / character models and controls. Urgency macro-F1 0.489 (dev), 0.537 (eval).", "green"),
        ("5. XLM-R experiment", "One run of xlm-roberta-base, CPU, frozen embeddings. Macro-F1 0.525 (dev), 0.625 (eval); intervals overlap.", "green"),
        ("6. Final prototype", "Track A Streamlit demonstrator with rule-based red-flag screen; fine-tuned checkpoint NOT integrated.", "violet"),
    ]
    y = H - 1.15
    prev = None
    for i, (h, d, fc) in enumerate(stages):
        b = box(ax, 0.3, y, 6.6, 1.0, "", fc)
        ax.text(0.5, y + 0.78, h, fontsize=8.6, fontweight="bold", va="top", family=FONT, color="#10202F")
        ax.text(0.5, y + 0.5, textwrap.fill(d, 88), fontsize=7.4, va="top", family=FONT, color="#111", linespacing=1.3)
        if prev is not None:
            arrow(ax, bottom(prev), top(b))
        prev = b
        y -= 1.38
    fig.savefig(f"{OUT}/fig_3_2_evolution.png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    fig61(); fig62(); fig63(); fig32()
    print("diagrams written")
