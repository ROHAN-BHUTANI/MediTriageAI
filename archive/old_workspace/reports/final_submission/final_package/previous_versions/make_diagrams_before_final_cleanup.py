"""Generate the five editable draw.io diagrams and matching PNG exports from ONE specification.
draw.io / diagrams.net desktop is not installed on this machine, so the PNGs are rendered by this
script (matplotlib) from the same geometry that is written to the .drawio files. Open the .drawio
files in diagrams.net to edit them; re-export from there if you change them.
Usage: python make_diagrams.py   (writes into this folder)"""
import pathlib, html
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

OUT = pathlib.Path(__file__).parent

KIND = {  # fill, stroke, dashed, font colour
    "proposed":  ("#FFF2CC", "#D6B656", True,  "#000000"),
    "impl":      ("#D5E8D4", "#82B366", False, "#000000"),
    "exp":       ("#DAE8FC", "#6C8EBF", False, "#000000"),
    "untrained": ("#EEEEEE", "#B85450", True,  "#7A1F1B"),
    "rule":      ("#F8CECC", "#B85450", False, "#000000"),
    "data":      ("#FFFFFF", "#666666", False, "#000000"),
    "note":      ("#FAFAFA", "#999999", True,  "#333333"),
    "frozen":    ("#E1D5E7", "#9673A6", False, "#000000"),
    "group":     ("#FCFCFC", "#999999", True,  "#333333"),
}
LEGEND = {
    "proposed": "Proposed / historical (original report)",
    "impl": "Implemented and working",
    "exp": "Experimental (research run)",
    "untrained": "Untrained / demonstration only",
    "rule": "Rule-based (not machine learning)",
    "frozen": "Frozen parameters",
    "note": "Optional / off by default",
    "data": "Data / interface",
}


class Diagram:
    def __init__(self, name, title, w, h, legend=()):
        self.name, self.title, self.w, self.h = name, title, w, h
        self.nodes, self.edges, self.ids = [], [], {}
        self.legend = legend
        self.labels = {}

    def node(self, nid, x, y, w, h, lines, kind="impl", size=12):
        if isinstance(lines, str): lines = lines.split("\n")
        self.nodes.append(dict(id=nid, x=x, y=y, w=w, h=h, lines=lines, kind=kind, size=size))
        self.ids[nid] = self.nodes[-1]

    def group(self, nid, x, y, w, h, title):
        self.nodes.insert(0, dict(id=nid, x=x, y=y, w=w, h=h, lines=[title], kind="group", size=12))
        self.ids[nid] = self.nodes[0]

    def edge(self, a, b, label="", dashed=False, bidir=False):
        self.edges.append(dict(a=a, b=b, label=label, dashed=dashed, bidir=bidir))

    # ---------------- geometry for edges
    def anchors(self, a, b):
        A, B = self.ids[a], self.ids[b]
        ac = (A["x"] + A["w"] / 2, A["y"] + A["h"] / 2); bc = (B["x"] + B["w"] / 2, B["y"] + B["h"] / 2)
        dx, dy = bc[0] - ac[0], bc[1] - ac[1]
        if abs(dx) / (A["w"] / 2 + B["w"] / 2) >= abs(dy) / (A["h"] / 2 + B["h"] / 2):
            sx = 1 if dx > 0 else -1
            lo = max(A["y"], B["y"]) + 12; hi = min(A["y"] + A["h"], B["y"] + B["h"]) - 12
            yy = (lo + hi) / 2 if lo <= hi else None
            ya, yb = (yy, yy) if yy is not None else (ac[1], bc[1])
            p = (A["x"] + (A["w"] if sx > 0 else 0), ya); q = (B["x"] + (0 if sx > 0 else B["w"]), yb)
        else:
            sy = 1 if dy > 0 else -1
            lo = max(A["x"], B["x"]) + 12; hi = min(A["x"] + A["w"], B["x"] + B["w"]) - 12
            xx = (lo + hi) / 2 if lo <= hi else None
            xa, xb = (xx, xx) if xx is not None else (ac[0], bc[0])
            p = (xa, A["y"] + (A["h"] if sy > 0 else 0)); q = (xb, B["y"] + (0 if sy > 0 else B["h"]))
        return p, q

    # ---------------- legend nodes are appended as real shapes so they are editable in draw.io
    def add_legend(self):
        kinds = list(self.legend)
        x0, y0 = 20, self.h - 38 * ((len(kinds) + 2) // 3) - 10
        for i, k in enumerate(kinds):
            cx = x0 + (i % 3) * 360; cy = y0 + (i // 3) * 38
            self.node(f"legend_{k}", cx, cy, 340, 28, self.labels.get(k, LEGEND[k]), k, size=11)

    # ---------------- draw.io XML
    def drawio(self):
        def style(k, size, group=False):
            f, s, d, fc = KIND[k]
            st = (f"rounded=1;whiteSpace=wrap;html=1;fillColor={f};strokeColor={s};fontColor={fc};"
                  f"fontSize={size};arcSize=8;{'dashed=1;' if d else ''}strokeWidth=1.5;")
            if group: st += "verticalAlign=top;align=left;spacingLeft=8;fontStyle=1;container=0;"
            return st
        cells = ['<mxCell id="0"/>', '<mxCell id="1" parent="0"/>']
        cells.append(f'<mxCell id="title" value="{html.escape(self.title)}" style="text;html=1;align=left;'
                     f'verticalAlign=middle;fontSize=16;fontStyle=1;" vertex="1" parent="1"><mxGeometry x="20" y="8" '
                     f'width="{self.w - 40}" height="28" as="geometry"/></mxCell>')
        for n in self.nodes:
            if n["kind"] == "group":
                val = f"<b>{html.escape(n['lines'][0])}</b>"
                st = style("group", n["size"], True)
            else:
                body = [f"<b>{html.escape(n['lines'][0])}</b>"] + [html.escape(t) for t in n["lines"][1:]]
                val = "<br>".join(body)
                st = style(n["kind"], n["size"])
            cells.append(f'<mxCell id="{n["id"]}" value="{html.escape(val, quote=True)}" style="{st}" vertex="1" parent="1">'
                         f'<mxGeometry x="{n["x"]}" y="{n["y"]}" width="{n["w"]}" height="{n["h"]}" as="geometry"/></mxCell>')
        for i, e in enumerate(self.edges):
            st = ("edgeStyle=orthogonalEdgeStyle;rounded=1;html=1;endArrow=block;endFill=1;strokeWidth=1.8;fontSize=11;"
                  + ("dashed=1;" if e["dashed"] else "") + ("startArrow=block;startFill=1;" if e["bidir"] else ""))
            cells.append(f'<mxCell id="e{i}" value="{html.escape(e["label"], quote=True)}" style="{st}" edge="1" parent="1" '
                         f'source="{e["a"]}" target="{e["b"]}"><mxGeometry relative="1" as="geometry"/></mxCell>')
        xml = (f'<mxfile host="app.diagrams.net"><diagram name="{html.escape(self.name)}" id="{self.name}">'
               f'<mxGraphModel dx="1200" dy="800" grid="1" gridSize="10" guides="1" tooltips="1" connect="1" arrows="1" '
               f'fold="1" page="1" pageScale="1" pageWidth="{self.w}" pageHeight="{self.h}" math="0" shadow="0">'
               f'<root>{"".join(cells)}</root></mxGraphModel></diagram></mxfile>')
        return xml

    # ---------------- PNG
    def png(self, path, dpi=200):
        fig = plt.figure(figsize=(self.w / 100, self.h / 100), dpi=dpi)
        ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, self.w); ax.set_ylim(self.h, 0); ax.axis("off")
        ax.text(20, 22, self.title, fontsize=16 * 0.72, fontweight="bold", va="center", family="DejaVu Sans")
        for n in self.nodes:
            f, s, d, fc = KIND[n["kind"]]
            ax.add_patch(FancyBboxPatch((n["x"], n["y"]), n["w"], n["h"], boxstyle="round,pad=0,rounding_size=8",
                                        fc=f, ec=s, lw=1.5, ls="--" if d else "-", zorder=1 if n["kind"] == "group" else 2))
            if n["kind"] == "group":
                ax.text(n["x"] + 8, n["y"] + 6, n["lines"][0], fontsize=12 * 0.72, fontweight="bold", va="top",
                        color=fc, family="DejaVu Sans", zorder=3)
                continue
            size = n["size"]
            longest = max(len(t) for t in n["lines"])
            while size > 8 and longest * size * 0.58 > n["w"] - 14: size -= 0.5
            lh = size * 1.32
            total = lh * len(n["lines"]); y0 = n["y"] + n["h"] / 2 - total / 2 + lh / 2
            for i, t in enumerate(n["lines"]):
                ax.text(n["x"] + n["w"] / 2, y0 + i * lh, t, fontsize=size * 0.72, ha="center", va="center",
                        fontweight="bold" if i == 0 else "normal", color=fc, family="DejaVu Sans", zorder=4)
        for e in self.edges:
            p, q = self.anchors(e["a"], e["b"])
            ax.annotate("", xy=q, xytext=p, zorder=5, arrowprops=dict(
                arrowstyle="<|-|>" if e["bidir"] else "-|>", color="#333333", lw=1.8, ls="--" if e["dashed"] else "-",
                shrinkA=0, shrinkB=0, mutation_scale=14))
            if e["label"]:
                ax.text((p[0] + q[0]) / 2, (p[1] + q[1]) / 2 - 6, e["label"], fontsize=11 * 0.72, ha="center", va="bottom",
                        color="#333333", family="DejaVu Sans", zorder=6,
                        bbox=dict(fc="white", ec="none", pad=1.0, alpha=0.85))
        fig.savefig(path, dpi=dpi, facecolor="white")
        plt.close(fig)

    def save(self):
        self.add_legend()
        (OUT / f"{self.name}.drawio").write_text(self.drawio(), encoding="utf-8")
        self.png(OUT / f"{self.name}.png")


# =====================================================================  1. ORIGINAL PROPOSED ARCHITECTURE
d = Diagram("ORIGINAL_PROPOSED_ARCHITECTURE", "Original proposed architecture (historical: redrawn from the original report's Fig. 3.1; NOT the audited implementation)", 1160, 940,
            ["proposed", "note"])
d.labels["note"] = "Audit annotation"
d.group("g_data", 250, 70, 270, 380, "Data pipeline (MediTriageDataset)")
d.group("g_emb", 570, 70, 320, 380, "Warm-start embedding layer")
d.node("prompt", 20, 100, 190, 70, ["Patient / frontend", "input text prompt"], "proposed")
d.node("csv", 20, 220, 190, 100, ["dataset.csv", "15,996 train / 2,000 val", "(claimed; file not found)"], "proposed")
d.node("tok", 275, 115, 220, 80, ["Hinglish tokenizer", "+7 custom tokens"], "proposed")
d.node("pad", 275, 235, 220, 70, ["Sequence padding", "MAX_LEN = 64"], "proposed")
d.node("dl", 275, 345, 220, 70, ["PyTorch DataLoader", "batch size = 8"], "proposed")
d.node("mat", 595, 115, 270, 80, ["Resized token matrix", "xlm-roberta-base"], "proposed")
d.node("anc", 595, 235, 270, 180, ["Semantic anchoring", "drd -> pain", "bkar -> fever", "shans -> breath", "(cloned pre-trained weights)"], "proposed")
d.node("bb", 595, 500, 270, 90, ["Shared backbone", "XLM-RoBERTa-base", "768-d hidden state"], "proposed")
d.node("cls", 275, 500, 250, 90, ["[CLS] token pooling", "last_hidden_state[:, 0, :]"], "proposed")
d.node("h1", 20, 670, 250, 100, ["Specialist classification head", "Linear 768->256 -> ReLU", "-> 10 classes"], "proposed")
d.node("h2", 300, 670, 250, 100, ["Triage severity head", "Linear 768->256 -> ReLU", "-> 5 levels"], "proposed")
d.node("o1", 20, 810, 250, 60, ["Medical specialist", "(GP, cardio, derm ...)"], "proposed")
d.node("o2", 300, 810, 250, 60, ["Triage severity level", "Level 1 -> Level 5"], "proposed")
d.node("audit", 620, 650, 520, 220, ["What the code audit found (Chapter 3 of the revised report)",
       "- dataset: no 17,996-row file; legacy data are synthetic",
       "- tokens: 39 variant tokens implemented, 3 of the original 7",
       "- anchors: canonical Hinglish spellings, not pain/fever/breath",
       "- heads: single linear layers (no 256-d MLP)",
       "- classes: 13 specialist classes, not 10; severity S1-S5",
       "- batch 8 not found (config: 32); MAX_LEN 64 used",
       "- 89.9% / 88.0% accuracy not reproducible"], "note", size=11)
d.edge("prompt", "tok", "text prompt"); d.edge("csv", "tok", "raw rows")
d.edge("tok", "pad"); d.edge("pad", "dl"); d.edge("dl", "anc", "batch input IDs")
d.edge("mat", "anc", "cloned weights"); d.edge("anc", "bb", "768-d embeddings")
d.edge("bb", "cls", "hidden states"); d.edge("cls", "h1"); d.edge("cls", "h2")
d.edge("h1", "o1", "logits"); d.edge("h2", "o2", "logits")
d.save()

# =====================================================================  2. HX ACTUAL ARCHITECTURE
d = Diagram("MEDITRIAGEAI_HX_ACTUAL_ARCHITECTURE", "MediTriageAI-HX research prototype: what is actually implemented (Track A)", 1280, 700,
            ["impl", "rule", "untrained", "note"])
d.labels["note"] = "Optional / off by default"
d.node("inp", 20, 250, 190, 130, ["Multilingual input", "English", "Devanagari Hindi", "Romanized Hindi", "Hinglish"], "data")
d.node("val", 250, 250, 200, 130, ["Input validation", "prototype/safety.py", "empty / no letters / >500 chars", "< 3 words -> insufficient info"], "impl", size=11)
d.node("proc", 490, 250, 200, 130, ["Text processing", "script detection", "word 1-2-gram TF-IDF", "(prototype/hx_demo.py)"], "impl", size=11)
d.node("red", 490, 40, 200, 130, ["Rule-based red-flag screen", "keyword rules (safety.py)", "NOT machine learning;", "not clinically validated"], "rule", size=11)
d.node("tfidf", 740, 235, 260, 160, ["TF-IDF urgency classifier", "logistic regression, trained on", "HX split S2 (train families)", "U1-U5 / INSUFF / OOS", "abstains if p < 0.35"], "impl", size=11)
d.node("xlmr", 740, 460, 260, 130, ["XLM-R demonstration path", "prototype/engine.py", "UNTRAINED step-0 checkpoint", "tokenisation / tensor shapes only"], "untrained", size=11)
d.node("out", 1040, 60, 220, 510, ["Research outputs", "- urgency level + confidence", "- red-flag banner (112 text)", "- screen vs classifier", "  disagreement warning", "- 'insufficient information'", "- research disclaimer"], "data", size=11)
d.node("ai", 250, 520, 440, 80, ["Optional external AI note (prototype/ai_layer.py)", "off unless MEDITRIAGE_AI_API_KEY is set; no patient data"], "note", size=11)
d.edge("inp", "val"); d.edge("val", "proc"); d.edge("val", "red"); d.edge("proc", "tfidf"); d.edge("proc", "xlmr")
d.edge("red", "out"); d.edge("tfidf", "out"); d.edge("xlmr", "out", "not a prediction", dashed=True)
d.save()

# =====================================================================  3. XLM-R TRAINING PIPELINE
d = Diagram("XLMR_TRAINING_PIPELINE", "XLM-R-base urgency fine-tuning: exploratory CPU experiment (one seed, one configuration)", 1280, 720,
            ["exp", "frozen", "rule", "note"])
d.labels["rule"] = "Limitation / exposed partition"
d.node("ds", 20, 70, 210, 140, ["HX v1.2 synthetic dataset", "86 concept families", "4 language forms", "AI-authored; lexicon labels"], "data", size=11)
d.node("split", 270, 70, 210, 140, ["Family-level split S2", "train 45 fam / 2,532 docs", "dev 16 / 956", "eval 25 / 1,404"], "exp", size=11)
d.node("tok", 520, 70, 210, 140, ["Tokenisation", "SentencePiece", "(xlm-roberta-base)", "max length 64"], "exp", size=11)
d.node("emb", 770, 70, 210, 140, ["Word-embedding matrix", "FROZEN (~192 M params)", "memory constraint,", "not a scientific choice"], "frozen", size=11)
d.node("bb", 1020, 70, 240, 140, ["Pretrained backbone", "xlm-roberta-base", "278,049,031 parameters", "(not trained from scratch)"], "exp", size=11)
d.node("ft", 1020, 290, 240, 170, ["Fine-tuning (CPU)", "12 layers + 7-way head", "85,650,439 trainable", "3 epochs, lr 2e-5, batch 16", "weighted CE, seed 20261214"], "exp", size=11)
d.node("dev", 770, 290, 210, 170, ["Dev checkpoint selection", "dev macro-F1 by epoch:", "0.426 / 0.499 / 0.525", "epoch 3 selected"], "exp", size=11)
d.node("ev", 520, 290, 210, 170, ["Exploratory evaluation", "eval partition scored once", "EXPOSED, no sealed test", "same records as TF-IDF"], "rule", size=11)
d.node("res", 270, 290, 210, 170, ["Results", "macro-F1 dev 0.525 / eval 0.625", "U1-U5 eval 0.572", "under-triage 30.0%", "66/160 INSUFF -> U1"], "exp", size=11)
d.node("ni", 20, 290, 210, 170, ["Not integrated", "checkpoint not loaded by", "Streamlit or FastAPI", "(Streamlit: untrained", "step-0 checkpoint)"], "note", size=11)
d.node("inc", 20, 520, 1240, 70, ["Disclosed: a duplicate training process was started by mistake (the later one was stopped); no clean re-run; one seed; confidence intervals overlap TF-IDF"], "rule", size=11)
d.edge("ds", "split"); d.edge("split", "tok"); d.edge("tok", "emb"); d.edge("emb", "bb"); d.edge("bb", "ft")
d.edge("ft", "dev"); d.edge("dev", "ev"); d.edge("ev", "res"); d.edge("res", "ni", dashed=True)
d.save()

# =====================================================================  4. STREAMLIT PROTOTYPE
d = Diagram("STREAMLIT_PROTOTYPE_ARCHITECTURE", "Track A: Streamlit research prototype (prototype/, localhost:8791)", 1260, 790,
            ["impl", "rule", "untrained", "note"])
d.labels["note"] = "Optional / not loaded"
d.node("br", 20, 250, 160, 90, ["Browser", "localhost:8791"], "data")
d.node("app", 220, 150, 260, 290, ["prototype/app.py", "Streamlit UI, 8 tabs:", "Research demo (HX baseline)", "Prediction", "Tokens & pipeline", "Embeddings", "Model info", "AI assist (optional)", "Experiment", "Limitations"], "impl", size=11)
d.node("saf", 540, 40, 270, 100, ["prototype/safety.py", "validate(), detect_language()", "red_flags(): keyword rules"], "rule", size=11)
d.node("hx", 540, 170, 270, 100, ["prototype/hx_demo.py", "HXBaseline: TF-IDF + LR", "abstain if p < 0.35"], "impl", size=11)
d.node("eng", 540, 300, 270, 100, ["prototype/engine.py", "XLM-R dual-head inference", "MAX_LEN 64"], "untrained", size=11)
d.node("ai", 540, 430, 270, 100, ["prototype/ai_layer.py", "optional external note", "off unless API key is set"], "note", size=11)
d.node("art", 880, 170, 360, 100, ["prototype/artifacts/hx_tfidf_baseline.joblib", "rebuild: scripts/hx/exp_baselines_s2.py"], "data", size=11)
d.node("ck", 880, 300, 360, 100, ["results/xlm_roberta_large/checkpoint.pt", "UNTRAINED: epoch 0, global step 0", "(folder name misleading: xlm-roberta-base)"], "untrained", size=11)
d.node("llm", 880, 430, 360, 100, ["External LLM API", "not used by default; never enter", "real patient data"], "note", size=11)
d.node("ft", 880, 560, 360, 80, ["results/xlmr_base_hx_urgency/ (fine-tuned)", "NOT loaded by this application"], "note", size=11)
d.edge("br", "app", bidir=True)
for m in ("saf", "hx", "eng", "ai"): d.edge("app", m)
d.edge("hx", "art"); d.edge("eng", "ck"); d.edge("ai", "llm", dashed=True)
d.save()

# =====================================================================  5. FASTAPI + REACT
d = Diagram("FASTAPI_REACT_ARCHITECTURE", "Track B: FastAPI + React English emergency-department application (separate from Track A)", 1300, 700,
            ["impl", "untrained", "data"])
d.labels["untrained"] = "Not multilingual inference"
d.labels["data"] = "Local, credentialed-data derivative"
d.node("br", 20, 250, 150, 90, ["Browser", "127.0.0.1:8000"], "data")
d.node("spa", 210, 200, 230, 190, ["React + Vite SPA", "frontend/ (built: frontend/dist)", "complaint + vitals form", "voice-dictation button uses a", "browser speech service: avoid"], "impl", size=11)
d.node("api", 480, 190, 250, 210, ["FastAPI: dashboard/api.py", "GET /api/health", "GET /api/map, /api/search", "POST /api/predict", "(pydantic validation)", "serves frontend/dist"], "impl", size=11)
d.node("feat", 780, 50, 260, 100, ["Feature pipeline", "TF-IDF + multilingual MiniLM", "retrieval features + vitals"], "impl", size=11)
d.node("lgb", 780, 200, 260, 100, ["LightGBM classifier", "ESI 1-5 probabilities"], "impl", size=11)
d.node("crc", 780, 350, 260, 100, ["Conformal threshold", "(risk control on ESI output)"], "impl", size=11)
d.node("lex", 780, 500, 260, 110, ["Hindi / Hinglish rendering", "lexicon re-rendering of the", "English input (dashboard/api.py,", "triagesafe/multilingual.py)"], "untrained", size=11)
d.node("art", 1080, 200, 200, 130, ["Local artifacts", "data/dashboard/", "model.txt, meta.pkl", "(git-ignored)"], "data", size=11)
d.node("src", 1080, 380, 200, 130, ["Source data", "MIMIC-IV-ED (credentialed)", "stays on this machine", "English only"], "data", size=11)
d.edge("br", "spa", bidir=True); d.edge("spa", "api", "POST /api/predict"); d.edge("api", "feat"); d.edge("feat", "lgb"); d.edge("lgb", "crc")
d.edge("api", "lex"); d.edge("art", "lgb"); d.edge("src", "art", "derived", dashed=True)
d.save()
# =====================================================================  6. RESPONSE ENHANCEMENT LAYER
d = Diagram("RESPONSE_ENHANCEMENT_ARCHITECTURE", "Response Explanation layer, separate from the classifier (UI feature; not part of the evaluated experiments)", 1300, 720,
            ["impl", "rule", "note", "data"])
d.labels["impl"] = "Existing system (unchanged)"; d.labels["rule"] = "Rule-based / deterministic"; d.labels["note"] = "Optional: needs API key + consent"; d.labels["data"] = "Input / output"
d.group("g1", 190, 30, 330, 400, "Existing system: decides everything")
d.group("g2", 590, 30, 420, 400, "Response enhancer: communication only")
d.node("in", 20, 65, 150, 90, ["User complaint", "English / Hindi /", "Hinglish"], "data")
d.node("val", 210, 70, 290, 80, ["safety.validate / too_short", "language script detection"], "rule", size=11)
d.node("rf", 210, 190, 290, 80, ["Red-flag screen", "rule-based keywords"], "rule", size=11)
d.node("clf", 210, 310, 290, 90, ["TF-IDF classifier (prototype/hx_demo.py)", "urgency label + raw score; abstains p<0.35"], "impl", size=11)
d.node("lock", 610, 310, 380, 90, ["LOCKED copy: urgency label, abstention,", "red-flag list, emergency note", "(never passed to or edited by an LLM)"], "rule", size=11)
d.node("tpl", 610, 190, 380, 100, ["Template generator (offline, deterministic)", "English / Hindi / Hinglish, 5 sections", "NOT an LLM"], "rule", size=11)
d.node("llm", 610, 70, 380, 100, ["Optional LLM restatement of the complaint", "env MEDITRIAGE_AI_API_KEY + user consent", "output validated; discarded on any doubt"], "note", size=11)
d.node("out", 1040, 190, 240, 130, ["Explanation shown in Streamlit", "1 understanding  2 estimate", "3 how produced  4 safety", "5 uncertainty"], "data", size=11)
d.node("ui", 190, 470, 1090, 80, ["Streamlit shows the ORIGINAL model output and the red-flag screen separately, unchanged, above the explanation.", "If any step fails, the deterministic text is shown. Invariant check: label and warnings unchanged."], "data", size=11)
d.edge("in", "val"); d.edge("val", "rf"); d.edge("rf", "clf")
d.edge("clf", "lock", "copied")
d.edge("lock", "tpl"); d.edge("tpl", "out"); d.edge("llm", "tpl", "adds one section-1 line only", dashed=True)
d.save()
print("diagrams written:", [p.name for p in sorted(OUT.glob("*.drawio"))])
