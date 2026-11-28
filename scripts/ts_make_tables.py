"""Generate paper tables (LaTeX) + results/triagesafe/SUMMARY_*.md from result JSONs.

Numbers in the paper come ONLY from here - never typed by hand.
Usage: python scripts/ts_make_tables.py [--final]
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R, P = ROOT / "results" / "triagesafe", ROOT / "paper"
P.mkdir(exist_ok=True)

ap = argparse.ArgumentParser()
ap.add_argument("--final", action="store_true")
a = ap.parse_args()
mode = "final" if a.final else "dev"
split_key = "test" if a.final else "valB"

ROW_END = r" \\"
NAMES = {
    "majority": "Majority class",
    "vitals_lgbm": "Vitals only (LightGBM)",
    "text_tfidf_lr": "Text only (TF-IDF + LR)",
    "fusion_lgbm": "Text + vitals (LightGBM)",
    "fusion_lgbm_sqrtw": r"Text + vitals (LightGBM, $\sqrt{w}$)",
}
CONDS = ["english", "hinglish", "hindi", "mixed", "heldout_hinglish", "heldout_hindi"]


def f(x):
    return f"{x:.3f}"


def tabular(colspec, header, rows):
    return "\n".join([r"\begin{tabular}{" + colspec + "}", r"\toprule", header + ROW_END, r"\midrule",
                      *rows, r"\bottomrule", r"\end{tabular}", ""])


md = []

# ---- baselines -------------------------------------------------------------------------
bj = R / f"baselines_{mode}.json"
b = json.loads(bj.read_text())["results"] if bj.exists() else {}
rows = []
md.append("| model | decision | acc | macro-F1 | bAcc | QWK | S1 rec | S2 rec | crit under |")
md.append("|---|---|---|---|---|---|---|---|---|")
for k, nm in NAMES.items():
    for tag, lab in (("argmax", "argmax"), ("logit_adjusted", "+LA")):
        m = b.get(k, {}).get(f"{split_key}_{tag}")
        if m is None:
            continue
        cells = [f(m["accuracy"]), f(m["macro_f1"]), f(m["balanced_accuracy"]), f(m["qwk"]),
                 f(m["per_class_recall"][0]), f(m["per_class_recall"][1]), f(m["critical_under_triage_rate"])]
        rows.append(" & ".join([nm, lab, *cells]) + ROW_END)
        md.append("| " + " | ".join([nm, lab, *cells]) + " |")
(P / "tab_baselines.tex").write_text(tabular(
    "llccccccc", r"Model & Decision & Acc & Macro-F1 & Bal.Acc & QWK & S1 rec. & S2 rec. & Crit.\,under", rows))

# ---- conformal ------------------------------------------------------------------------
for c in sorted(R.glob(f"conformal_*_{mode}.json")):
    d = json.loads(c.read_text())
    tag = d["model"].replace("/", "_")
    rows = []
    md += ["", f"### CRC ({d['model']}, {mode})", "| alpha | crit miss | flag rate | PPV | acc |", "|---|---|---|---|---|"]
    for op in d["operating_points"]:
        k = op["critical"]
        rows.append(" & ".join([f"{op['alpha']:.2f}", f(op["lam_critical"]), f(k["s1_recall_as_critical"]),
                                f(k["s2_recall_as_critical"]), f(k["critical_miss"]), f(k["flag_rate"]),
                                f(k["flag_ppv"]), f(k["accuracy"])]) + ROW_END)
        md.append(f"| {op['alpha']:.2f} | {k['critical_miss']:.4f} | {k['flag_rate']:.3f} | {k['flag_ppv']:.3f} | {k['accuracy']:.3f} |")
    (P / f"tab_crc_{tag}.tex").write_text(tabular(
        "cccccccc", r"$\alpha$ & $\hat\lambda$ & S1 flagged & S2 flagged & Crit. miss & Flag rate & Flag PPV & Acc", rows))
    rows = [" & ".join([f"{r['alpha']:.2f}", f"{r['mean_critical_miss']:.4f}", f"{r['p95_critical_miss']:.4f}",
                        f"{r['max_critical_miss']:.4f}", f"{r['frac_reps_above_alpha']:.2f}"]) + ROW_END
            for r in d["coverage_check"]]
    (P / f"tab_cov_{tag}.tex").write_text(tabular(
        "ccccc", r"$\alpha$ & mean miss & p95 miss & max miss & reps $>\alpha$", rows))

# ---- multilingual (CPU study) ----------------------------------------------------------
ml = R / "multilingual_local.json"
if ml.exists():
    d = json.loads(ml.read_text())["results"]
    rows = [" & ".join(["English-only" if k.startswith("english") else "Lexicon-augmented",
                        *[f(d[k][c]["macro_f1"]) for c in CONDS]]) + ROW_END for k in d]
    (P / "tab_multilingual_local.tex").write_text(tabular(
        "lcccccc", r"Training & En & Hinglish & Hindi & Mixed & Held-out Hing. & Held-out Hindi", rows))

# ---- pod runs ---------------------------------------------------------------------------
pod = sorted(R.glob(f"*/metrics_{mode}.json"))
if pod:
    rows = []
    for pth in pod:
        d = json.loads(pth.read_text())["conditions"]
        name = pth.parent.name.replace("_", r"\_")
        rows.append(" & ".join([name, *[f(d[c][split_key]["macro_f1"]) if c in d and split_key in d[c] else "--" for c in CONDS]]) + ROW_END)
    (P / "tab_pod.tex").write_text(tabular(
        "lcccccc", r"Run & En & Hinglish & Hindi & Mixed & Held-out Hing. & Held-out Hindi", rows))
    # validation-half table: every run x every language condition (TEST was only scored for English/mixed on ablation runs)
    rows = []
    for pth in pod:
        d = json.loads(pth.read_text())["conditions"]
        name = pth.parent.name.replace("_", r"\_")
        rows.append(" & ".join([name, *[f(d[c]["valB"]["macro_f1"]) if c in d else "--" for c in CONDS]]) + ROW_END)
    (P / "tab_pod_valB.tex").write_text(tabular(
        "lcccccc", r"Run & En & Hinglish & Hindi & Mixed & Held-out Hing. & Held-out Hindi", rows))

(R / f"SUMMARY_{mode}.md").write_text("\n".join(md) + "\n")
print("tables written to", P, "| mode:", mode)
