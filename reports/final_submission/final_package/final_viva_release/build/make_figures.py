"""Generate every chart/diagram for the final report and viva deck from project artifacts.
Reads only aggregate result files (no patient-level or third-party text). Run from the repo root:
    python reports/final_submission/final_package/final_viva_release/build/make_figures.py
Stream D files live in the older workspace's archive copy inside this repo (archive/old_workspace/...).
"""
import json, os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 5))
OUT = os.path.join(ROOT, "reports", "final_submission", "final_package", "final_viva_release", "figures")
os.makedirs(OUT, exist_ok=True)
NAVY, TEAL, AMBER, RED, GREY, LIGHT = "#1F3A5F", "#2A9D8F", "#E9A23B", "#C8553D", "#8A94A6", "#EEF2F7"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#555", "axes.titleweight": "bold"})

def J(p):
    with open(os.path.join(ROOT, p), encoding="utf-8") as f:
        return json.load(f)

def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", name)

# ---------------- Stream C ----------------
hx = "results/xlmr_base_hx_urgency/"
ev, dv = J(hx + "metrics_eval.json"), J(hx + "metrics_dev.json")
assert ev["xlmr_base_finetuned"]["macro_f1_present_classes"] == 0.625 and ev["tfidf_word"]["macro_f1_present_classes"] == 0.537
assert dv["xlmr_base_finetuned"]["macro_f1_present_classes"] == 0.525 and dv["tfidf_word"]["macro_f1_present_classes"] == 0.489

fig, ax = plt.subplots(figsize=(6.4, 4))
w = 0.35; x = np.arange(2)
a = [dv["tfidf_word"]["macro_f1_present_classes"], ev["tfidf_word"]["macro_f1_present_classes"]]
b = [dv["xlmr_base_finetuned"]["macro_f1_present_classes"], ev["xlmr_base_finetuned"]["macro_f1_present_classes"]]
r1 = ax.bar(x - w/2, a, w, color=GREY, label="Word TF-IDF + LR")
r2 = ax.bar(x + w/2, b, w, color=NAVY, label="XLM-R base (fine-tuned)")
for r in list(r1) + list(r2):
    ax.text(r.get_x() + r.get_width()/2, r.get_height() + .01, f"{r.get_height():.3f}", ha="center", fontsize=10)
ci = ev["xlmr_base_finetuned"]["macro_f1_ci95_family_bootstrap"]
ax.errorbar([1 + w/2], [0.625], yerr=[[0.625 - ci[0]], [ci[1] - 0.625]], color="k", capsize=4)
ax.set_xticks(x); ax.set_xticklabels(["dev (956 docs)", "eval (1,404 docs)"]); ax.set_ylim(0, .8)
ax.set_ylabel("macro-F1 (present classes)"); ax.set_title("Stream C: HX urgency, 7 classes")
ax.legend(frameon=False, loc="upper left"); save(fig, "c_baseline_vs_xlmr.png")

# confusion matrix (eval, XLM-R)
cm = np.array(ev["xlmr_base_finetuned"]["confusion_matrix"]["matrix"]); labs = ev["xlmr_base_finetuned"]["confusion_matrix"]["labels"]
fig, ax = plt.subplots(figsize=(6.2, 5.2))
im = ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
for i in range(7):
    for j in range(7):
        ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=9, color="white" if cm[i, j] / cm[i].sum() > .5 else "#222")
ax.set_xticks(range(7)); ax.set_yticks(range(7)); ax.set_xticklabels(labs); ax.set_yticklabels(labs)
ax.set_xlabel("predicted"); ax.set_ylabel("true (authored label)"); ax.set_title("XLM-R base, S2 eval (n=1,404)\ncell = count, shade = row share")
save(fig, "c_confusion_eval.png")

# per-language
fig, ax = plt.subplots(figsize=(6.6, 4))
langs = ["english", "hindi", "romanized_hindi", "hinglish"]
tv = [ev["tfidf_word"]["by_language"][l]["macro_f1_present"] for l in langs]
xv = [ev["xlmr_base_finetuned"]["by_language"][l]["macro_f1_present"] for l in langs]
x = np.arange(4)
ax.bar(x - w/2, tv, w, color=GREY, label="Word TF-IDF + LR"); ax.bar(x + w/2, xv, w, color=NAVY, label="XLM-R base")
for i in range(4):
    ax.text(i - w/2, tv[i] + .01, f"{tv[i]:.2f}", ha="center", fontsize=9); ax.text(i + w/2, xv[i] + .01, f"{xv[i]:.2f}", ha="center", fontsize=9)
ax.set_xticks(x); ax.set_xticklabels(["English", "Hindi", "Romanized\nHindi", "Hinglish"]); ax.set_ylim(0, .85)
ax.set_ylabel("macro-F1, S2 eval (351 docs each)"); ax.set_title("Stream C: eval score by language variant"); ax.legend(frameon=False)
save(fig, "c_by_language.png")

# training curve
tl = J(hx + "train_log.json")
fig, ax = plt.subplots(figsize=(5.6, 3.8))
ax.plot([r["epoch"] for r in tl], [r["dev_macro_f1_present"] for r in tl], "o-", color=NAVY, label="dev macro-F1")
ax.plot([r["epoch"] for r in tl], [r["dev_accuracy"] for r in tl], "s--", color=TEAL, label="dev accuracy")
for r in tl:
    ax.text(r["epoch"], r["dev_macro_f1_present"] + .012, f'{r["dev_macro_f1_present"]:.3f}', ha="center", fontsize=9)
ax.set_xticks([1, 2, 3]); ax.set_xlabel("epoch (CPU, 3 epochs total, about 36 min)"); ax.set_ylim(.35, .6)
ax.set_title("Stream C: XLM-R dev score per epoch (train_log.json)"); ax.legend(frameon=False); save(fig, "c_training_curve.png")

# under-triage
fig, ax = plt.subplots(figsize=(6, 3.8))
vals = {"TF-IDF dev": dv["tfidf_word"]["under_triage"]["under_triage_any"], "XLM-R dev": dv["xlmr_base_finetuned"]["under_triage"]["under_triage_any"],
        "TF-IDF eval": ev["tfidf_word"]["under_triage"]["under_triage_any"], "XLM-R eval": ev["xlmr_base_finetuned"]["under_triage"]["under_triage_any"]}
cols = [GREY, NAVY, GREY, NAVY]
ax.bar(list(vals), [v * 100 for v in vals.values()], color=cols)
for i, v in enumerate(vals.values()): ax.text(i, v * 100 + .6, f"{v*100:.1f}%", ha="center")
ax.set_ylabel("urgent cases predicted less urgent (%)"); ax.set_title("Stream C: under-triage on authored U-levels"); ax.set_ylim(0, 45)
save(fig, "c_under_triage.png")

# embedding evidence (legacy step-0)
z = np.load(os.path.join(ROOT, "reports/final_submission/workbench/legacy_step0_embedding_rows.npz"), allow_pickle=True)
kinds = np.array([str(k) for k in z["kinds"]]); V = z["vectors"].astype(float)
cu = kinds == "custom"; Vc = V[cu]; Vn = Vc / np.linalg.norm(Vc, axis=1, keepdims=True); S = Vn @ Vn.T
distinct = len({tuple(np.round(v, 5)) for v in Vc})
fig, ax = plt.subplots(figsize=(5.6, 5))
im = ax.imshow(S, cmap="viridis", vmin=0, vmax=1); plt.colorbar(im, ax=ax, fraction=.046, label="cosine similarity")
ax.set_title(f"Legacy step-0 export: {cu.sum()} injected tokens,\n{distinct} distinct vectors (untrained rows)")
ax.set_xlabel("injected token index"); ax.set_ylabel("injected token index"); save(fig, "c_embedding_custom_tokens.png")
print("embedding: custom", int(cu.sum()), "distinct", distinct)

# ---------------- Stream D ----------------
ag = J("archive/old_workspace/reports/transfer_mimic/agefree_v1/summary_agefree.json")
mm = J("archive/old_workspace/results/mm/summary.json")["models"]
ARCH = ["text_mt", "struct_mt", "concat_mt", "gated_plain_mt", "gated_ind_mt", "gated_aug_noind_mt", "concat_ind_aug_mt", "proposed_mt"]
NICE = {"text_mt": "text", "struct_mt": "vitals", "concat_mt": "concat", "gated_plain_mt": "gated", "gated_ind_mt": "gated\n+ind", "gated_aug_noind_mt": "gated\n+aug", "concat_ind_aug_mt": "concat\n+ind\n+aug", "proposed_mt": "proposed"}
# cross-check against the experiment index (D06)
EXP = {"text_mt": .4845, "struct_mt": .4326, "concat_mt": .5594, "gated_plain_mt": .5644, "gated_ind_mt": .5651, "gated_aug_noind_mt": .5535, "concat_ind_aug_mt": .5680, "proposed_mt": .5624}
for k, v in EXP.items():
    assert abs(mm[k]["urg_macro_f1"][0] - v) < 6e-4, (k, mm[k]["urg_macro_f1"][0], v)
x = np.arange(8)
fig, axs = plt.subplots(1, 2, figsize=(11, 4))
for ax, key, ttl in zip(axs, ["urg_macro_f1", "critical_recall"], ["urgency macro-F1", "critical recall"]):
    m = [mm[k][key][0] for k in ARCH]; s = [mm[k][key][1] for k in ARCH]
    ax.bar(x, m, yerr=s, color=[GREY, GREY, TEAL, TEAL, TEAL, TEAL, TEAL, NAVY], capsize=3)
    ax.set_xticks(x); ax.set_xticklabels([NICE[k] for k in ARCH], fontsize=8); ax.set_title(f"MC-MED test, with age: {ttl}")
    for i, v in enumerate(m): ax.text(i, v + s[i] + .01, f"{v:.2f}", ha="center", fontsize=8)
axs[0].set_ylim(0, .7); axs[1].set_ylim(0, .6)
fig.suptitle("Stream D2: 8 architectures, mean of 3 seeds (error bar = seed sd)", y=1.02, fontweight="bold"); save(fig, "d_arch_mcmed.png")

# external under-triage problem: critical recall MC-MED vs MIMIC (age-free)
fig, axs = plt.subplots(1, 2, figsize=(11, 4))
cr_m = [ag["archs"][k]["af_mcmed"]["crit_recall"][0] for k in ARCH]; cr_x = [ag["archs"][k]["af_mimic"]["crit_recall"][0] for k in ARCH]
ut_x = [ag["archs"][k]["af_mimic"]["under_triage"][0] for k in ARCH]
axs[0].bar(x - .2, cr_m, .4, color=TEAL, label="MC-MED test (age-free)"); axs[0].bar(x + .2, cr_x, .4, color=RED, label="MIMIC-IV-ED external (age-free)")
axs[0].set_xticks(x); axs[0].set_xticklabels([NICE[k] for k in ARCH], fontsize=8); axs[0].set_ylim(0, .6); axs[0].legend(frameon=False, fontsize=9)
axs[0].set_title("Critical recall at argmax")
axs[1].bar(x, ut_x, color=RED); axs[1].set_xticks(x); axs[1].set_xticklabels([NICE[k] for k in ARCH], fontsize=8); axs[1].set_ylim(0, 1)
for i, v in enumerate(ut_x): axs[1].text(i, v + .02, f"{v:.2f}", ha="center", fontsize=8)
axs[1].set_title("MIMIC external under-triage rate"); fig.suptitle("Stream D2: the external under-triage problem (3-seed means)", y=1.02, fontweight="bold")
save(fig, "d_external_undertriage.png")
for k, v in {"text_mt": .137, "proposed_mt": .441}.items():
    assert abs(ag["archs"][k]["af_mcmed"]["crit_recall"][0] - v) < 6e-3, (k, ag["archs"][k]["af_mcmed"]["crit_recall"][0])

# D1 AUROC
fig, ax = plt.subplots(figsize=(5.6, 3.8))
ds = ["MIMIC-IV-ED\n(test)", "MC-MED\n(external)", "NHAMCS\n(external)"]; au = [.873, .782, .749]
ax.bar(ds, au, color=[NAVY, TEAL, AMBER]); [ax.text(i, v + .01, f"{v:.3f}", ha="center") for i, v in enumerate(au)]
ax.set_ylim(.5, .95); ax.set_ylabel("critical AUROC"); ax.set_title("Stream D1: LightGBM text+vitals (model C)\nsource: EXPERIMENT_INDEX D01")
save(fig, "d1_auroc.png")

# ALC-FS attainment (D02 values from index)
fig, ax = plt.subplots(figsize=(6, 3.8))
ax.bar(["MC-MED\n300 visits", "MC-MED\n2,500 visits", "NHAMCS clusters\n(start)", "NHAMCS clusters\n(worst)"], [.96, .92, .91, .84], color=[TEAL, TEAL, AMBER, RED])
ax.axhline(.90, color="k", ls="--", lw=1); ax.text(3.45, .903, "target 0.90", ha="right", fontsize=9)
for i, v in enumerate([.96, .92, .91, .84]): ax.text(i, v + .005, f"{v:.2f}", ha="center")
ax.set_ylim(.7, 1.0); ax.set_ylabel("attainment of the 1-delta guarantee"); ax.set_title("Stream D1: ALC-FS attainment\n(index D02; 0.84-0.86 under clustering)")
save(fig, "d1_alcfs.png")

# ---------------- Stream A ----------------
fig, ax = plt.subplots(figsize=(7, 4))
zoo = {"XLM-R base\n(labelled large)": (.3054, .8159), "DistilBERT\nmultilingual": (.2549, .8419), "mBERT": (.2464, .8393), "MuRIL\n(labelled IndicBERT)": (.1095, .3117)}
for k, (sp, sv) in {"xlm_roberta_large": (0, 0)}.items(): pass
for name, f in [("XLM-R base\n(labelled large)", "xlm_roberta_large"), ("DistilBERT\nmultilingual", "distilbert_multilingual"), ("mBERT", "mbert"), ("MuRIL\n(labelled IndicBERT)", "indic_bert")]:
    pass
x = np.arange(4); names = list(zoo)
ax.bar(x - w/2, [v[0] for v in zoo.values()], w, color=NAVY, label="specialist macro-F1 (13 departments)")
ax.bar(x + w/2, [v[1] for v in zoo.values()], w, color=GREY, label="severity macro-F1 (regex-derived labels)")
for i, v in enumerate(zoo.values()):
    ax.text(i - w/2, v[0] + .01, f"{v[0]:.3f}", ha="center", fontsize=9); ax.text(i + w/2, v[1] + .01, f"{v[1]:.3f}", ha="center", fontsize=9)
ax.set_xticks(x); ax.set_xticklabels(names, fontsize=9); ax.set_ylim(0, 1.05); ax.legend(frameon=False, fontsize=9, loc="upper right")
ax.set_title("Stream A: 2026-07-25 model zoo run (MTSamples-derived, test n=1,999)"); save(fig, "a_zoo.png")

# A negative findings: specialist macro-F1 % across the runs the index marks valid / invalid
fig, ax = plt.subplots(figsize=(7.6, 4))
lab = ["A04 SVM\n(stratified 3k)", "A04 mBERT\n(stratified 3k)", "A03 mBERT\n(slicing bug)", "A03 SVM\n(slicing bug)", "A02 XLM-R\nstand-in"]
val = [17.84, 3.68, 2.81, 4.82, .30]; col = [TEAL, TEAL, RED, RED, RED]
ax.bar(lab, val, color=col)
for i, v in enumerate(val): ax.text(i, v + .4, f"{v:.2f}", ha="center")
ax.set_ylabel("specialist macro-F1 (%)"); ax.set_title("Stream A: corrected (teal) vs invalidated (red) runs, from EXPERIMENT_INDEX")
save(fig, "a_corrections.png")

# ---------------- Stream B ----------------
ab = pd.read_csv(os.path.join(ROOT, "archive/origin_main/analysis/results/ablation_summary/ablation_results.csv"))
g = ab.groupby("architecture")["val_specialist_acc"].agg(["mean", "std", "count"]).sort_values("mean", ascending=False)
exp = {"baseline": .380, "amco_only": .376, "dccf_only": .376, "ccsm_only": .373, "full_architecture": .346, "aces_only": .332}
for k, v in exp.items(): assert abs(g.loc[k, "mean"] - v) < 2e-3, (k, g.loc[k, "mean"])
fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(g.index, g["mean"], yerr=g["std"], color=[GREY] * len(g), capsize=3)
for i, (m, c) in enumerate(zip(g["mean"], g["count"])): ax.text(i, m + .035, f"{m:.3f}\n(n={int(c)})", ha="center", fontsize=8)
ax.set_ylim(0, .55); plt.setp(ax.get_xticklabels(), rotation=25, ha="right"); ax.set_ylabel("mean validation specialist accuracy"); ax.set_title("Stream B: 6 arms x 5 seeds, about 114 val rows\nAMCO arm ran as STATIC: no reliable difference")
save(fig, "b_ablation.png")

# ---------------- Diagrams ----------------
def box(ax, x, y, w_, h, text, fc=LIGHT, ec=NAVY, fs=9.5, bold=False, tc="#111"):
    ax.add_patch(FancyBboxPatch((x, y), w_, h, boxstyle="round,pad=0.02,rounding_size=0.05", fc=fc, ec=ec, lw=1.4))
    ax.text(x + w_/2, y + h/2, text, ha="center", va="center", fontsize=fs, color=tc, fontweight="bold" if bold else "normal", wrap=True)
def arrow(ax, p, q, c=NAVY):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=14, color=c, lw=1.4))

# four streams overview
fig, ax = plt.subplots(figsize=(11, 4.6)); ax.set_xlim(0, 11); ax.set_ylim(0, 4.6); ax.axis("off")
S = [("A  Model zoo", "MTSamples-derived\n13 depts x 5 severity", "Trained: 2026-07-25 zoo run\n(inferred pretrained)\nNegative findings", AMBER),
     ("B  E-PATH-CO-REASON\n+ AMCO", "MTSamples-derived\n(smoke scale)", "Implemented, smoke-trained\nDGX run claimed-only", GREY),
     ("C  MEDiTRIAGEAI-HX", "Synthetic, 4 languages\n7 urgency classes", "Trained: XLM-R base\n(1 seed) + TF-IDF\nLive demo", TEAL),
     ("D  TriageSafe", "MIMIC-IV-ED, MC-MED,\nNHAMCS, Yale", "Trained: 48 checkpoints\n+ audited LightGBM/ALC-FS\nMain experimental result", NAVY)]
for i, (t, d, s, c) in enumerate(S):
    x0 = .1 + i * 2.75
    box(ax, x0, 3.2, 2.55, 1.05, t, fc=c, ec=c, fs=11, bold=True, tc="white")
    box(ax, x0, 1.95, 2.55, 1.05, d, fc="white", ec=c)
    box(ax, x0, .5, 2.55, 1.2, s, fc="white", ec=c)
ax.text(5.5, .12, "Four separate research streams. They are not one trained model, and metrics are never mixed across streams.", ha="center", fontsize=10, style="italic")
save(fig, "diag_four_streams.png")

# E-PATH architecture
fig, ax = plt.subplots(figsize=(11, 4.4)); ax.set_xlim(0, 11); ax.set_ylim(0, 4.4); ax.axis("off")
box(ax, .1, 1.7, 1.4, 1, "Complaint text\n(multilingual)", fc="white")
box(ax, 1.9, 1.7, 1.5, 1, "XLM-R base\nencoder", fc=LIGHT, bold=True)
box(ax, 3.8, 1.7, 1.7, 1, "DCES\nClinical Evidence\nSynthesizer\n(4 aspects)", fc=LIGHT, bold=True, fs=9)
box(ax, 5.9, 1.7, 1.6, 1, "DCRR\nReasoning Router\n(Gumbel-softmax)", fc=LIGHT, bold=True, fs=9)
box(ax, 7.9, 1.7, 1.5, 1, "CTB\nClinical Thought\nBlocks", fc=LIGHT, bold=True, fs=9)
box(ax, 9.7, 2.9, 1.2, .9, "Specialist head\n(13)", fc="white", fs=9)
box(ax, 9.7, 1.8, 1.2, .9, "Severity head\n(5)", fc="white", fs=9)
box(ax, 9.65, .6, 1.3, 1.0, "DCP consistency\n+ DCCF\ncalibration", fc="white", fs=8)
for p, q in [((1.5, 2.2), (1.9, 2.2)), ((3.4, 2.2), (3.8, 2.2)), ((5.5, 2.2), (5.9, 2.2)), ((7.5, 2.2), (7.9, 2.2)), ((9.4, 2.4), (9.7, 3.3)), ((9.4, 2.2), (9.7, 2.25)), ((9.4, 2.0), (9.7, 1.15))]: arrow(ax, p, q)
box(ax, 3.2, .25, 6.0, .8, "AMCO loss balancing: STATIC and HOMOSCEDASTIC implemented;\nDWA and GRADNORM NOT implemented", fc="#FDF1DC", ec=AMBER, fs=9)
ax.text(5.5, 4.05, "E-PATH-CO-REASON (Stream B): implemented in code; trained only at smoke scale", ha="center", fontsize=11, fontweight="bold")
ax.text(5.5, 3.5, "Aspect names (from dces.py): Symptom, Anatomical, Temporal, Systemic", ha="center", fontsize=9, style="italic")
save(fig, "diag_epath.png")

# TriageSafe D2 architecture
fig, ax = plt.subplots(figsize=(11, 4)); ax.set_xlim(0, 11); ax.set_ylim(0, 4); ax.axis("off")
box(ax, .1, 2.4, 2, .9, "Complaint text\nMiniLM-L12 multilingual\n384-d embedding", fc="white", fs=9)
box(ax, .1, .8, 2, .9, "Vitals (6) +\nmissingness mask", fc="white", fs=9)
box(ax, 2.6, 2.4, 1.6, .9, "text projection", fc=LIGHT, fs=9); box(ax, 2.6, .8, 1.6, .9, "vitals projection", fc=LIGHT, fs=9)
box(ax, 4.7, 1.55, 2.3, 1, "Fusion\nconcat  |  gated\n(+indicators, +mask aug)", fc=LIGHT, bold=True, fs=9)
box(ax, 7.5, 1.55, 1.6, 1, "MLP head\n(hidden 256)", fc=LIGHT, fs=9)
box(ax, 9.4, 2.4, 1.5, .9, "Urgency\n(critical recall)", fc="white", fs=9); box(ax, 9.4, .8, 1.5, .9, "Specialist\nmacro-F1", fc="white", fs=9)
for p, q in [((2.1, 2.85), (2.6, 2.85)), ((2.1, 1.25), (2.6, 1.25)), ((4.2, 2.85), (4.7, 2.3)), ((4.2, 1.25), (4.7, 1.8)), ((7.0, 2.05), (7.5, 2.05)), ((9.1, 2.2), (9.4, 2.8)), ((9.1, 1.9), (9.4, 1.3))]: arrow(ax, p, q)
ax.text(5.5, 3.75, "Stream D2: 8 architectures x 3 seeds = 24 checkpoints (+24 age-free) = 48", ha="center", fontsize=11, fontweight="bold")
ax.text(5.5, .2, "Train MC-MED (patient-grouped) -> external MIMIC-IV-ED with age removed. Credentialed data stays local.", ha="center", fontsize=9, style="italic")
save(fig, "diag_triagesafe_d2.png")

# roadmap (dated milestones only; dates from EXPERIMENT_INDEX / CHECKPOINT_MANIFEST)
fig, ax = plt.subplots(figsize=(11, 3.6)); ax.set_xlim(0, 11); ax.set_ylim(0, 3.6); ax.axis("off")
ax.plot([.4, 10.6], [1.8, 1.8], color=NAVY, lw=3)
M = [(.8, "18 Jul", "A: first zoo runs\n(superseded)", AMBER, 1), (1.9, "24-25 Jul", "B ablation (30 runs)\nA: zoo run, n=1,999", AMBER, 0), (3.0, "31 Jul", "B: E-PATH smoke\ncheckpoint (25 steps)", GREY, 1),
     (4.1, "14 Aug", "Forensic audit:\n99.63% English", RED, 0), (5.2, "1 Sep", "A09: XLM-R on\nMIMIC-IV-ED, collapsed", AMBER, 1), (6.5, "28 Nov", "D: Colab values\ntranscribed (flagged)", NAVY, 0),
     (7.8, "9 Dec", "D: Yale protocol\nfrozen", NAVY, 1), (9.0, "12 Dec", "C: HX XLM-R trained,\n48/48 hashes verified", TEAL, 0), (10.2, "13 Dec", "Data-safety\nremediation", GREY, 1)]
for x0, d, t, c, up in M:
    ax.plot([x0], [1.8], "o", color=c, ms=10)
    y = 2.25 if up else 1.35
    ax.text(x0, y + (.1 if up else -.1), f"{d}\n{t}", ha="center", va="bottom" if up else "top", fontsize=8)
ax.text(5.5, 3.4, "Six-month programme (July to December 2026): dated milestones from the evidence index", ha="center", fontweight="bold")
save(fig, "diag_roadmap.png")
print("done")
