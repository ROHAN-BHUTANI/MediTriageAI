"""Tables, macros and figure for the ALC-FS analysis, all generated from results/triagesafe/alc_fs.json.
[v6.1: reads alc_fs_v61.json (corrected marginal rule), writes paper/v6_1/, labels hospital-year rows with realised sizes]
Writes paper/tab_alc.tex, tab_alc_supp.tex, numbers_alc.tex, fig_alc.pdf/png."""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper" / "v6_1"
PAPER.mkdir(exist_ok=True)
d = json.load(open(ROOT / "results" / "triagesafe" / "alc_fs_v61.json"))
S = d["settings"]
f2 = lambda x: f"{x:.2f}"
NAMES = {"mcmed_patients": "MC-MED (one visit per patient)", "nhamcs_visit_draws": "NHAMCS (random visits)", "nhamcs_cluster_draws": "NHAMCS (hospital-year draws)"}


def lab(setting, m):
    return f"{S[setting]['sizes'][str(m)]['n_cal_visits_mean']:.0f}" if "cluster" in setting else str(m)


def get(setting, m, key):
    return S[setting]["sizes"][str(m)]["rules"][key]


def block(setting, model, alpha, sizes, lead, rules_flag=("marginal", "pac10")):
    rows = [f"\\multicolumn{{8}}{{l}}{{\\textit{{{NAMES[setting]}}}}} \\\\"]
    src = get(setting, sizes[0], f"{model}|{alpha}|source")
    rows.append(f"Source threshold$^\\dagger$ & -- & \\multicolumn{{3}}{{c}}{{{f2(src['attain'])}}} & \\multicolumn{{2}}{{c}}{{{f2(src['mean_flag'])}}} & -- \\\\")
    for m in sizes:
        row = S[setting]["sizes"][str(m)]
        r = lambda k: row["rules"][f"{model}|{alpha}|{k}"]
        rows.append(f"{lab(setting, m)} & {row['n_crit_mean']:.0f} & {f2(r('naive')['attain'])} & {f2(r('marginal')['attain'])} & {f2(r('pac10')['attain'])} & "
                    f"{f2(r('marginal')['mean_flag'])} & {f2(r('pac10')['mean_flag'])} & {f2(r('pac10')['defer_share'])} \\\\")
    return "\n".join(rows)


head = ("\\begin{tabular}{rrcccccc}\\toprule\n$n$ visits & crit. & \\multicolumn{3}{c}{share of draws with miss $\\le\\alpha$} & "
        "\\multicolumn{2}{c}{share flagged} & defer \\\\\n & mean & naive & marginal & ALC-FS & marginal & ALC-FS & ALC-FS \\\\\\midrule\n")
main_sizes = (100, 200, 300, 500, 1000, 2500)
(PAPER / "tab_alc.tex").write_text(head + block("mcmed_patients", "C", 0.05, main_sizes, "") + "\\midrule\n" +
                                    block("nhamcs_cluster_draws", "C", 0.05, main_sizes, "") + "\n\\bottomrule\\end{tabular}\n", encoding="utf-8")
supp = head
for model, alpha in (("C", 0.10), ("A", 0.05)):
    supp += f"\\multicolumn{{8}}{{l}}{{\\textbf{{Model {model}, $\\alpha={alpha}$}}}} \\\\\n"
    for st in ("mcmed_patients", "nhamcs_visit_draws"):
        supp += block(st, model, alpha, main_sizes, "") + "\n"
    supp += "\\midrule\n"
(PAPER / "tab_alc_supp.tex").write_text(supp + "\\bottomrule\\end{tabular}\n", encoding="utf-8")
# delta = 0.05 variant, model C, alpha = 0.05
t05 = "\\begin{tabular}{rrcc}\\toprule\n & & \\multicolumn{2}{c}{ALC-FS, $\\delta=0.05$} \\\\\n$n$ visits & setting & share of draws with miss $\\le\\alpha$ & share flagged \\\\\\midrule\n"
for st in ("mcmed_patients", "nhamcs_cluster_draws"):
    for m in main_sizes:
        r = get(st, m, "C|0.05|pac05")
        t05 += f"{lab(st, m)} & {'MC-MED' if st.startswith('mcmed') else 'NHAMCS clusters'} & {f2(r['attain'])} & {f2(r['mean_flag'])} \\\\\n"
(PAPER / "tab_alc_d05.tex").write_text(t05 + "\\bottomrule\\end{tabular}\n", encoding="utf-8")

# planning table
pl = d["planning"]
tp = "\\begin{tabular}{rrrrrr}\\toprule\n$\\alpha$ & $\\delta$ & $n_{\\min}$ & \\multicolumn{3}{c}{random visits needed at prevalence} \\\\\n & & & 0.19 & 0.24 & 0.39 \\\\\\midrule\n"
for key, v in pl.items():
    a, dl = key.split("|")
    vv = v["visits_needed_by_prevalence"]
    tp += f"{a} & {dl} & {v['n_crit_min']} & {vv['0.19']} & {vv['0.24']} & {vv['0.39']} \\\\\n"
(PAPER / "tab_alc_plan.tex").write_text(tp + "\\bottomrule\\end{tabular}\n", encoding="utf-8")

# macros
mc, nc, nv = "mcmed_patients", "nhamcs_cluster_draws", "nhamcs_visit_draws"
M = {
    "AlcNmin": pl["0.05|0.1"]["n_crit_min"], "AlcNminB": pl["0.05|0.05"]["n_crit_min"],
    "AlcVisMc": pl["0.05|0.1"]["visits_needed_by_prevalence"]["0.24"], "AlcVisNh": pl["0.05|0.1"]["visits_needed_by_prevalence"]["0.19"],
    "AlcSrcMcMiss": f3 if (f3 := f"{get(mc, 100, 'C|0.05|source')['mean_miss']:.3f}") else "",
    "AlcMargMcSmall": f2(get(mc, 300, "C|0.05|marginal")["attain"]), "AlcMargMcBig": f2(get(mc, 2500, "C|0.05|marginal")["attain"]),
    "AlcPacMcSmall": f2(get(mc, 300, "C|0.05|pac10")["attain"]), "AlcPacMcBig": f2(get(mc, 2500, "C|0.05|pac10")["attain"]),
    "AlcNaiveMcBig": f2(get(mc, 1000, "C|0.05|naive")["attain"]),
    "AlcPacNcSmall": f2(get(nc, 300, "C|0.05|pac10")["attain"]), "AlcPacNcBig": f2(get(nc, 2500, "C|0.05|pac10")["attain"]),
    "AlcPacNvBig": f2(get(nv, 2500, "C|0.05|pac10")["attain"]),
    "AlcMargNcBig": f2(get(nc, 2500, "C|0.05|marginal")["attain"]),
    "AlcFlagPacMc": f2(get(mc, 300, "C|0.05|pac10")["mean_flag"]), "AlcFlagMargMc": f2(get(mc, 300, "C|0.05|marginal")["mean_flag"]),
    "AlcFlagPacMcBig": f2(get(mc, 2500, "C|0.05|pac10")["mean_flag"]), "AlcFlagMargMcBig": f2(get(mc, 2500, "C|0.05|marginal")["mean_flag"]),
    "AlcDeferMc": f2(get(mc, 200, "C|0.05|pac10")["defer_share"]), "AlcDeferMcLarge": f2(get(mc, 300, "C|0.05|pac10")["defer_share"]),
    "AlcMcCritThree": f"{S[mc]['sizes']['300']['n_crit_mean']:.0f}",
    "AlcPacFiveNcBig": f2(get(nc, 2500, "C|0.05|pac05")["attain"]),
}
(PAPER / "numbers_alc.tex").write_text("\n".join(f"\\newcommand{{\\num{k}}}{{{v}}}" for k, v in M.items()) + "\n", encoding="utf-8")

# figure
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.3), sharey=True)
sty = {"naive": ("tab:gray", "naive quantile", "o"), "marginal": ("tab:blue", "marginal CRC", "s"), "pac10": ("tab:red", r"ALC-FS ($\delta$=0.10)", "^")}
for a_, st in zip(ax, (mc, nv, nc)):
    sizes = [int(k) for k in S[st]["sizes"]]
    xs = [S[st]["sizes"][str(m)]["n_cal_visits_mean"] for m in sizes]
    for k, (col, lab, mk) in sty.items():
        a_.plot(xs, [get(st, m, f"C|0.05|{k}")["attain"] for m in sizes], color=col, marker=mk, ms=3, lw=1.1, label=lab)
    a_.axhline(0.90, ls="--", lw=0.8, color="k")
    a_.set_xscale("log")
    a_.set_title(NAMES[st], fontsize=7)
    a_.set_xlabel("local calibration visits (realised)", fontsize=7)
    a_.tick_params(labelsize=6)
    a_.grid(alpha=0.25)
ax[0].set_ylabel(r"share of draws with miss $\leq 5\%$", fontsize=7)
ax[0].legend(fontsize=6, loc="lower right")
fig.tight_layout()
fig.savefig(PAPER / "fig_alc.pdf")
fig.savefig(PAPER / "fig_alc.png", dpi=200)
print("wrote tables, macros, figure")
