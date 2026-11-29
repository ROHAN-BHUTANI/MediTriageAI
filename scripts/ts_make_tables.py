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
        rows.append(" & ".join([name, *[f(d[c][split_key]["macro_f1"]) if c in d and split_key in d[c] else "n/a" for c in CONDS]]) + ROW_END)
    (P / "tab_pod.tex").write_text(tabular(
        "lcccccc", r"Run & En & Hinglish & Hindi & Mixed & Held-out Hing. & Held-out Hindi", rows))
    # validation-half table: every run x every language condition (TEST was only scored for English/mixed on ablation runs)
    rows = []
    for pth in pod:
        d = json.loads(pth.read_text())["conditions"]
        name = pth.parent.name.replace("_", r"\_")
        rows.append(" & ".join([name, *[f(d[c]["valB"]["macro_f1"]) if c in d else "n/a" for c in CONDS]]) + ROW_END)
    (P / "tab_pod_valB.tex").write_text(tabular(
        "lcccccc", r"Run & En & Hinglish & Hindi & Mixed & Held-out Hing. & Held-out Hindi", rows))

# ---- external validation (MC-MED), bootstrap CIs, numbers macros ------------------------------
# Cross-site models are ONLY A (TF-IDF) and C (TF-IDF+retrieval): common features, 3 seeds. The history/pain GBM is MIMIC-only.
def ci(d, k, p=3):
    v = d[k]
    return f"{v['point']:.{p}f} [{v['lo']:.{p}f}, {v['hi']:.{p}f}]"


def jl(path):
    return json.loads(path.read_text()) if path.exists() else None


macros = []
sj, bjn, b2, sf, r = (jl(R / "mcmed_shift.json"), jl(R / "bootstrap_ci.json"), jl(R / "bootstrap_ret.json"), jl(R / "shift_final.json"),
                      jl(R / "retrieval_final.json") or jl(R / "retrieval_dev.json"))
if sj:
    macros += [rf"\newcommand{{\numMcmedN}}{{{sj['n_mcmed']:,}}}".replace(",", "{,}"),
               rf"\newcommand{{\numMcmedPatients}}{{{sj['n_patients_mcmed']:,}}}".replace(",", "{,}")]
if b2:
    for ds, nm in (("mimic_test_C_vs_A", "Mimic"), ("mcmed_C_vs_A", "Mcmed")):
        for m, mn in (("macro_f1", "MacroF"), ("qwk", "Qwk"), ("critical_auroc", "Auroc")):
            macros.append(rf"\newcommand{{\num{nm}{mn}}}{{{b2[ds][m]['point']:.3f}}}")
            v = b2[ds]["paired_vs_v1"][m]
            macros.append(rf"\newcommand{{\numRetGain{nm}{mn}}}{{{v['diff_point']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}]}}")
    rows = []
    for ds, nm in (("mimic_test_C_vs_A", "MIMIC test"), ("mcmed_C_vs_A", "MC-MED zero-shot")):
        for k, mn in (("macro_f1", "Macro-F1"), ("qwk", "QWK"), ("critical_auroc", "Critical AUROC"), ("balanced_acc", r"Bal.\,Acc")):
            v = b2[ds]["paired_vs_v1"][k]
            rows.append(" & ".join([nm, mn, ci(b2[ds], k), f"{v['diff_point']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}]"]) + ROW_END)
    (P / "tab_ret_paired.tex").write_text(tabular("llcc", r"Evaluation & Metric & Retrieval model (95\% CI) & Paired gain over TF-IDF", rows))
    rows = []
    for a in ("0.05", "0.1"):
        for tag, nm in (("argmax", "Argmax"), ("naive", "Naive threshold"), ("crc", "CRC")):
            cells = []
            for ds in ("mimic_test_C_vs_A", "mcmed_C_vs_A"):
                mk, fk = ("argmax_miss", "argmax_flag") if tag == "argmax" else (f"{tag}_miss@{a}", f"{tag}_flag@{a}")
                cells += [ci(b2[ds], mk), f(b2[ds][fk]["point"])]
            rows.append(" & ".join([f"{float(a):.2f}", nm, *cells]) + ROW_END)
    (P / "tab_safety.tex").write_text(tabular(
        "llcccc", r"$\alpha$ & Rule & MIMIC test miss [CI] & MIMIC flag & MC-MED miss [CI] & MC-MED flag", rows))
if bjn:
    keys = [("macro_f1", "Macro-F1"), ("qwk", "QWK"), ("balanced_acc", r"Bal.\,Acc"), ("critical_auroc", "Critical AUROC")]
    rows = [" & ".join([nm, ci(bjn["mimic_test_gbm_v2"], k)]) + ROW_END for k, nm in keys]
    (P / "tab_ci.tex").write_text(tabular("lc", r"Metric & MIMIC test (95\% CI)", rows))
    pv = bjn["mimic_test_gbm_v2"].get("paired_vs_v1", {})
    for k, nm in (("macro_f1", "DMacroF"), ("critical_auroc", "DAuroc"), ("qwk", "DQwk")):
        if k in pv:
            macros.append(rf"\newcommand{{\num{nm}}}{{{pv[k]['diff_point']:+.3f} [{pv[k]['lo']:+.3f}, {pv[k]['hi']:+.3f}]}}")
    for k, nm in (("macro_f1", "TestMacroF"), ("qwk", "TestQwk"), ("critical_auroc", "TestAuroc")):
        macros.append(rf"\newcommand{{\num{nm}}}{{{ci(bjn['mimic_test_gbm_v2'], k)}}}")
if sf:
    rows = []
    for k, nm in (("A", "TF-IDF"), ("C", "TF-IDF + retrieval")):
        for a in ("0.05", "0.1"):
            z = sf["zero_shot"][f"{k}@{a}"]
            rows.append(" & ".join([nm, f"{float(a):.2f}", f(z["mimic_valB_miss"]), f(z["mimic_valB_flag"]), f(z["mimic_valB_ppv"]),
                                    ci(z, "miss"), f(z["flag"]["point"]), f(z["ppv"]["point"])]) + ROW_END)
    (P / "tab_shift.tex").write_text(tabular("llcccccc", r"Model & $\alpha$ & MIMIC miss & MIMIC flag & MIMIC PPV & MC-MED miss [CI] & MC-MED flag & MC-MED PPV", rows))
    for a, t in (("0.05", "Five"), ("0.1", "Ten")):
        z = sf["zero_shot"][f"C@{a}"]
        macros += [rf"\newcommand{{\numShiftMiss{t}}}{{{z['miss']['point']:.3f}}}", rf"\newcommand{{\numShiftFlag{t}}}{{{z['flag']['point']:.2f}}}"]
    rows = []
    for x in sf["naive_vs_crc"]:
        if abs(x["alpha"] - 0.05) < 1e-9:
            rows.append(" & ".join([str(x["n_cal"]), f"{x['mean_n_visits']:.0f}", f(x["naive"]["mean_miss"]), f(x["naive"]["frac_above"]), f(x["naive"]["mean_flag"]),
                                    f(x["crc"]["mean_miss"]), f(x["crc"]["frac_above"]), f(x["crc"]["p95_miss"]), f(x["crc"]["mean_flag"])]) + ROW_END)
    (P / "tab_naive_crc.tex").write_text(tabular(
        "cccccccc c".replace(" ", ""), r"$n$ & Visits & Naive miss & Naive $>\alpha$ & Naive flag & CRC miss & CRC $>\alpha$ & CRC p95 & CRC flag", rows))
    nmap = {"random": "Random flagger", "logreg_vitals": "Logistic regression (vitals)", "gbm_vitals_only": "GBM (vitals only)",
            "A_tfidf": "TF-IDF GBM", "C_retrieval": "TF-IDF + retrieval GBM"}
    rows = [" & ".join([nmap[k], f(v["auroc_mcmed"]), f(v["0.05"]["miss"]), f(v["0.05"]["flag"]), f(v["0.05"]["ppv"]), f(v["0.1"]["miss"]), f(v["0.1"]["flag"]),
                        f(v["0.1"]["ppv"])]) + ROW_END for k, v in sf["matched"].items()]
    (P / "tab_matched.tex").write_text(tabular("lccccccc", r"Scorer & Crit.\ AUROC & Miss@.05 & Flag@.05 & PPV@.05 & Miss@.10 & Flag@.10 & PPV@.10", rows))
    d = sf["diag"]
    rows = [r"Critical share (ESI 1--2) & " + f(d["crit_prevalence"]["mimic_valB"]) + " & " + f(d["crit_prevalence"]["mcmed"]) + ROW_END,
            r"Vitals-only critical AUROC & " + f(d["vitals_only_crit_auroc"]["mimic_valB"]) + " & " + f(d["vitals_only_crit_auroc"]["mcmed"]) + ROW_END,
            r"Temperature missing & " + f(d["missing_vitals_frac"]["mimic_valB"]["temperature"]) + " & " + f(d["missing_vitals_frac"]["mcmed"]["temperature"]) + ROW_END,
            r"Site-classifier AUROC (vitals, arrival, gender) & \multicolumn{2}{c}{" + f(d["domain_classifier_auroc_vitals_arrival_gender"]) + "}" + ROW_END]
    (P / "tab_diag.tex").write_text(tabular("lcc", r"Diagnostic & MIMIC VAL-B & MC-MED", rows))
    macros.append(rf"\newcommand{{\numCritShareMimic}}{{{d['crit_prevalence']['mimic_valB']:.2f}}}")
    macros.append(rf"\newcommand{{\numCritShareMcmed}}{{{d['crit_prevalence']['mcmed']:.2f}}}")
    macros.append(rf"\newcommand{{\numSiteAuroc}}{{{d['domain_classifier_auroc_vitals_arrival_gender']:.3f}}}")
    rw = sf["reweighted"]["0.05"]
    macros += [rf"\newcommand{{\numReweightMissZero}}{{{rw['zero_shot']['miss']:.3f}}}", rf"\newcommand{{\numReweightMissW}}{{{rw['reweighted']['miss']:.3f}}}"]
    if r:
        rows = []
        for n_loc in ("1000", "5000"):
            ft, ix = sf["finetune"][n_loc], r["mcmed"]["C_tfidf+retrieval"]["adapt"][n_loc]
            rows.append(" & ".join([n_loc, f(ft["critical_auroc"]), f(ft["flag"]), f(ix["critical_auroc"]), f(ix["flag"])]) + ROW_END)
        (P / "tab_finetune.tex").write_text(tabular("ccccc", r"Local labels & Fine-tuned GBM AUROC & Flag & Retrieval-index AUROC & Flag", rows))
if r:
    cn = {"A_tfidf": "TF-IDF", "B_retrieval": "Retrieval", "C_tfidf+retrieval": "TF-IDF + retrieval"}
    rows = [" & ".join([cn[k], f(v["macro_f1"]), f(v["qwk"]), f(v["critical_auroc"])]) + ROW_END for k, v in r["inDomain"].items()]
    (P / "tab_ret_indomain.tex").write_text(tabular("lccc", r"Model (VAL-B) & Macro-F1 & QWK & Critical AUROC", rows))
    cols = [("A_tfidf|index_en", "TF-IDF"), ("C_tfidf+retrieval|index_en", r"+Retr.\ (EN idx)"), ("C_tfidf+retrieval|index_aug", r"+Retr.\ (aug idx)")]
    rows = [" & ".join([c.replace("_", r"\_"), *[f(r["language"][c][k]["macro_f1"]) for k, _ in cols]]) + ROW_END for c in r["language"]]
    (P / "tab_ret_lang.tex").write_text(tabular("lccc", "Condition & " + " & ".join(h for _, h in cols), rows))
    rows = []
    for n_idx in ("0", "1000", "5000"):
        for k in [c for c in ("A_tfidf", "C_tfidf+retrieval") if c in r["mcmed"]]:
            a = r["mcmed"][k]["adapt"][n_idx]
            rows.append(" & ".join([n_idx, cn[k], f(a["critical_auroc"]), f(a["macro_f1"]), f(a["qwk"]), f(a["miss"]), f(a["flag"])]) + ROW_END)
    (P / "tab_ret_adapt.tex").write_text(tabular(
        "llccccc", r"Local labels in index & Model & Crit.\ AUROC & Macro-F1 & QWK & Miss & Flag rate", rows))
dc = jl(R / "decomp.json")
if dc:
    nm_ = {"V_vitals_only": "Vitals + arrival only", "T_tfidf_only": "Complaint TF-IDF only", "R_only_retrieval": "Retrieval features only",
           "R_vitals+retrieval": "Vitals + retrieval", "E_vitals+embedding_pca": "Vitals + embedding PCA (no retrieval)",
           "K_vitals+tfidf_knn": "Vitals + TF-IDF nearest neighbors", "Y_vitals+target_encoding": "Vitals + complaint target encoding",
           "A_vitals+tfidf": "A: vitals + TF-IDF (3 seeds)", "C_vitals+tfidf+retrieval": "C: A + retrieval (3 seeds)"}
    rows = []
    for k, label in nm_.items():
        v = dc["variants"][k]
        rows.append(" & ".join([label, f(v["valB"]["auroc"]), f(v["mcmed"]["auroc"]), f(v["mcmed"]["auroc"] - v["valB"]["auroc"]),
                                f(v["valB"]["qwk"]), f(v["mcmed"]["qwk"])]) + ROW_END)
    (P / "tab_decomp.tex").write_text(tabular("lccccc", r"Model (5-class GBM) & AUROC VAL-B & AUROC MC-MED & $\Delta$ AUROC & QWK VAL-B & QWK MC-MED", rows))
    rows = [" & ".join([k.replace("tau", r"$\tau$").replace("=", "{=}"), f(v["valB"]["auroc"]), f(v["mcmed"]["auroc"]), f(v["mcmed"]["qwk"])]) + ROW_END
            for k, v in sorted(dc["ktau"].items())]
    (P / "tab_ktau.tex").write_text(tabular("lccc", r"Retrieval setting (vitals + retrieval) & AUROC VAL-B & AUROC MC-MED & QWK MC-MED", rows))
    g = dc["seed_gain_C_minus_A"]["mcmed"]["auroc"]
    gv = dc["seed_gain_C_minus_A"]["valB"]["auroc"]
    macros += [rf"\newcommand{{\numSeedGainMcmedLo}}{{{min(g):+.3f}}}", rf"\newcommand{{\numSeedGainMcmedHi}}{{{max(g):+.3f}}}",
               rf"\newcommand{{\numSeedGainMimicLo}}{{{min(gv):+.3f}}}", rf"\newcommand{{\numSeedGainMimicHi}}{{{max(gv):+.3f}}}"]
    vv = dc["variants"]
    for key, nm in (("V_vitals_only", "Vit"), ("T_tfidf_only", "Txt"), ("R_only_retrieval", "RetOnly"), ("E_vitals+embedding_pca", "Emb"), ("R_vitals+retrieval", "VitRet")):
        macros += [rf"\newcommand{{\numDec{nm}Mimic}}{{{vv[key]['valB']['auroc']:.3f}}}", rf"\newcommand{{\numDec{nm}Mcmed}}{{{vv[key]['mcmed']['auroc']:.3f}}}"]
    o = dc["overlap"]["exact_complaint_seen_in_train"]
    macros += [rf"\newcommand{{\numSeenMimic}}{{{o['mimic_valB']:.2f}}}", rf"\newcommand{{\numSeenMcmed}}{{{o['mcmed']:.2f}}}"]
nh = jl(R / "nhamcs_shift.json")
if nh and dc and sf and b2:
    NM = {"V": "V_vitals_only", "T": "T_tfidf_only", "A": "A_vitals+tfidf", "C": "C_vitals+tfidf+retrieval"}
    rows = [r"Critical share (ESI 1--2) & " + " & ".join(f(x) for x in (d["crit_prevalence"]["mimic_valB"], d["crit_prevalence"]["mcmed"], nh["crit_share"])) + ROW_END]
    for key, label in (("V", "Vitals + arrival only"), ("T", "Complaint TF-IDF only"), ("A", "A: vitals + TF-IDF"), ("C", "C: A + retrieval")):
        v = dc["variants"][NM[key]]
        rows.append(" & ".join([label, f(v["valB"]["auroc"]), f(v["mcmed"]["auroc"]), f(nh["models"][NM[key]]["nhamcs"]["auroc"])]) + ROW_END)
    (P / "tab_three.tex").write_text(tabular("lccc", r"Critical AUROC (5-class GBM) & MIMIC VAL-B & MC-MED & NHAMCS", rows))
    pm, pc = b2["mimic_test_C_vs_A"], b2["mcmed_C_vs_A"]
    gm_, gc_ = pm["paired_vs_v1"]["critical_auroc"], pc["paired_vs_v1"]["critical_auroc"]
    pn = nh["paired_auroc_C_minus_A"]
    cc = nh["models"][NM["C"]]
    rows = [" & ".join(["MIMIC-IV-ED test (sealed)", ci(pm, "critical_auroc"), f"{gm_['diff_point']:+.3f} [{gm_['lo']:+.3f}, {gm_['hi']:+.3f}]"]) + ROW_END,
            " & ".join(["MC-MED (zero-shot)", ci(pc, "critical_auroc"), f"{gc_['diff_point']:+.3f} [{gc_['lo']:+.3f}, {gc_['hi']:+.3f}]"]) + ROW_END,
            " & ".join(["NHAMCS (zero-shot)", f"{cc['nhamcs']['auroc']:.3f} [{cc['nhamcs_auroc_ci'][0]:.3f}, {cc['nhamcs_auroc_ci'][1]:.3f}]",
                        f"{pn['point']:+.3f} [{pn['lo']:+.3f}, {pn['hi']:+.3f}]"]) + ROW_END]
    (P / "tab_gain3.tex").write_text(tabular("lcc", r"Setting & Model C critical AUROC [95\% CI] & Paired gain over A [95\% CI]", rows))
    rows = []
    for k, nm in (("A", "A (TF-IDF)"), ("C", "C (+ retrieval)")):
        for a in ("0.05", "0.1"):
            z, w_ = sf["zero_shot"][f"{k}@{a}"], nh["zero_shot"][f"{NM[k]}@{a}"]
            rows.append(" & ".join([nm, f"{float(a):.2f}", ci(z, "miss"), f(z["flag"]["point"]), ci(w_, "miss"), f(w_["flag"]["point"])]) + ROW_END)
    (P / "tab_shift3.tex").write_text(tabular("llcccc", r"Model & $\alpha$ & MC-MED miss [CI] & MC-MED flag & NHAMCS miss [CI] & NHAMCS flag", rows))
    mn = {"random": "Random flagger", "gbm_vitals_only": "Vitals-only GBM", "A_tfidf": "A (TF-IDF)", "C_retrieval": "C (+ retrieval)"}
    mnn = {"random": "random", "gbm_vitals_only": "V_vitals_only", "A_tfidf": "A_vitals+tfidf", "C_retrieval": "C_vitals+tfidf+retrieval"}
    rows = []
    for k, label in mn.items():
        a_, b_ = sf["matched"][k], nh["matched"][mnn[k]]
        rows.append(" & ".join([label, f(a_["auroc_mcmed"]), f(a_["0.05"]["flag"]), f(a_["0.05"]["ppv"]), f(b_["auroc"]), f(b_["0.05"]["flag"]), f(b_["0.05"]["ppv"])]) + ROW_END)
    (P / "tab_matched3.tex").write_text(tabular("lcccccc", r"Scorer ($\alpha=0.05$) & MC-MED AUROC & Flag & PPV & NHAMCS AUROC & Flag & PPV", rows))
    rows = [" & ".join([str(x["n_cal"]), f(x["naive"]["mean_miss"]), f(x["naive"]["frac_above"]), f(x["naive"]["mean_flag"]), f(x["crc"]["mean_miss"]),
                        f(x["crc"]["frac_above"]), f(x["crc"]["mean_flag"])]) + ROW_END for x in nh["naive_vs_crc"]]
    (P / "tab_nhamcs_naive.tex").write_text(tabular("ccccccc", r"$n$ & Naive miss & Naive $>\alpha$ & Naive flag & CRC miss & CRC $>\alpha$ & CRC flag", rows))
    zA, zC = nh["zero_shot"][f"{NM['A']}@0.05"], nh["zero_shot"][f"{NM['C']}@0.05"]
    macros += [rf"\newcommand{{\numNhN}}{{{nh['n_visits']:,}}}".replace(",", "{,}"), rf"\newcommand{{\numNhClusters}}{{{nh['n_clusters']}}}",
               rf"\newcommand{{\numNhCrit}}{{{nh['crit_share']:.2f}}}", rf"\newcommand{{\numNhSeen}}{{{nh['diag']['exact_complaint_seen_in_train']:.2f}}}",
               rf"\newcommand{{\numNhGain}}{{{pn['point']:+.3f} [{pn['lo']:+.3f}, {pn['hi']:+.3f}]}}",
               rf"\newcommand{{\numNhMissA}}{{{zA['miss']['point']:.3f}}}", rf"\newcommand{{\numNhMissC}}{{{zC['miss']['point']:.3f}}}",
               rf"\newcommand{{\numNhFlagC}}{{{zC['flag']['point']:.2f}}}"]
    for key in ("V", "T", "A", "C"):
        macros.append(rf"\newcommand{{\numNhAuroc{key}}}{{{nh['models'][NM[key]]['nhamcs']['auroc']:.3f}}}")
    macros.append(rf"\newcommand{{\numNhMimicAurocV}}{{{nh['models'][NM['V']]['valB']['auroc']:.3f}}}")
    macros.append(rf"\newcommand{{\numNhMimicAurocT}}{{{nh['models'][NM['T']]['valB']['auroc']:.3f}}}")
    x50 = nh["naive_vs_crc"][0]
    macros += [rf"\newcommand{{\numNhNaiveFifty}}{{{x50['naive']['mean_miss']:.3f}}}", rf"\newcommand{{\numNhNaiveFiftyAbove}}{{{x50['naive']['frac_above']:.2f}}}"]
    mt = nh["matched"]
    macros += [rf"\newcommand{{\numNhRandFlag}}{{{mt['random']['0.05']['flag']:.2f}}}", rf"\newcommand{{\numNhCFlag}}{{{mt[NM['C']]['0.05']['flag']:.2f}}}"]
if macros:
    (P / "numbers.tex").write_text("\n".join(macros) + "\n")


(R / f"SUMMARY_{mode}.md").write_text("\n".join(md) + "\n")
print("tables written to", P, "| mode:", mode)
