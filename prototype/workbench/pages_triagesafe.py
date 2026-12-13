"""TriageSafe (Stream D) results page. Read-only: aggregate results from files already in the repository.
No patient-level data is loaded or shown. Stream D is a separate study from the Stream C demo model."""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from prototype.workbench import data as D
from prototype.workbench.ui import cards, table, unavailable

MM = "archive/old_workspace/results/mm/summary.json"
AF = "archive/old_workspace/reports/transfer_mimic/agefree_v1/summary_agefree.json"
IDX = "EXPERIMENT_INDEX.csv"
ARCH = ["text_mt", "struct_mt", "concat_mt", "gated_plain_mt", "gated_ind_mt", "gated_aug_noind_mt", "concat_ind_aug_mt", "proposed_mt"]
NAME = {"text_mt": "text only", "struct_mt": "vitals only", "concat_mt": "concatenation", "gated_plain_mt": "gated",
        "gated_ind_mt": "gated + indicators", "gated_aug_noind_mt": "gated + augmentation",
        "concat_ind_aug_mt": "concat + ind. + aug.", "proposed_mt": "proposed (gated + ind. + aug.)"}


def _ms(x):
    return f"{x[0]:.3f} ± {x[1]:.3f}"


def triagesafe():
    st.header("TriageSafe: real emergency-department data (Stream D)")
    st.info("Separate study from the live demo (Stream C). It uses structured data (a text embedding plus 6 vital signs) from credentialed datasets. "
            "Only aggregate results from the repository are shown here; no patient records are loaded. Not clinically validated.")
    mm, af = D.read_json(MM), D.read_json(AF)
    if not mm or not af:
        return unavailable("TriageSafe result files", f"{MM} and {AF}")
    models, archs = mm["models"], af["archs"]

    # ---- D1 from the experiment index
    try:
        idx = pd.read_csv(D.ROOT / IDX).set_index("experiment_id")
        st.subheader("D1: audited LightGBM and the ALC-FS rule")
        for k in ("D01", "D02"):
            st.markdown(f"**{k}** ({idx.loc[k, 'model']}): {idx.loc[k, 'results']}")
            cav = idx.loc[k, "caveat"]
            st.caption(f"Status: {idx.loc[k, 'evaluation_status']}." + (f" Caveat: {cav}" if isinstance(cav, str) else ""))
    except Exception:
        unavailable("EXPERIMENT_INDEX.csv", "needed for the D1 rows")

    # ---- D2 headline cards
    st.subheader("D2: eight architectures x 3 seeds (48 checkpoints in total)")
    pd_ = mm["paired_differences"]

    def diff(key):
        m, lo, hi = pd_[key]["urg_macro_f1"]
        return f"{m:+.3f}", f"paired bootstrap 95% CI {lo:.3f} to {hi:.3f}"

    cards([("Concat vs text", *diff("concat_mt - text_mt")), ("Concat vs vitals", *diff("concat_mt - struct_mt")),
           ("Proposed vs concat", *diff("proposed_mt - concat_mt")), ("Checkpoints", "48", "24 with age + 24 age-free; hashes verified")])
    st.caption("Cards show the paired macro-F1 difference on MC-MED test. An interval that includes 0 means the difference is not demonstrated.")
    rows = [{"Architecture": NAME[k], "Macro-F1": _ms(models[k]["urg_macro_f1"]), "Critical recall": _ms(models[k]["critical_recall"]),
             "Under-triage": _ms(models[k]["under_triage"]), "Critical AUROC": _ms(models[k]["highcrit_auroc"])} for k in ARCH]
    table(rows)
    st.caption(f"Source: {MM}. MC-MED test, age included, mean ± sd over 3 seeds.")
    df = pd.DataFrame({"architecture": [NAME[k] for k in ARCH], "macro-F1": [models[k]["urg_macro_f1"][0] for k in ARCH],
                       "sd": [models[k]["urg_macro_f1"][1] for k in ARCH]})
    df["lo"], df["hi"] = df["macro-F1"] - df["sd"], df["macro-F1"] + df["sd"]
    base = alt.Chart(df).encode(x=alt.X("architecture:N", sort=list(df.architecture), axis=alt.Axis(labelAngle=-35, labelLimit=160), title=None))
    st.altair_chart((base.mark_bar(color="#5B8DB8").encode(y=alt.Y("macro-F1:Q", scale=alt.Scale(domain=[0, 0.7]))) +
                     base.mark_errorbar(color="#1E293B").encode(y=alt.Y("lo:Q", title="macro-F1"), y2="hi:Q")
                     ).properties(height=280),
                    width="stretch")

    # ---- external under-triage
    st.subheader("The external validation problem (age removed)")
    rows, long = [], []
    for k in ARCH:
        a, b = archs[k]["af_mcmed"], archs[k]["af_mimic"]
        rows.append({"Architecture": NAME[k], "MC-MED critical recall": _ms(a["crit_recall"]), "MIMIC-ED critical recall": _ms(b["crit_recall"]),
                     "MIMIC-ED under-triage": _ms(b["under_triage"]), "MIMIC-ED macro-F1": _ms(b["macro_f1"])})
        long += [{"architecture": NAME[k], "dataset": "MC-MED test", "critical recall": a["crit_recall"][0]},
                 {"architecture": NAME[k], "dataset": "MIMIC-IV-ED external", "critical recall": b["crit_recall"][0]}]
    table(rows)
    st.altair_chart(alt.Chart(pd.DataFrame(long)).mark_bar().encode(
        x=alt.X("architecture:N", sort=[NAME[k] for k in ARCH], axis=alt.Axis(labelAngle=-35, labelLimit=160), title=None),
        y=alt.Y("critical recall:Q", scale=alt.Scale(domain=[0, 0.6])), xOffset="dataset:N",
        color=alt.Color("dataset:N", scale=alt.Scale(range=["#2A9D8F", "#C8553D"])), tooltip=["architecture", "dataset", "critical recall"]).properties(height=280),
        width="stretch")
    ext = [archs[k]["af_mimic"]["crit_recall"][0] for k in ARCH]
    ut = [archs[k]["af_mimic"]["under_triage"][0] for k in ARCH]
    st.error(f"Trained on MC-MED and tested on MIMIC-IV-ED, critical recall was only {min(ext):.2f} to {max(ext):.2f} and under-triage {min(ut):.2f} to {max(ut):.2f} "
             f"across the eight architectures. This is **not clinically safe** and supports no deployment claim.")
    st.markdown("**Audit verdict: PASS WITH LIMITATIONS.** Fusion of text and vitals beats either alone. A benefit of the proposed gated design over simple concatenation "
                "was not demonstrated. ESI labels are nurse-assigned, so the target is partly circular.")
    st.caption(f"Source: {AF}. Intervals and paired tests are in the full report and the audit files.")
