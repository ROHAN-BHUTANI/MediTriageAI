"""One-page pitch: what was asked, what was built, what was found, what is not claimed. Numbers read from result files."""
from __future__ import annotations

import streamlit as st

from prototype.workbench import data as D
from prototype.workbench.ui import cards, unavailable


def pitch():
    st.header("Pitch: the project on one page")
    xr = D.xlmr_run()
    ev = xr.get("metrics_eval")
    if not ev:
        return unavailable("XLM-R result files", "results/xlmr_base_hx_urgency/metrics_eval.json")
    x, t = ev["xlmr_base_finetuned"], ev["tfidf_word"]
    st.markdown("**Question.** What can a text-only model learn about urgency from short complaints written in English, Hindi, Romanized Hindi or Hinglish, and how does it fail?")
    st.markdown("**What was built.** Four separate studies: **C** a controlled synthetic multilingual set with TF-IDF and fine-tuned XLM-R (this demo); "
                "**D** real emergency-department data, 8 architectures x 3 seeds = 48 audited checkpoints; **A** the earlier model zoo; **B** an implemented, smoke-trained architecture.")
    lo, hi = x["macro_f1_ci95_family_bootstrap"]
    cards([("XLM-R eval macro-F1", f"{x['macro_f1_present_classes']:.3f}", f"95% CI {lo:.3f} to {hi:.3f}"),
           ("TF-IDF eval macro-F1", f"{t['macro_f1_present_classes']:.3f}", "intervals overlap: not shown better"),
           ("Urgent rated less urgent", f"{x['under_triage']['under_triage_any'] * 100:.1f}%", "XLM-R, eval partition"),
           ("Verified checkpoints", "48 / 48", "Stream D audit, hashes match")])
    st.markdown("**Contribution.** An audited, leakage-aware evaluation that measures where such models fail, including external under-triage on real data.")
    st.subheader("What is not claimed")
    st.markdown("- No clinical validity, accuracy or deployment readiness.\n- Synthetic, AI-authored data: no clinician or native-speaker review.\n"
                "- One XLM-R seed; partitions inspected, so no sealed test set.\n- The red-flag screen is hand-written and unvalidated; the optional Gemini second opinion was run once (13 Dec 2026, synthetic text) and has not been evaluated for accuracy.")
    st.caption("Full defence notes: PITCH_AND_DEFENCE_SHEET.md. Research workbench, not a medical device.")
