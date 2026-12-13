"""MediTriageAI Research Workbench (Streamlit).
Run from the repository root:  python -m streamlit run prototype/app.py --server.port 8791 --server.address localhost
RESEARCH WORKBENCH - NOT A MEDICAL DEVICE. Synthetic-data models; not clinically validated.

Every number and chart is read from a project artifact (results/, reports/, data/) or is a labelled calculation from one.
Sections: A overview, B dataset, C baselines, D XLM-R lab, E embeddings, F architecture, G live demo, H error analysis, I evidence library, J TriageSafe (Stream D, aggregate results only).
"""
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from prototype.workbench import demo, pages_research as P, pages_triagesafe as TS, pages_pitch as PT
from prototype.workbench.ui import CSS

st.set_page_config(page_title="MediTriageAI | Research Workbench", layout="wide", initial_sidebar_state="expanded")
st.markdown(CSS, unsafe_allow_html=True)

PAGES = {
    "A. Overview": P.overview,
    "B. Dataset explorer": P.dataset,
    "C. Baseline experiments": P.baselines,
    "D. XLM-R experiment lab": P.xlmr_lab,
    "E. Embedding laboratory": P.embedding_lab,
    "F. Architecture and pipeline": P.architecture,
    "G. Live research demo": demo.live_demo,
    "H. Error analysis and safety": P.error_analysis,
    "I. Evidence library": P.evidence,
    "J. TriageSafe (real data)": TS.triagesafe,
    "K. Pitch and limits": PT.pitch,
}

with st.sidebar:
    st.markdown("### MediTriageAI")
    st.caption("Multilingual urgency-classification research")
    page = st.radio("Section", list(PAGES), key="nav", label_visibility="collapsed")
    st.divider()
    st.caption("**Research workbench, not a medical device.** Synthetic data, no clinical validation. Do not enter real patient information. In an emergency contact local emergency services (India: 112).")

PAGES[page]()
