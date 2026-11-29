"""TriageSafe research demo (Stage 1: embedding map; Stage 2: patient check). Run: streamlit run dashboard/app.py
Research demo only - NOT a medical device and NOT clinical advice. Shows aggregates of similar past complaints, never patient rows."""
import os
import sys
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from dashboard import core
from triagesafe import multilingual as ML

st.set_page_config(page_title="TriageSafe research demo", layout="wide")
MIN_SHOW = 20  # only complaints seen at least this often are ever displayed


@st.cache_resource(show_spinner="Loading model and embedding index...")
def resources():
    from sentence_transformers import SentenceTransformer
    return core.load(), SentenceTransformer(core.EMB_MODEL, device="cpu")


art, embedder = resources()
mp = art["map"]


def map_figure(query_xyz=None, nb_map_pos=None, rotate=True, height=650):
    fig = go.Figure()
    fig.add_trace(go.Scatter3d(
        x=mp["xyz"][:, 0], y=mp["xyz"][:, 1], z=mp["xyz"][:, 2], mode="markers", name="complaints",
        marker=dict(size=3.5 + 2.2 * np.log10(mp["n"]), color=mp["crit_share"], colorscale=[[0, "#2da44e"], [0.5, "#e8b923"], [1, "#d1242f"]], cmin=0, cmax=1, opacity=0.88,
                    colorbar=dict(title="share critical<br>(ESI 1-2)", len=0.6)),
        text=[f"{art['strings'][i]}<br>cases: {int(n)}<br>critical: {c:.0%}" for i, n, c in zip(mp["idx"], mp["n"], mp["crit_share"])],
        hoverinfo="text"))
    if nb_map_pos is not None and len(nb_map_pos):
        fig.add_trace(go.Scatter3d(x=mp["xyz"][nb_map_pos, 0], y=mp["xyz"][nb_map_pos, 1], z=mp["xyz"][nb_map_pos, 2], mode="markers",
                                   name="consulted (similar)", marker=dict(size=7, color="rgba(0,0,0,0)", line=dict(color="black", width=3))))
    if query_xyz is not None:
        fig.add_trace(go.Scatter3d(x=[query_xyz[0]], y=[query_xyz[1]], z=[query_xyz[2]], mode="markers+text", name="your input",
                                   text=["your input"], textposition="top center", marker=dict(size=11, color="#d1242f", symbol="diamond")))
    ang = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    frames = [go.Frame(layout=dict(scene_camera=dict(eye=dict(x=1.9 * np.cos(a), y=1.9 * np.sin(a), z=0.9)))) for a in ang]
    fig.frames = frames
    fig.update_layout(height=height, margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h", y=0.02),
                      scene=dict(xaxis_title="meaning axis 1", yaxis_title="meaning axis 2", zaxis_title="meaning axis 3",
                                 camera=dict(eye=dict(x=1.9, y=0.4, z=0.9))),
                      updatemenus=[dict(type="buttons", x=0.02, y=0.98, buttons=[
                          dict(label="Rotate", method="animate", args=[None, dict(frame=dict(duration=60, redraw=True), fromcurrent=True, transition=dict(duration=0), mode="immediate")]),
                          dict(label="Pause", method="animate", args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")])])] if rotate else [])
    return fig


def neighbours_table(q, limit=8):
    """Most similar FREQUENT complaints (seen >= MIN_SHOW times, so no rare/identifying strings) with how those cases turned out."""
    _, ni, ns = core.knn_features(q, art["E"][mp["idx"]], art["C"][mp["idx"]], k=limit)
    rows = []
    for j, sim in zip(ni, ns):
        i = int(mp["idx"][j])
        n = float(art["C"][i].sum())
        rows.append({"similar complaint": art["strings"][i], "similarity": round(float(sim), 2), "past cases": int(n),
                     "share critical (ESI 1-2)": f"{art['C'][i][:2].sum() / n:.0%}", "mean ESI": round(float((art["C"][i] * np.arange(1, 6)).sum() / n), 2)})
    return rows, [int(j) for j in ni]


st.title("TriageSafe research demo")
st.warning("Research prototype. Not a medical device and not clinical advice. It shows summaries of similar past complaints (MIMIC-IV-ED), never patient records.")
tab1, tab2 = st.tabs(["1 · Embedding map", "2 · Check a patient"])

with tab1:
    st.markdown("**Each dot is a distinct chief complaint seen at least 20 times.** Position = meaning (similar complaints sit close together, "
                "in any language). Colour = share of past cases that were critical (ESI 1-2). Press *Rotate* to animate.")
    st.plotly_chart(map_figure(), use_container_width=True)
    st.caption(f"{len(mp['n']):,} complaints, from {art['n_train_rows']:,} training stays. Layout: {mp['layout']} of the 384-number embeddings; "
               "distances on the map are only approximate, but nearby dots have similar meaning.")
    q1 = st.text_input("Find the complaints closest in meaning to:", "chest pain", key="q1")
    if q1.strip():
        e = embedder.encode([q1.strip().lower()], normalize_embeddings=True)[0].astype(np.float32)
        rows, _ = neighbours_table(e, limit=10)
        st.table(rows)

with tab2:
    left, right = st.columns([1, 2])
    with left:
        with st.form("patient"):
            text = st.text_input("Chief complaint (English, Hindi or Hinglish)", "chest pain, shortness of breath")
            c1, c2 = st.columns(2)
            temp = c1.number_input("Temperature (°F)", 90.0, 108.0, 98.6, 0.1)
            hr = c2.number_input("Heart rate", 20, 250, 88)
            rr = c1.number_input("Resp. rate", 4, 60, 18)
            spo2 = c2.number_input("SpO2 (%)", 50, 100, 98)
            sbp = c1.number_input("Systolic BP", 40, 260, 125)
            dbp = c2.number_input("Diastolic BP", 20, 160, 78)
            skip = st.multiselect("Not measured", core.V6, [])
            arrival = st.selectbox("Arrival", ["WALK IN", "AMBULANCE", "OTHER"])
            gender = st.selectbox("Gender", core.GENDER, index=1)
            alpha = st.radio("Safety target: critical patients missed", [0.05, 0.10], format_func=lambda a: f"{int(a*100)}%", horizontal=True)
            go_btn = st.form_submit_button("Run check", type="primary")
        st.caption(f"The safety threshold is calibrated on MIMIC validation data (miss {art['stats'][alpha]['miss']:.1%}, "
                   f"flags {art['stats'][alpha]['flag']:.0%} of patients, {art['stats'][alpha]['ppv']:.0%} of flagged are critical). "
                   "At another hospital it must be recalibrated with local labels.")
    with right:
        if go_btn or "last" in st.session_state:
            if go_btn:
                vit = {"temperature": temp, "heartrate": hr, "resprate": rr, "o2sat": spo2, "sbp": sbp, "dbp": dbp}
                vit = {k: v for k, v in vit.items() if k not in skip}
                st.session_state["last"] = (text, vit, arrival, gender, alpha)
            text, vit, arrival, gender, alpha = st.session_state["last"]
            res = core.predict(art, embedder, text, vit, arrival, gender)
            lam = art["lam"][alpha]
            flagged = res["p_critical"] >= lam
            (st.error if flagged else st.success)(
                ("FLAG: possible critical patient, route for urgent clinician review" if flagged else "Not flagged by the safety rule (clinician judgement still required)"))
            m1, m2, m3 = st.columns(3)
            m1.metric("Probability critical (ESI 1-2)", f"{res['p_critical']:.0%}")
            m2.metric("Flag threshold", f"{lam:.0%}")
            m3.metric("Most likely level", core.ESI_NAMES[int(np.argmax(res["probs"]))].split(" (")[0])
            bar = go.Figure(go.Bar(x=[n.split(" (")[0] for n in core.ESI_NAMES], y=res["probs"], marker_color=["#d1242f", "#e5732a", "#e8b923", "#7fb069", "#3a86c8"]))
            bar.update_layout(height=230, margin=dict(l=0, r=0, t=20, b=0), yaxis=dict(range=[0, 1], tickformat=".0%"), title="Model probability per ESI level")
            st.plotly_chart(bar, use_container_width=True)
            rows, pos = neighbours_table(res["q"])
            st.markdown("**What the model consulted:** the most similar frequent past complaints (seen at least 20 times) and how those cases turned out")
            st.table(rows)
            ranges = {"temperature": (96.8, 100.4, "°F"), "heartrate": (50, 100, "bpm"), "resprate": (10, 22, "/min"), "o2sat": (92, 100, "%"),
                      "sbp": (90, 180, "mmHg"), "dbp": (50, 110, "mmHg")}
            vrows = []
            for k, (lo, hi, u) in ranges.items():
                v = vit.get(k)
                vrows.append({"vital": k, "value": "not measured" if v is None else f"{v} {u}", "reference range": f"{lo}-{hi} {u}",
                              "status": "-" if v is None else ("OUT OF RANGE" if (v < lo or v > hi) else "ok")})
            st.markdown("**Vitals check** (simple reference ranges for display; they are not the model's rules)")
            st.table(vrows)
            _, ni, ns = core.knn_features(res["q"], art["E"][mp["idx"]], art["C"][mp["idx"]], k=15)  # neighbours that are on the map
            wts = np.exp((ns - ns[0]) / core.TAU)
            qxyz = (wts[:, None] * mp["xyz"][ni]).sum(0) / wts.sum()  # t-SNE has no projection: place at the centre of the closest neighbours
            st.markdown("**Where this complaint sits on the map** (placed at the centre of its closest neighbours; ringed dots = similar complaints consulted)")
            st.plotly_chart(map_figure(qxyz, pos, height=480), use_container_width=True)
            with st.expander("Language check: the same complaint in Hinglish and Hindi (lexicon rendering, synthetic)"):
                out = []
                for sc in ("hinglish", "hindi"):
                    t2 = ML.render(text.lower(), sc)
                    r2 = core.predict(art, embedder, t2, vit, arrival, gender)
                    out.append({"version": sc, "text": t2, "probability critical": f"{r2['p_critical']:.0%}", "flagged": r2["p_critical"] >= lam})
                st.table(out)
                st.caption("The Hindi/Hinglish text is produced by a small hand-written lexicon, so this is a synthetic robustness check, not real patient speech.")
        else:
            st.info("Enter a complaint and vitals on the left, then press Run check.")
