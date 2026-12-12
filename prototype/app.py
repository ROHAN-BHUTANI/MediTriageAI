"""MediTriageAI research demo (Streamlit). Run: streamlit run prototype/app.py
RESEARCH DEMO - NOT A MEDICAL DEVICE. See reports/final_delivery/PROTOTYPE_GUIDE.md."""
import json
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from prototype.ai_layer import ai_annotation, ai_available, deterministic_fallback
from prototype.engine import Engine, normalise
from prototype import hx_demo, safety, response_enhancer as RE

st.set_page_config(page_title="MediTriageAI research demo", layout="wide")
st.title("MediTriageAI - research demonstration")
st.error("RESEARCH DEMO, NOT A MEDICAL DECISION. Do not enter real patient data. Nothing here is clinically validated and nothing replaces a clinician "
         "or emergency assessment. The XLM-R checkpoint is an UNTRAINED step-0 export (mechanics only). The 'Research demo' tab uses a small TF-IDF baseline "
         "trained on SYNTHETIC data.")


@st.cache_resource(show_spinner="Loading tokenizer + checkpoint (CPU)...")
def get_engine():
    return Engine()


try:
    E = get_engine()
    INFO = E.info()
except Exception as ex:  # keep the demo usable without the 1 GB checkpoint; never fabricate a transformer output
    E, INFO = None, {"error": f"{type(ex).__name__}: {ex}"}
    st.warning("Transformer checkpoint unavailable; transformer tabs are disabled. The HX baseline and the red-flag screen still work.")
EXAMPLES = {  # illustrative, written for this demo, NOT from any dataset
    "Hinglish": "Mera bhut dard ho raha hai aur bukhar bhi hai",
    "English": "I have had a headache and fever since yesterday morning",
    "Mixed": "Doctor, my pet mein dard hai since two days and kuch khaya nahi",
    "Spelling variation": "Meraa bohot dardh hoo rha hain kaal se",
    "Ambiguous": "Tabiyat theek nahi lag rahi",
}
if "txt" not in st.session_state:
    st.session_state.txt = EXAMPLES["Hinglish"]
c = st.columns(len(EXAMPLES))
for col, (k, v) in zip(c, EXAMPLES.items()):
    if col.button(k + " (illustrative)", use_container_width=True):
        st.session_state.txt = v
text = st.text_area("Complaint (English / Hindi / Romanized Hindi / Hinglish)", key="txt", height=90, max_chars=safety.MAX_CHARS + 50)
lang_sel = st.selectbox("Language of the complaint", ["Auto-detect (script only)", "English", "Hindi (Devanagari)", "Romanized Hindi", "Hinglish"])
use_norm = st.checkbox("Apply deterministic spelling normalisation before the model", False)

ok_in, why = safety.validate(text)
if not ok_in:
    st.warning(why); st.stop()
detected = safety.detect_language(text)
if lang_sel.startswith("Auto"):
    st.caption(f"Detected script: {detected} (English, Romanized Hindi and Hinglish all look 'latin' and cannot be told apart by script).")
elif (lang_sel.startswith("Hindi") and detected == "latin") or (not lang_sel.startswith("Hindi") and detected == "hindi"):
    st.warning(f"Selected language ({lang_sel}) does not match the detected script ({detected}). Results are shown anyway.")
flags = safety.red_flags(text)
if flags:
    st.error("EMERGENCY WARNING SIGNS MENTIONED (rule-based keyword screen, not ML): " + "; ".join(flags) + ". " + safety.EMERGENCY_NOTE)
else:
    st.info("No red-flag keyword matched. That does NOT mean this is safe: the screen is small and not validated. " + safety.EMERGENCY_NOTE)
inp = normalise(text)[0] if use_norm else text
R = E.run(inp) if E is not None else None

st.divider()
st.header("AI-assisted Response Explanation")
st.caption("Communication layer only. It is NOT the classifier: it cannot change the model output and cannot overrule the emergency screen above. "
           "Not a diagnosis; not clinically validated; no accuracy claim is made for it.")
_B = hx_demo.HXBaseline().predict(text) if hx_demo.available() and not safety.too_short(text) else None
_ctx = RE.build_context(text, detected, flags, _B)
_L = st.columns([1, 1, 2])
_lang = _L[0].radio("Explanation language", RE.LANGS, index=RE.LANGS.index(RE.default_language(detected)), format_func=RE.LANG_NAMES.get, horizontal=True)
_llm_ok = RE.llm_available()
_use_llm = _L[1].checkbox("Add AI restatement (optional)", False, disabled=not _llm_ok,
                          help="Needs env MEDITRIAGE_AI_API_KEY. Sends only the complaint text to the provider. May incur API cost.")
_consent = bool(_use_llm and _L[2].checkbox("I confirm this text is synthetic / non-identifiable and may be sent to an external API"))
if not _llm_ok:
    st.info("No API key set (MEDITRIAGE_AI_API_KEY): the offline template explanation below is used. It is rule-driven text, not a generative AI.")
_left, _right = st.columns(2)
with _left:
    st.subheader("Original model output (unchanged)")
    _lab = _ctx["urgency_label"]
    st.metric("HX baseline urgency", "INSUFFICIENT INFORMATION" if safety.too_short(text) else ("UNCERTAIN - model abstains" if _ctx["abstained"] else hx_demo.URG_TEXT.get(_lab, str(_lab))),
              f"top p={_ctx['urgency_p']} (uncalibrated)" if _lab else None)
    st.write("Red-flag screen (rule-based):", "; ".join(flags) if flags else "no keyword matched")
with _right:
    st.subheader("Explanation (does not alter the output on the left)")
    _res = RE.enhance(_ctx, _lang, _use_llm, _consent)
    st.caption("Mode: " + _res["mode"])
    for _h, _sec in zip(_res["headings"], _res["sections"]):
        st.markdown(f"**{_h}**")
        for _line in _sec:
            (st.error if _h == _res["headings"][3] and flags and _line == _sec[0] else st.write)(_line)
    if _res["llm_error"]:
        st.warning(_res["llm_error"])
    if not RE.invariants_hold(_ctx, _res):
        st.error("Explanation failed its safety check and is not trustworthy: use the model output and the emergency warning above only.")
tab = st.tabs(["Research demo (HX baseline)", "Prediction", "Tokens & pipeline", "Embeddings", "Model info", "AI assist (optional)", "Experiment", "Limitations"])

with tab[0]:
    st.subheader("Research demo: TF-IDF baseline trained on synthetic HX data (real model, weak, not validated)")
    if not hx_demo.available():
        st.warning("Baseline artifact missing. Run: python scripts/hx/exp_baselines_s2.py")
    elif safety.too_short(text):
        st.warning("INSUFFICIENT INFORMATION: fewer than 3 words. No urgency or specialist is shown.")
    else:
        B = hx_demo.HXBaseline().predict(text)
        u, sp = B["urgency"], B["specialist"]
        a, b = st.columns(2)
        for col, name, d in ((a, "Urgency (HX scale U1-U5 + flags)", u), (b, "Specialist group", sp)):
            if d["abstained"]:
                col.metric(name, "UNCERTAIN - model abstains", f"top p={d['top_p']}")
            else:
                col.metric(name, hx_demo.URG_TEXT.get(d["top"], d["top"]), f"p={d['top_p']}")
            col.bar_chart(d["probs"])
        st.caption(f"Trained on: {hx_demo.HXBaseline().trained_on}. Abstains below p={hx_demo.ABSTAIN_P} (untuned heuristic). On exposed dev/eval families its macro-F1 was about 0.49-0.54 (urgency) and 0.09-0.17 (specialist); about 28-36% of truly urgent synthetic cases were predicted less urgent. See reports/final_submission/EXPERIMENTAL_RESULTS.md.")
        if flags and (u["abstained"] or u["top"] not in ("U1", "U2")):
            st.warning("The red-flag screen matched but the baseline did not rate this as U1/U2 (or abstained). The model is weak and can under-triage; follow the emergency warning above, not the model output.")
        st.info("Illustrative research output on synthetic-style text. Not clinical advice, not a triage decision.")

if E is None:
    st.stop()  # only the HX baseline tab is usable without the checkpoint

with tab[1]:
    st.subheader("ML prediction (real forward pass, untrained heads)")
    a, b = st.columns(2)
    for col, name, lab, pr in ((a, "Department", E.spec, R["probs_specialist"]), (b, "Urgency (S1-S5)", E.sev, R["probs_severity"])):
        col.metric(name, lab[max(range(len(pr)), key=pr.__getitem__)])
        col.bar_chart({l: p for l, p in zip(lab, pr)})
        col.caption("Top alternatives: " + ", ".join(f"{lab[i]} {pr[i]:.3f}" for i in sorted(range(len(pr)), key=lambda i: -pr[i])[:3]))
    st.caption(f"Inference {R['inference_ms']} ms (CPU) | seq len {R['seq_len']}" + (" | TRUNCATED to 64" if R["truncated"] else ""))
    st.info("Predictions come from a checkpoint with global_step=0. Near-uniform probabilities are expected. "
            "Reference only: a TF-IDF baseline on the repo data reaches macro-F1 0.25 (department) - see Experiment tab.")

with tab[2]:
    st.subheader("Text -> tokens -> IDs -> mask -> shapes")
    st.dataframe({"token": R["tokens"], "id": R["ids"], "mask": R["attention_mask"],
                  "custom": [t in set(E.added) for t in R["tokens"]]}, use_container_width=True)
    st.json(R["shapes"]); st.write("CLS norm", round(R["cls_norm"], 3))
    st.write("Logits (specialist):", [round(x, 3) for x in R["logits_specialist"]])
    st.write("Logits (severity):", [round(x, 3) for x in R["logits_severity"]])

with tab[3]:
    st.subheader("Custom-token embeddings (real rows; script: scripts/inspect_embeddings.py)")
    rep = ROOT / "reports/final_delivery/embedding_inspection/report.json"
    if rep.exists():
        J = json.loads(rep.read_text())
        st.write(f"{J['n_added_tokens']} added tokens, dim {J['embedding_dim']}; **{J['n_anchored']} anchored**, "
                 f"{J['n_unanchored_random_init']} keep the HF resize init.")
        st.dataframe([{k: r.get(k) for k in ("token", "token_id", "anchor", "anchored", "init_cos_to_anchor", "init_norm", "ckpt_norm")}
                      for r in J["custom_tokens"]], use_container_width=True)
        st.dataframe(J["report_tokens"], use_container_width=True)
        png = rep.parent / "pca.png"
        if png.exists():
            st.image(str(png), caption="PCA of real embedding rows")
    else:
        st.warning("Run: python scripts/inspect_embeddings.py --checkpoint results/xlm_roberta_large/checkpoint.pt")

with tab[4]:
    st.subheader("Model info"); st.json({k: v for k, v in INFO.items()})
    st.warning("The submitted report describes 10 departments, 7 tokens, hidden 256 head. This checkpoint has 13 departments, "
               "39 added tokens and linear heads. See reports/final_delivery/PROJECT_AUDIT.md.")

with tab[5]:
    st.subheader("AI assist: separate from the ML model")
    fb = deterministic_fallback(text, R)
    st.write("**Deterministic fallback (always on, offline):**"); st.json(fb)
    st.caption("The AI layer never edits the ML prediction, never outputs a label, and is off unless enabled.")
    if not ai_available():
        st.info("MEDITRIAGE_AI_API_KEY is not set -> AI layer disabled. The fallback above is all that runs.")
    else:
        ok = st.checkbox("I confirm this text is synthetic/non-identifiable and may be sent to an external API")
        if ok and st.button("Ask AI to paraphrase / flag ambiguity"):
            r = ai_annotation(text, R)
            st.json(r) if r["ok"] else st.error(f"AI unavailable ({r['error']}); fallback shown above.")

with tab[6]:
    st.subheader("ML-only vs ML+normalisation (fixed protocol)")
    f = ROOT / "reports/final_delivery/prototype_experiment/results.json"
    if f.exists():
        J = json.loads(f.read_text()); keys = ("accuracy", "balanced_accuracy", "macro_f1", "macro_f1_en", "macro_f1_hinglish")
        st.table({k: {m: J[k][m] for m in keys} for k in ("ml_only", "ml_plus_normalisation")})
        st.write("delta macro-F1:", J["delta_macro_f1"], "| AI workflow:", J["ai_workflow"])
        st.caption("Normalisation did not improve results here. English subset scores far above Hinglish (degradation).")
    else:
        st.warning("Run: python prototype/normalization_experiment.py")

with tab[7]:
    st.markdown("""- Research demo only; not a medical device, not clinical advice, never deployed.
- Severity labels in the repo data are regex-generated and ~96% one class; accuracy there equals the majority baseline.
- 'Hinglish' training text is synthetic/templated; no clinician validation.
- The submitted report's 89.9%/88.0% could not be reproduced from any local artifact.
- Demo examples are illustrative, written for this demo, not real patients.""")
