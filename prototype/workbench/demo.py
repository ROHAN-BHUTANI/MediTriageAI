"""Section G: live research demo. Real models only; every stage of the pipeline is shown."""
from __future__ import annotations

import html
import re
import time

import streamlit as st

from prototype import ai_assist, hx_demo, safety, xlmr_urgency, response_enhancer as RE
from prototype.workbench.ui import chip

SAMPLES = {  # illustrative text written for this demo; not taken from any dataset and not real patients
    "English": "I have had a headache and fever since yesterday morning",
    "Hindi": "मेरे पिताजी को सीने में दर्द है और पसीना आ रहा है",
    "Romanized Hindi": "mujhe do din se bukhar hai aur sar dard bhi hai",
    "Hinglish": "Mera bhut dard ho raha hai aur bukhar bhi hai",
    "Emergency-style": "my father is not breathing and his lips are blue",
}


@st.cache_resource(show_spinner=False)
def get_tfidf():
    return hx_demo.HXBaseline() if hx_demo.available() else None


@st.cache_resource(show_spinner="Loading the fine-tuned XLM-R model (first use only, CPU)...")
def get_xlmr():
    try:
        return xlmr_urgency.XLMRUrgency(), None
    except Exception as ex:  # missing weights, hash mismatch, missing tokenizer cache: never fabricate an output
        return None, f"{type(ex).__name__}: {ex}"


@st.cache_resource(show_spinner=False)
def get_tokenizer():
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained("xlm-roberta-base", local_files_only=True)
    except Exception:
        return None


def normalise(text: str):
    """Spelling-variant -> canonical map from the repo's own table (same logic as prototype/engine.py, without importing torch)."""
    from src.hinglish_perturbation import _VARIANT_TABLE
    m = {}
    for e in _VARIANT_TABLE:
        for alt in e.alternatives:
            m.setdefault(alt.lower(), e.canonical)
    changes = []

    def sub(mo):
        w = mo.group(0)
        c = m.get(w.lower())
        if c and c != w.lower():
            changes.append((w, c))
            return c
        return w
    return re.sub(r"[A-Za-z]+", sub, text), changes


def matched_features(tf, text, k=8):
    v, clf = tf.m["urgency"]
    X = v.transform([text])
    names = v.get_feature_names_out()
    row = X.tocoo()
    return sorted(((names[c], round(float(val), 3)) for c, val in zip(row.col, row.data)), key=lambda r: -r[1])[:k]


def _set_sample(t):
    st.session_state.txt = t
    st.session_state.input_msg = ""


def _analyze():
    ok, why = safety.validate(st.session_state.txt)
    if not ok:
        st.session_state.analysis, st.session_state.input_msg = None, why
    else:
        st.session_state.analysis, st.session_state.input_msg = st.session_state.txt.strip(), ""


def live_demo():
    st.header("Live research demo")
    st.caption("Type a short complaint or use a synthetic example. The page shows each stage of the pipeline. Estimates come from trained research models; the red-flag screen is separate.")
    for k, v in (("txt", ""), ("analysis", None), ("input_msg", "")):
        st.session_state.setdefault(k, v)
    tf, XL = get_tfidf(), xlmr_urgency.status()
    cols = st.columns(len(SAMPLES))
    for col, (label, t) in zip(cols, SAMPLES.items()):
        col.button(label, key=f"s_{label}", on_click=_set_sample, args=(t,), width="stretch")
    st.text_area("Complaint", key="txt", height=90, max_chars=safety.MAX_CHARS + 50, label_visibility="collapsed",
                 placeholder="e.g. I have had a headache and fever since yesterday morning  |  मुझे दो दिन से बुखार है  |  mujhe do din se bukhar hai")
    c1, c2 = st.columns([1, 2])
    c1.button("Analyze complaint", type="primary", on_click=_analyze, width="stretch")
    if XL["available"]:
        use_xlmr = c2.toggle("Also run the trained XLM-R research model (slower the first time)", value=True, key="use_xlmr")
    else:
        use_xlmr = False
        c2.caption("Trained XLM-R: unavailable on this computer (weights are not stored in Git). Only the TF-IDF model will run.")
    if st.session_state.input_msg:
        st.warning(st.session_state.input_msg)
    text = st.session_state.analysis
    if not text:
        st.info("Enter a complaint and press **Analyze complaint**. The untrained step-0 checkpoint is deliberately not used here: its output would carry no learned meaning.")
        return
    if st.session_state.txt.strip() != text:
        st.info("The text has changed since the last analysis. Press **Analyze complaint** to update the results.")
    detected = safety.detect_language(text)
    flags, short = safety.red_flags(text), safety.too_short(text)

    st.subheader("1. Input and processing")
    norm, changes = normalise(text)
    SCRIPT = {"hindi": "Devanagari (Hindi)", "latin": "Latin letters (English, Romanized Hindi or Hinglish; not distinguishable by script)", "mixed": "mixed Devanagari and Latin", "unknown": "unknown"}
    st.markdown(f"<div class='mt-stage'><b>Original input:</b> {html.escape(text)}<br><span class='mt-muted'>Detected script: {html.escape(SCRIPT.get(detected, detected))}. {len(text.split())} words.</span></div>", unsafe_allow_html=True)
    if changes:
        st.markdown(f"<div class='mt-stage'><b>Spelling-normalised text:</b> {html.escape(norm)}<br><span class='mt-muted'>Changes: "
                    + ", ".join(f"{html.escape(a)} &rarr; {html.escape(b)}" for a, b in changes) + ". Shown for inspection; the models below receive the <b>original</b> text.</span></div>", unsafe_allow_html=True)
    else:
        st.markdown("<div class='mt-stage'><b>Spelling-normalised text:</b> no known spelling variants found, text unchanged. <span class='mt-muted'>(The models receive the original text.)</span></div>", unsafe_allow_html=True)
    tk = get_tokenizer()
    with st.expander("Tokenization"):
        if tk is not None:
            pieces = tk.tokenize(text)
            st.write(f"XLM-R sentencepiece tokenizer (xlm-roberta-base, the one used by the trained XLM-R model): **{len(pieces)}** pieces.")
            st.code(" | ".join(pieces))
        else:
            st.write("The XLM-R tokenizer is not in the local Hugging Face cache, so no pieces are shown.")
        if tf and not short:
            feats = matched_features(tf, text)
            st.write("TF-IDF model: highest-weighted vocabulary features found in this text (word or word pair, tf-idf weight):")
            st.code(", ".join(f"{a} ({b})" for a, b in feats) if feats else "none: no words of this text are in the model vocabulary")

    st.subheader("2. Safety screen (separate rules, not a model)")
    if flags:
        st.markdown(f"""<div class="mt-alert" role="alert"><h3>Possible emergency warning signs mentioned</h3>
        <ul style="margin:4px 0 8px 18px">{''.join(f'<li>{html.escape(f)}</li>' for f in flags)}</ul>
        <p><b>{html.escape(safety.EMERGENCY_NOTE)}</b></p>
        <p class="mt-muted" style="color:#7A1F1F">Keyword rules on the text only. Independent of the model estimates below.</p></div>""", unsafe_allow_html=True)
    else:
        st.markdown(f"""<div class="mt-calm"><h3>No configured emergency keyword was detected</h3>
        <p>This does <b>not</b> mean the situation is safe. The screen is a short, hand-written keyword list and has not been validated.</p>
        <p>{html.escape(safety.EMERGENCY_NOTE)}</p></div>""", unsafe_allow_html=True)

    st.subheader("3. Model estimates")
    tfp = tf.predict(text) if (tf and not short) else None
    xl, xl_err = None, None
    if use_xlmr and not short:
        mod, xl_err = get_xlmr()
        if mod:
            t0 = time.time()
            xl = mod.predict(text)
            xl["ms"] = round((time.time() - t0) * 1000)
    st.caption("Model selected: " + ("word TF-IDF + logistic regression" + (" and trained XLM-R-base (urgency only)" if XL["available"] and use_xlmr and not xl_err else "")) +
               ". Scores are raw model outputs, **uncalibrated**: they are not probabilities of being correct.")
    mA, mB = st.columns(2)
    with mA, st.container(border=True):
        st.markdown(f"**TF-IDF baseline** &nbsp;{chip('ml')}", unsafe_allow_html=True)
        if tf is None:
            st.warning("Model file missing. Rebuild with: python scripts/hx/exp_baselines_s2.py")
        elif short:
            st.markdown("<div class='mt-big'>Not enough information</div>", unsafe_allow_html=True)
            st.caption("Fewer than 3 words: no urgency or specialist estimate is produced.")
        else:
            u, sp = tfp["urgency"], tfp["specialist"]
            st.markdown("<span class='mt-muted'>Urgency (U1 most urgent, U5 least urgent)</span>", unsafe_allow_html=True)
            if u["abstained"]:
                st.markdown("<div class='mt-big'>No estimate</div>", unsafe_allow_html=True)
                st.caption(f"Top score {u['top_p']} is below the abstention threshold {hx_demo.ABSTAIN_P} (untuned).")
            else:
                st.markdown(f"<div class='mt-big'>{html.escape(hx_demo.URG_TEXT.get(u['top'], u['top']))}</div>", unsafe_allow_html=True)
                st.caption(f"Raw score {u['top_p']} (uncalibrated).")
            st.markdown("<span class='mt-muted'>Specialist estimate (weak part of the model)</span>", unsafe_allow_html=True)
            st.markdown("**No estimate** (abstains)" if sp["abstained"] else f"**{html.escape(str(sp['top']))}** &nbsp;<span class='mt-muted'>raw score {sp['top_p']}</span>", unsafe_allow_html=True)
            with st.expander("All urgency scores (uncalibrated)"):
                st.bar_chart(u["probs"])
    with mB, st.container(border=True):
        st.markdown(f"**XLM-R, fine-tuned** &nbsp;{chip('ml') if XL['available'] and not xl_err else chip('off')}", unsafe_allow_html=True)
        if not XL["available"]:
            st.markdown("<div class='mt-big'>Unavailable</div>", unsafe_allow_html=True)
            st.caption("The trained weights file is not on this computer. No XLM-R output is shown or simulated.")
        elif not use_xlmr:
            st.markdown("<div class='mt-big'>Switched off</div>", unsafe_allow_html=True)
        elif short:
            st.markdown("<div class='mt-big'>Not enough information</div>", unsafe_allow_html=True)
        elif xl_err:
            st.markdown("<div class='mt-big'>Could not load</div>", unsafe_allow_html=True)
            st.caption("The weights file was found but could not be used; no output is shown. " + xl_err[:160])
        else:
            lab = xl["top"]
            nice = {"INSUFF": "Insufficient information", "OOS": "Out of scope (not a clinical complaint)"}.get(lab, hx_demo.URG_TEXT.get(lab, lab))
            st.markdown("<span class='mt-muted'>Urgency (urgency only; no specialist output)</span>", unsafe_allow_html=True)
            st.markdown(f"<div class='mt-big'>{html.escape(nice)}</div>", unsafe_allow_html=True)
            st.caption(f"Raw softmax score {xl['top_p']} (uncalibrated). No abstention rule. {xl['ms']} ms on CPU.")
            with st.expander("All urgency scores (uncalibrated)"):
                st.bar_chart(xl["probs"])
    low = lambda lab, ab: ab or lab not in ("U1", "U2")
    models_low = (tfp is not None and low(tfp["urgency"]["top"], tfp["urgency"]["abstained"])) and (xl is None or low(xl["top"], False))
    if flags and models_low:
        st.warning("The safety screen found warning signs, but the model estimate(s) do not rate this as most urgent (U1/U2) or abstain. "
                   "These models can under-triage (see section H). Follow the emergency guidance above, not the model.")

    st.subheader("4. Plain-language explanation")
    ctx = RE.build_context(text, detected, flags, tfp)
    e1, e2 = st.columns([2, 3])
    lang = e1.radio("Explanation language", RE.LANGS, index=RE.LANGS.index(RE.default_language(detected)), format_func=RE.LANG_NAMES.get, horizontal=True)
    use_llm = consent = False
    if RE.llm_available():
        with e2.expander("Optional: add one AI-written restatement (external service)"):
            st.caption("Sends only the complaint text to an external AI provider and may cost money. Off by default.")
            use_llm = st.checkbox("Add an AI restatement of my complaint", False)
            consent = bool(use_llm and st.checkbox("I confirm this text is synthetic and not identifiable, and I agree it may be sent to the external service"))
    else:
        e2.caption("Offline explanation from fixed templates. No external AI service is used.")
    res = RE.enhance(ctx, lang, use_llm, consent)
    with st.container(border=True):
        st.caption("Mode: " + res["mode"] + ". The explanation describes the TF-IDF estimate and the safety screen. It cannot change either of them.")
        for h, sec in zip(res["headings"], res["sections"]):
            st.markdown(f"**{h}**")
            for line in sec:
                (st.error if h == res["headings"][3] and flags and line == sec[0] else st.write)(line)
        if res["llm_error"]:
            st.warning(res["llm_error"])
        if not RE.invariants_hold(ctx, res):
            st.error("The explanation failed its safety check and is not trustworthy. Use the safety screen and the model estimates above only.")
    st.subheader("5. AI-assisted explanation and second opinion")
    st.caption("Explanation of the model is always available offline. The second opinion is optional, comes from an external model, and is shown beside the trained models. It can only make the reading more cautious, never calmer.")
    if tf and not short:
        ex = ai_assist.explain_tfidf(tf.m["urgency"], text)
        with st.container(border=True):
            st.markdown(f"**Why the TF-IDF model leaned towards {html.escape(str(ex['label']))}** (offline, read from the model's own coefficients)")
            if ex["for"] or ex["against"]:
                c1, c2 = st.columns(2)
                c1.markdown("Pushed towards this class")
                c1.code("\n".join(f"{t}  ({w:+.3f})" for t, w in ex["for"]) or "none")
                c2.markdown("Pushed away from this class")
                c2.code("\n".join(f"{t}  ({w:+.3f})" for t, w in ex["against"]) or "none")
            st.caption(ex["note"])
    if xl and not short:
        with st.container(border=True):
            ex2 = ai_assist.explain_occlusion(mod.predict, text)
            st.markdown(f"**Why the fine-tuned XLM-R leaned towards {html.escape(str(ex2['label']))}** (offline word-deletion test on the model itself, {ex2['n_calls']} model calls)")
            if ex2["for"] or ex2["against"]:
                c1, c2 = st.columns(2)
                c1.markdown("Words that pushed towards this class")
                c1.code("\n".join(f"{t}  (-{w:.3f} if removed)" for t, w in ex2["for"]) or "none")
                c2.markdown("Words that pushed away from this class")
                c2.code("\n".join(f"{t}  (+{abs(w):.3f} if removed)" for t, w in ex2["against"]) or "none")
            st.caption(ex2["note"])
    opinion = None
    with st.container(border=True):
        st.markdown("**Second opinion (optional, external model)**")
        if not ai_assist.provider_available():
            st.caption("Not configured. To enable it, set the environment variable GEMINI_API_KEY before starting the app. The key is never stored by the app. Nothing is sent without your consent below.")
        elif short:
            st.caption("The text is too short to send.")
        else:
            st.caption("Sends only this complaint text to Google's Gemini service and may cost money. Use synthetic text only. The live call worked once on 13 Dec 2026 (synthetic text); its accuracy has not been evaluated.")
            if st.checkbox("I agree to send this synthetic text to the external service", key="so_consent"):
                opinion = ai_assist.second_opinion(text, True)
                if opinion["ok"]:
                    st.markdown(f"External model says **{html.escape(opinion['urgency'])}**: {html.escape(opinion['reason'])}")
                else:
                    st.warning("The second opinion is unavailable (" + opinion["error"] + "). Nothing was changed.")
    labs = [m for m in ((tfp["urgency"]["top"] if tfp and not tfp["urgency"]["abstained"] else None), (xl["top"] if xl else None)) if m]
    cr = ai_assist.cautious_reading(labs, flags, opinion)
    if cr["label"]:
        st.markdown(f"<div class='mt-stage'><b>Cautious reading: {html.escape(cr['label'])}</b> (most urgent of the available views, set by the {html.escape(cr['source'])}). "
                    "This only escalates. It is a research heuristic, not a validated decision.</div>", unsafe_allow_html=True)
    with st.expander("How this pipeline works"):
        st.markdown("1. Validate input (not empty, at most 500 characters, contains letters; under 3 words gets no estimate). 2. Detect script. 3. Estimate urgency with the TF-IDF model (and XLM-R if enabled). "
                    "4. Run the keyword safety screen separately. 5. Restate the results in plain language from fixed templates. Nothing in step 5 can change steps 3 or 4.")
