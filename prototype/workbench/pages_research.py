"""Workbench sections A-F, H, I. Every number shown is read from an artifact file or is a labelled calculation from one."""
from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from prototype import hx_demo, safety, xlmr_urgency
from prototype.workbench import data as D
from prototype.workbench import inventory as INV
from prototype.workbench.ui import bar, cards, chip, confusion, pct, table, unavailable

BASELINES = {"majority": "Majority class", "structure_only": "Structure only (length/script features)",
             "tfidf_word": "Word TF-IDF + logistic regression", "tfidf_char": "Character TF-IDF + logistic regression"}


@st.cache_data(show_spinner=False)
def docs():
    return D.dataset_docs()


@st.cache_data(show_spinner=False)
def dsum():
    d = docs()
    return D.dataset_summary(d) if d else None


@st.cache_data(show_spinner=False)
def base_res():
    return D.baseline_results()


@st.cache_data(show_spinner=False)
def xrun():
    return D.xlmr_run()


@st.cache_data(show_spinner=False)
def emb():
    return D.embedding_report(), D.embedding_vectors()


def under_triage_from_matrix(labels, matrix):
    """Calculation (not a stored value): share of true U1/U2 rows predicted as U3, U4 or U5."""
    tot = hit = 0
    for t in ("U1", "U2"):
        if t in labels:
            row = matrix[labels.index(t)]
            tot += sum(row)
            hit += sum(row[labels.index(p)] for p in ("U3", "U4", "U5") if p in labels)
    return (hit / tot if tot else None), tot


def systems():
    ck = xlmr_urgency.status()
    return [
        {"System": "Streamlit TF-IDF model", "What it is": "Word TF-IDF + logistic regression, urgency and specialist", "Trained": "yes (train families)", "Used by": "Live demo (section G)", "Local status": "available" if hx_demo.available() else "missing"},
        {"System": "Legacy step-0 XLM-R checkpoint", "What it is": "MediTriageTransformer (vocab injection, 13 specialist + 5 severity heads)", "Trained": "NO, epoch 0 / step 0", "Used by": "Embedding inspection only", "Local status": "not in this copy (real embedding rows saved)"},
        {"System": "Trained XLM-R research model", "What it is": "xlm-roberta-base sequence classifier, 7 urgency labels, no injected tokens", "Trained": "yes, 3 epochs, CPU", "Used by": "Experiment lab (D); optional in live demo", "Local status": "available" if ck["available"] else "unavailable (weights absent)"},
        {"System": "Track B app", "What it is": "English MIMIC-IV-ED LightGBM + conformal threshold (FastAPI + React)", "Trained": "yes, different data", "Used by": "Separate application, not this workbench", "Local status": "needs credentialed local data; not part of this app"},
    ]


# ================================================================================================= A. overview
def overview():
    s, xr = dsum(), xrun()
    st.markdown("""<div class="mt-hero"><h1>MediTriageAI Research Workbench</h1>
<div class="sub">Multilingual urgency classification of short symptom text: what works, what fails, and the evidence</div>
<p>Can a small multilingual model sort short complaints, written in English, Hindi, Romanized Hindi or Hinglish, by urgency, and how does it
compare with a plain word-frequency baseline? This workbench exposes the dataset, every experiment and the trained model files behind the answer, together with
the failures. Every figure is read from a project file; nothing here is simulated.</p></div>""", unsafe_allow_html=True)
    st.write("")
    if s:
        cards([("Documents", f"{s['total']:,}", "synthetic texts"), ("Scenarios", f"{s['scenarios']}", "authored cases"),
               ("Concept families", f"{s['families']}", "split unit"), ("Language forms", len(D.LANGS), "en / hi / romanized / hinglish"),
               ("Classes", len(D.URG), "U1-U5, INSUFF, OOS")])
    else:
        unavailable("Dataset", "data/meditriageai_hx/ not found.")
    st.subheader("Research contribution")
    st.markdown("""
- **A family-level evaluation protocol** for multilingual triage text: whole concept families are held out of training, so a model cannot score by memorising paraphrases of a case it has seen.
- **A controlled comparison** of word and character TF-IDF baselines with a fine-tuned XLM-R-base, with family-bootstrap confidence intervals and a separate measure of *under-triage* (urgent text rated less urgent).
- **A cautious result:** on this data XLM-R is not shown to beat the lexical baseline (intervals overlap), and every model misses a large share of urgent cases.
- **An embedding inspection** of a Romanized-Hindi vocabulary-injection experiment, which found that most injected tokens were not anchored to an existing word.""")
    st.subheader("Headline results (read from the result files)")
    dv, ev = xr["metrics_dev"], xr["metrics_eval"]
    if dv and ev:
        rows = []
        for k, name in (("tfidf_word", "Word TF-IDF + LR"), ("xlmr_base_finetuned", "XLM-R base, fine-tuned")):
            lo, hi = ev[k]["macro_f1_ci95_family_bootstrap"]
            rows.append({"Model": name, "Dev macro-F1": dv[k]["macro_f1_present_classes"], "Eval macro-F1": ev[k]["macro_f1_present_classes"],
                         "Eval 95% interval": f"{lo} to {hi}", "Urgent rated less urgent, eval": pct(ev[k]["under_triage"]["under_triage_any"])})
        table(rows)
        st.caption("Source: results/xlmr_base_hx_urgency/metrics_{dev,eval}.json. Dev and eval partitions are exposed; results are exploratory.")
    else:
        unavailable("XLM-R metrics", "results/xlmr_base_hx_urgency/metrics_*.json")
    st.subheader("Workflow")
    st.markdown("""<div class="mt-flow">
<div class="mt-step"><b>1. Author</b>86 concept families, 4 language forms</div><div class="mt-arrow">&rarr;</div>
<div class="mt-step"><b>2. Split</b>by family: 45 / 16 / 25</div><div class="mt-arrow">&rarr;</div>
<div class="mt-step"><b>3. Baselines</b>majority, structure, TF-IDF</div><div class="mt-arrow">&rarr;</div>
<div class="mt-step"><b>4. XLM-R</b>fine-tune, 3 epochs, CPU</div><div class="mt-arrow">&rarr;</div>
<div class="mt-step"><b>5. Evaluate</b>macro-F1, CI, under-triage</div><div class="mt-arrow">&rarr;</div>
<div class="mt-step"><b>6. Inspect</b>errors, embeddings</div></div>""", unsafe_allow_html=True)
    st.subheader("Actual project status")
    ck = xlmr_urgency.status()
    st.markdown(f"""<table class="mt-status"><tr><th>Item</th><th>Status</th></tr>
<tr><td>Live demo model</td><td>{chip('ml', 'word TF-IDF + logistic regression')} trained on the train families only; loads from <code>prototype/artifacts</code></td></tr>
<tr><td>Trained XLM-R research checkpoint</td><td>{chip('ok', 'present') if ck['available'] else chip('off')} {'local file, not in Git' if ck['available'] else 'weights not on this computer; recorded results are shown instead'}</td></tr>
<tr><td>Legacy step-0 XLM-R checkpoint</td><td>{chip('warn', 'untrained')} not in this copy; used only for embedding inspection (real rows saved in a 100 KB file)</td></tr>
<tr><td>Data validity</td><td>{chip('warn', 'synthetic, AI-authored')} no clinician or native-speaker review; dev and eval partitions exposed (no sealed test)</td></tr>
<tr><td>Clinical use</td><td>{chip('warn', 'none')} research prototype, not a medical device</td></tr></table>""", unsafe_allow_html=True)
    st.subheader("Four systems that are easy to confuse")
    table(systems())


# ================================================================================================= B. dataset
def dataset():
    st.header("Dataset explorer")
    s, d = dsum(), docs()
    if not s:
        return unavailable("Dataset files", "data/meditriageai_hx/pilot_v1_2_style_balanced.jsonl and splits_S2_family_map.json")
    st.caption("MEDiTRIAGEAI-HX v1.2. Counts are computed live from the JSONL and the split map.")
    p = s["parts"]
    cards([("Total documents", f"{s['total']:,}", f"{s['scenarios']} scenarios"), ("Families", s["families"], "unit of the split"),
           ("Train", f"{p['train']['documents']:,}", f"{p['train']['families']} families"), ("Dev", f"{p['dev']['documents']:,}", f"{p['dev']['families']} families"),
           ("Eval", f"{p['eval']['documents']:,}", f"{p['eval']['families']} families")])
    st.info("**The data are synthetic and AI-authored.** Texts and labels were written from a hand-built lexicon with AI assistance. No clinician validated the labels "
            "and no native speaker validated the Hindi, Romanized Hindi or Hinglish. Dev and eval partitions were inspected, so there is no untouched test set.")
    c1, c2 = st.columns(2)
    with c1:
        bar(s["urg"], D.URG, "Urgency class distribution")
    with c2:
        bar(s["lang"], D.LANGS, "Language form distribution")
    spec_order = sorted({k for v in s["spec"].values() for k in v})
    bar(s["spec"], spec_order, "Specialist group distribution", height=300)
    c3, c4 = st.columns(2)
    with c3:
        bar(s["kind"], ["original", "phrasingC", "style_cf", "surface"], "Document kind")
    with c4:
        fam = {pt: {u: len({x["fam"] for x in d if x["part"] == pt and x["urg"] == u}) for u in D.URG} for pt in ("train", "dev", "eval")}
        bar(fam, D.URG, "Families per urgency class (the statistical unit)")
        st.caption("Few families back some classes (2 to 3 in dev/eval), so per-class numbers are descriptive, not stable estimates.")
    st.subheader("Browse real documents")
    f1, f2, f3 = st.columns(3)
    part = f1.selectbox("Partition", ["train", "dev", "eval"], index=0, key="ds_part")
    urg = f2.selectbox("Urgency", ["all"] + D.URG, key="ds_urg")
    lang = f3.selectbox("Language", ["all"] + D.LANGS, key="ds_lang")
    sub = [x for x in d if x["part"] == part and (urg == "all" or x["urg"] == urg) and (lang == "all" or x["lang"] == lang)]
    st.caption(f"{len(sub):,} documents match. Showing the first 12.")
    table([{"scenario": x["sid"], "family": x["fam"], "language": x["lang"], "kind": x["kind"], "urgency": x["urg"], "specialist": x["spec"], "text": x["text"]} for x in sub[:12]])
    with st.expander("Methodology, provenance and limitations"):
        qa = D.read_json("data/meditriageai_hx/pilot_v1_qa_status.json")
        st.markdown("""- **Unit:** a *scenario* is one authored case; each is rendered in four language forms, plus extra phrasing, style and surface variants (*kinds*). Variants of one scenario are dependent samples.
- **Split S2:** assigned per *concept family* (45 train / 16 dev / 25 eval) so no family spans partitions. Split file: `data/meditriageai_hx/splits_S2_family_map.json`.
- **Labels:** urgency U1 (most urgent) to U5, plus INSUFF (not enough information) and OOS (out of scope), assigned by a deterministic rule from the authored scenario.
- **Generator:** an AI model with an authored lexicon (see `provenance` in each record). Review status in the file: *researcher_reviewed*. No clinician review. No native-speaker review.
- **Dev/eval class mix differs** (INSUFF and OOS are absent from dev), so macro-F1 is computed over the classes present in each partition.""")
        if qa:
            st.caption("pilot_v1_qa_status.json")
            st.json(qa, expanded=False)


# ================================================================================================= C. baselines
def baselines():
    st.header("Baseline experiments")
    r = base_res()
    if not r:
        return unavailable("Baseline results", "reports/final_submission/experiments/results.json")
    st.caption("Exploratory. Fixed configurations, no tuning, no model selection. Dev and eval are exposed partitions. All values below are read from results.json.")
    res = r["results"]
    rows = []
    for k, name in BASELINES.items():
        row = {"Model": name}
        for sp in ("dev", "eval"):
            x = res.get(f"urg/{k}/{sp}")
            if x:
                lo, hi = x.get("macro_f1_ci95_family_bootstrap", [None, None])
                row[f"{sp} macro-F1"] = x["macro_f1_present_classes"]
                row[f"{sp} 95% CI"] = f"{lo} to {hi}"
                row[f"{sp} balanced acc."] = x["balanced_accuracy"]
                row[f"{sp} under-triage"] = pct(x["under_triage"]["under_triage_any"])
        rows.append(row)
    table(rows)
    c1, c2 = st.columns([1, 2])
    key = c1.selectbox("Model", list(BASELINES), format_func=BASELINES.get, key="bl_model")
    split = c1.radio("Partition", ["eval", "dev"], horizontal=True, key="bl_split")
    x = res.get(f"urg/{key}/{split}")
    if not x:
        return unavailable(f"{BASELINES[key]} / {split}")
    lo, hi = x.get("macro_f1_ci95_family_bootstrap", [None, None])
    with c2:
        cards([("Macro-F1", x["macro_f1_present_classes"], f"95% CI {lo} to {hi}"), ("Balanced accuracy", x["balanced_accuracy"], f"n = {x['n']}"),
               ("Urgent under-triage", pct(x["under_triage"]["under_triage_any"]), "U1/U2 predicted U3-U5"),
               ("Severe under-triage", pct(x["under_triage"]["under_triage_severe"]), "per results.json")])
    cm = x["confusion_matrix"]
    t1, t2, t3 = st.tabs(["Confusion matrix", "Per-class precision / recall", "By language"])
    with t1:
        confusion(cm["labels"], cm["matrix"])
        st.caption("Rows are true classes, columns are predictions; shading is the share of each true row, numbers are counts.")
    with t2:
        table([{"class": c, "precision": v["precision"], "recall": v["recall"], "support": v["support"]} for c, v in x["per_class"].items()])
    with t3:
        bl = x.get("by_language")
        if bl:
            table([{"language": k, "n": v["n"], "macro-F1": v["macro_f1_present_classes"], "balanced acc.": v["balanced_accuracy"]} for k, v in bl.items()])
        else:
            st.write("Not recorded for this model.")
    st.subheader("Controls and ablations")
    perm = res.get("urg/permuted_label_control_tfidf_word/eval")
    abl = res.get("urg/tfidf_word/train_kind_ablation")
    xfer = res.get("urg/tfidf_word/cross_language_transfer_dev_macro_f1")
    if perm:
        st.write(f"Permuted-label control (word TF-IDF, eval): macro-F1 **{perm['macro_f1_present_classes']}**. A model trained on shuffled labels should score near chance.")
    if abl:
        st.write("Train-kind ablation (word TF-IDF macro-F1):", ", ".join(f"{k} = {v}" for k, v in abl.items()))
    if xfer:
        with st.expander("Cross-language transfer, dev macro-F1 (train language -> test language)"):
            st.dataframe(pd.Series(xfer).rename("macro-F1").to_frame(), width="stretch")
    with st.expander("Methodology and reproducibility"):
        st.markdown(f"""- Dataset: `{r['dataset']}`; split: `{r['split']}`; seed {r['seed']}; bootstrap: {r['bootstrap']}.
- Caveat recorded with the results: *{r['caveat']}*
- Status recorded with the results: *{r['status']}*
- Reproduce (this rewrites the result files, so run it only on purpose):""")
        st.code("python scripts/hx/exp_baselines_s2.py", language="powershell")


# ================================================================================================= D. XLM-R lab
def xlmr_lab():
    st.header("XLM-R experiment lab")
    st.caption("This is the **trained research experiment**. It is separate from the untrained step-0 checkpoint and from the live demo model (see section F).")
    x = xrun()
    cfg, man, sel, log, dv, ev = (x[k] for k in ("config", "manifest", "selected", "train_log", "metrics_dev", "metrics_eval"))
    if not (cfg and ev and dv and man and sel and log):
        return unavailable("XLM-R run records", "results/xlmr_base_hx_urgency/*.json")
    ck = xlmr_urgency.status()
    cards([("Checkpoint", "present" if ck["available"] else "unavailable", f"{ck['size_mb']} MB, local only" if ck["available"] else "weights not on this computer"),
           ("Backbone", cfg["model"], "pretrained, 7-class head"), ("Epochs", cfg["epochs"], f"selected epoch {sel['selected_epoch']} (by dev)"),
           ("Trainable params", f"{cfg['trainable_params'] / 1e6:.2f} M", f"of {cfg['total_params'] / 1e6:.2f} M; word embeddings frozen" if cfg.get("freeze_embeddings") else f"of {cfg['total_params'] / 1e6:.2f} M"),
           ("Training time", f"{log[-1]['seconds'] / 60:.0f} min", f"{cfg['device']}, from train_log.json")])
    if not ck["available"]:
        st.info("The trained checkpoint is not on this computer, so nothing can be run. The recorded results below are read from the saved metric files.")
    st.subheader("Configuration")
    c1, c2 = st.columns(2)
    c1.table(pd.DataFrame({"value": {"task": cfg["task"], "learning rate": cfg["lr"], "batch size": cfg["bs"], "max length": cfg["maxlen"], "seed": cfg["seed"],
                                       "loss": cfg["loss"], "device": cfg["device"], "train / dev docs": f"{cfg['n_train']} / {cfg['n_dev']}",
                                       "truncated train+dev docs": cfg["n_truncated_train_dev"]}}).astype(str))
    c2.table(pd.DataFrame({"value": {"torch": cfg["versions"]["torch"], "transformers": cfg["versions"]["transformers"], "python": cfg["versions"]["python"],
                                       "checkpoint sha256": man["checkpoint_sha256"][:16] + "...", "dataset sha256": man["dataset_sha256"][:16] + "...",
                                       "partitions": man["note"]}}).astype(str))
    st.subheader("Recorded training evaluation")
    st.caption("train_log.json holds **three** per-epoch records only (no step-level loss history), so no training curve is drawn. Loss is the last batch of each epoch, not an average.")
    table([{"epoch": e["epoch"], "step": e["step"], "last-batch loss": round(e["last_loss"], 3), "dev macro-F1": e["dev_macro_f1_present"], "dev accuracy": e["dev_accuracy"],
            "cumulative seconds": e["seconds"]} for e in log])
    st.subheader("Results: XLM-R vs word TF-IDF")
    rows = []
    for k, name in (("tfidf_word", "Word TF-IDF + LR"), ("xlmr_base_finetuned", "XLM-R base, fine-tuned")):
        lo, hi = ev[k]["macro_f1_ci95_family_bootstrap"]
        rows.append({"Model": name, "Dev 7-class macro-F1": dv[k]["macro_f1_present_classes"], "Eval 7-class macro-F1": ev[k]["macro_f1_present_classes"],
                     "Eval 95% CI": f"{lo} to {hi}", "Eval U1-U5-only macro-F1": ev[k]["U1_U5_only_rows_macro_f1"],
                     "Under-triage dev": pct(dv[k]["under_triage"]["under_triage_any"]), "Under-triage eval": pct(ev[k]["under_triage"]["under_triage_any"]),
                     "Severe under-triage eval": pct(ev[k]["under_triage"]["under_triage_severe"])})
    table(rows)
    st.markdown("**Reading this table.** The seven-class score includes INSUFF and OOS; the U1-U5-only score covers the five urgency rows alone. They are different measures. "
                "The two models' intervals overlap, so the data do not establish that XLM-R is better. One seed, one configuration, exposed partitions.")
    xm = ev["xlmr_base_finetuned"]["confusion_matrix"]
    lab, mat = xm["labels"], xm["matrix"]
    confusion(lab, mat)
    if "INSUFF" in lab and "U1" in lab:
        row = mat[lab.index("INSUFF")]
        st.write(f"Calculated from the confusion matrix: of **{sum(row)}** INSUFF eval documents, **{row[lab.index('U1')]}** were predicted U1 (most urgent).")
    for n, label in (("XLMR_LIMITATIONS", "XLM-R limitations"), ("XLMR_TRAINING_REPORT", "Training report")):
        t = D.read_text(f"reports/final_submission/{n}.md")
        if t:
            with st.expander(label):
                st.markdown(t)


# ================================================================================================= E. embedding lab
def embedding_lab():
    st.header("Embedding laboratory")
    rep, vec = emb()
    if not rep:
        return unavailable("Embedding inspection report", "reports/final_delivery/embedding_inspection/report.json")
    st.warning("**What this is.** The vocabulary-injection experiment belongs to the legacy MediTriageTransformer. Its only checkpoint is an **untrained step-0** export, so these "
               "vectors are *initial* values. The trained XLM-R research model of section D uses the standard tokenizer with no injected tokens, so none of these rows belong to it.")
    cards([("Base vocabulary", f"{rep['base_vocab_size']:,}", rep["model"]), ("Expanded vocabulary", f"{rep['vocab_size_after_injection']:,}", "after injection"),
           ("Added tokens", rep["n_added_tokens"], "Romanized-Hindi variants"), ("Embedding dim.", rep["embedding_dim"], f"matrix {rep['vocab_size_after_injection']:,} x {rep['embedding_dim']}"),
           ("Anchored", f"{rep['n_anchored']} / {rep['n_added_tokens']}", f"{rep['n_unanchored_random_init']} not anchored")])
    st.markdown(f"**Initialisation.** An added row is a copy of its anchor word's embedding when the anchor is an original single-token word (*anchored*, {rep['n_anchored']} tokens). "
                f"The other {rep['n_unanchored_random_init']} keep the default resize initialisation, i.e. they are **not** tied to any word (the report's own finding). Report provenance: *{rep['provenance']}*.")
    toks = rep["custom_tokens"]
    table([{"token": t["token"], "id": t["token_id"], "anchor": t["anchor"], "anchored": t["anchored"], "pieces before injection": " ".join(t["pieces_before_injection"]),
            "init cos to anchor": None if t["init_cos_to_anchor"] is None else round(t["init_cos_to_anchor"], 4),
            "init norm": None if t["init_norm"] is None else round(t["init_norm"], 3), "checkpoint norm": round(t["ckpt_norm"], 3)} for t in toks])
    st.caption("The checkpoint here is the step-0 export, so its rows equal their initial values and no movement from initialisation can be reported. Anchored rows have cosine 1.0 to the anchor and the norm of a real word; "
               "unanchored rows have a norm near 0.55, far below real words (about 5.9 to 6.5), because they carry the default resize initialisation and were never trained.")
    if vec:
        import numpy as np
        un = [t["token"] for t in toks if not t["anchored"]]
        ci = {n: i for i, (n, k) in enumerate(zip(vec["names"], vec["kinds"])) if k == "custom"}
        rows_un = {tuple(np.round(vec["vectors"][ci[n]], 6)) for n in un if n in ci}
        st.write(f"Calculated from the saved rows: the {len(un)} unanchored tokens hold **{len(rows_un)}** distinct vectors "
                 f"(rows equal to 6 decimals count once), so some added tokens are exact duplicates of one another.")
    st.subheader("Token inspector")
    if not vec:
        st.info("Real vector values are not available: reports/final_submission/workbench/legacy_step0_embedding_rows.npz is missing. Showing report metadata only.")
    tok = st.selectbox("Added token", [t["token"] for t in toks], key="emb_tok")
    t = next(x for x in toks if x["token"] == tok)
    c1, c2 = st.columns(2)
    c1.markdown(f"**Token id** {t['token_id']}  \n**Anchor** {t['anchor']} (id {t['anchor_id']})  \n**Anchored** {'yes' if t['anchored'] else 'no'}  \n"
                f"**Base tokenisation** {' | '.join(t['pieces_before_injection'])}")
    if vec:
        import numpy as np
        idx = {(n, k): i for i, (n, k) in enumerate(zip(vec["names"], vec["kinds"]))}
        v = vec["vectors"][idx[(tok, "custom")]]
        c2.markdown(f"**Row norm** {np.linalg.norm(v):.4f}  \n**First 12 of {len(v)} values (real, step-0)**")
        c2.code(", ".join(f"{a:.4f}" for a in v[:12]))
        if (t["anchor"], "anchor") in idx and t["anchor_id"] is not None and t["anchor_id"] < rep["base_vocab_size"]:
            a = vec["vectors"][idx[(t["anchor"], "anchor")]]
            st.write(f"Cosine similarity to anchor row `{t['anchor']}`: **{D.cosine(v, a):.4f}** (calculated from the two real rows).")
        else:
            st.write("The anchor row is not in the extracted set (the anchor is itself an added token or not a single-token word), so no anchor similarity is shown.")
        sims = sorted(((n, k, D.cosine(v, w)) for n, k, w in zip(vec["names"], vec["kinds"], vec["vectors"]) if not (n == tok and k == "custom")), key=lambda r: -r[2])[:5]
        st.write(f"Most similar among the {len(vec['names'])} saved rows:")
        table([{"row": n, "role": k, "cosine": round(c, 4)} for n, k, c in sims])
        st.subheader("Similarity map")
        coords, var = D.pca_2d(vec["vectors"])
        df = pd.DataFrame({"x": coords[:, 0], "y": coords[:, 1], "token": vec["names"], "role": vec["kinds"]})
        import altair as alt
        base = alt.Chart(df).encode(x=alt.X("x:Q", title=f"PC1 ({var[0]:.0%} variance)"), y=alt.Y("y:Q", title=f"PC2 ({var[1]:.0%} variance)"))
        ch = base.mark_circle(size=70).encode(color=alt.Color("role:N", scale=alt.Scale(range=["#1F3A5F", "#C2410C", "#64748B"])), tooltip=["token", "role"]) + \
            base.transform_filter(alt.datum.role != "custom").mark_text(dy=-9, fontSize=10).encode(text="token:N")
        st.altair_chart(ch.properties(height=380), width="stretch")
        st.caption(f"PCA by SVD on the {len(df)} real 768-dimensional rows saved from the legacy checkpoint ({vec['meta']['note']}). Orange points are the added tokens (hover for names; labels are shown for anchors and reference words only). Overlapping points are identical or near-identical vectors. "
                   "PCA keeps only the two directions of largest variance among these rows, so distances are approximate and the map shows geometry, not meaning.")
        st.caption("Provenance: " + json.dumps({k: vec["meta"][k] for k in ("embedding_key", "shape", "epoch", "global_step")}) + ". Reproduce with scripts/extract_embedding_vectors.py.")
    p = D.ROOT / "reports/final_delivery/embedding_inspection/pca.png"
    if p.is_file():
        with st.expander("PCA figure from the original inspection report"):
            st.image(str(p))


# ================================================================================================= F. architecture
def architecture():
    st.header("Model architecture and inference pipeline")
    st.subheader("Which system is which")
    table(systems())
    st.subheader("Trained XLM-R research model (section D)")
    st.markdown("""<div class="mt-flow">
<div class="mt-step"><b>Tokenizer</b>xlm-roberta-base, no added tokens</div><div class="mt-arrow">&rarr;</div>
<div class="mt-step"><b>Embeddings</b>250,002 x 768, frozen</div><div class="mt-arrow">&rarr;</div>
<div class="mt-step"><b>XLM-R encoder</b>12 layers</div><div class="mt-arrow">&rarr;</div>
<div class="mt-step"><b>Classification head</b>reads the first token</div><div class="mt-arrow">&rarr;</div>
<div class="mt-step"><b>7 urgency logits</b>U1-U5, INSUFF, OOS</div></div>""", unsafe_allow_html=True)
    st.subheader("Legacy MediTriageTransformer (src/model.py, step-0 checkpoint)")
    from src.model import SEVERITY_LABELS, SPECIALIST_CLASSES
    st.markdown(f"""<div class="mt-flow">
<div class="mt-step"><b>Tokenizer + vocabulary injection</b>250,002 + 39 = 250,041 tokens</div><div class="mt-arrow">&rarr;</div>
<div class="mt-step"><b>Embedding layer</b>250,041 x 768</div><div class="mt-arrow">&rarr;</div>
<div class="mt-step"><b>XLM-R encoder</b>base backbone</div><div class="mt-arrow">&rarr;</div>
<div class="mt-step"><b>CLS pooling + dropout 0.1</b>[batch, 768]</div><div class="mt-arrow">&rarr;</div>
<div class="mt-step"><b>Specialist head</b>Linear 768 &rarr; {len(SPECIALIST_CLASSES)}</div><div class="mt-arrow">&rarr;</div>
<div class="mt-step"><b>Severity head</b>Linear 768 &rarr; {len(SEVERITY_LABELS)}</div></div>""", unsafe_allow_html=True)
    st.caption("Head sizes are read from src/model.py (declared in code). This checkpoint's heads are untrained, so it demonstrates the inference mechanics only and carries no learned meaning. "
               "Its labels (13 specialists, 5 severity levels) differ from the 7 urgency labels of the trained experiment.")
    with st.expander("Declared labels"):
        st.write("Specialist:", ", ".join(SPECIALIST_CLASSES))
        st.write("Severity:", ", ".join(SEVERITY_LABELS))
    st.subheader("Tensor shapes from a real forward pass")
    ck = xlmr_urgency.status()
    if not ck["available"]:
        st.info("The trained checkpoint is not on this computer, so no forward pass can be run and no shapes are shown. Shapes are never simulated.")
        return
    txt = st.text_input("Text for the forward pass", "I have had a headache and fever since yesterday", key="fp_text")
    if st.button("Run forward pass (loads the trained model on CPU)", key="fp_btn"):
        from prototype.workbench.demo import get_xlmr
        mod, err = get_xlmr()
        if err:
            return st.error(err)
        shapes = {}

        def grab(name):
            def f(_m, _i, o):
                o = o[0] if isinstance(o, tuple) else getattr(o, "last_hidden_state", o)
                shapes[name] = tuple(o.shape)
            return f
        hs = [mod.model.roberta.embeddings.register_forward_hook(grab("embeddings")), mod.model.roberta.encoder.register_forward_hook(grab("encoder"))]
        enc = mod.tok([txt], truncation=True, max_length=mod.maxlen, return_tensors="pt")
        with mod.torch.no_grad():
            out = mod.model(**enc)
        for h in hs:
            h.remove()
        table([{"stage": "input_ids", "shape": str(tuple(enc["input_ids"].shape))}, {"stage": "embedding layer output", "shape": str(shapes.get("embeddings"))},
               {"stage": "encoder last hidden state", "shape": str(shapes.get("encoder"))}, {"stage": "classification head output (logits)", "shape": str(tuple(out.logits.shape))}])
        st.caption("Recorded by forward hooks on the loaded model. Sequence length depends on the text.")


# ================================================================================================= H. error analysis
@st.cache_data(show_spinner=False)
def abstention():
    d = docs()
    if not (d and hx_demo.available()):
        return None
    v, clf = hx_demo.HXBaseline().m["urgency"]
    ev = [x for x in d if x["part"] == "eval"]
    pr = clf.predict_proba(v.transform([x["text"] for x in ev])).max(axis=1)
    ab = pr < hx_demo.ABSTAIN_P
    urg = [x["urg"] in ("U1", "U2") for x in ev]
    nu = sum(urg)
    return {"n": len(ev), "abstain": float(ab.mean()), "n_urgent": nu, "abstain_urgent": float(sum(bool(a) and u for a, u in zip(ab, urg)) / max(nu, 1))}


def error_analysis():
    st.header("Error analysis and safety")
    x = xrun()
    ev, dv = x["metrics_eval"], x["metrics_dev"]
    if not (ev and dv):
        return unavailable("Metrics files", "results/xlmr_base_hx_urgency/metrics_*.json")
    m = st.radio("Model", ["tfidf_word", "xlmr_base_finetuned"], format_func=lambda k: "Word TF-IDF + LR" if k == "tfidf_word" else "XLM-R base, fine-tuned", horizontal=True, key="ea_model")
    sp = st.radio("Partition", ["eval", "dev"], horizontal=True, key="ea_split")
    r = (ev if sp == "eval" else dv)[m]
    ut, cm = r["under_triage"], r["confusion_matrix"]
    calc, ntot = under_triage_from_matrix(cm["labels"], cm["matrix"])
    st.markdown(f"""<div class="mt-alert"><h3>Measured under-triage: {pct(ut['under_triage_any'])} of truly urgent texts (U1/U2) were rated U3 to U5</h3>
<p>Severe under-triage (urgent text rated U4 or U5): <b>{pct(ut['under_triage_severe'])}</b>. Urgent text predicted INSUFF or OOS: <b>{pct(ut['urgent_predicted_insuff_or_oos'])}</b>. Base: {ut['n_urgent']} urgent documents ({sp}).
These are results on exposed synthetic data, not estimates of real-world performance, and they show the model must not be relied on to judge urgency.</p></div>""", unsafe_allow_html=True)
    if calc is not None and abs(calc - ut["under_triage_any"]) < 0.001:
        st.caption(f"Cross-check, calculated here from the confusion matrix: {pct(calc)} of {ntot} U1/U2 rows predicted U3-U5. Matches the stored value.")
    else:
        st.caption(f"Cross-check from the confusion matrix: {pct(calc)}. This differs from the stored value (the project's definition may differ).")
    c1, c2 = st.columns([3, 2])
    with c1:
        confusion(cm["labels"], cm["matrix"])
    with c2:
        st.markdown("**Recall by urgency class**")
        table([{"class": c, "recall": v["recall"], "precision": v["precision"], "support": v["support"]} for c, v in r["per_class"].items()])
    st.subheader("Known failure cases (stored predictions)")
    st.caption("Documents whose true class is U1 or U2 and whose stored prediction is U3, U4 or U5. Predictions are read from the saved prediction file; text is matched by record order and checked against scenario, language and kind.")
    pf = D.read_json(f"{D.RUN}/predictions_{sp}_{'tfidf_word' if m == 'tfidf_word' else 'xlmr_base_finetuned'}.json")
    dd = [d for d in (docs() or []) if d["part"] == sp]
    if pf and dd and len(pf) == len(dd) and all(p["sid"] == d["sid"] and p["lang"] == d["lang"] and p["kind"] == d["kind"] for p, d in zip(pf, dd)):
        bad = [(p, d) for p, d in zip(pf, dd) if p["true"] in ("U1", "U2") and p["pred"] in ("U3", "U4", "U5")]
        st.write(f"{len(bad)} such documents. By language: {pd.Series([p['lang'] for p, _ in bad]).value_counts().to_dict()}.")
        table([{"family": p["fam"], "language": p["lang"], "true": p["true"], "predicted": p["pred"], "text": d["text"]} for p, d in bad[:15]])
    else:
        st.info("Stored predictions are missing or do not line up with the dataset, so no individual failures are shown.")
    st.subheader("Abstention")
    ab = abstention()
    if ab:
        st.write(f"The demo's TF-IDF model abstains when its top score is below **{hx_demo.ABSTAIN_P}** (an untuned threshold). Calculated here from the saved model on the {ab['n']} eval documents: "
                 f"it abstained on **{pct(ab['abstain'])}**; among {ab['n_urgent']} urgent (U1/U2) documents it abstained on **{pct(ab['abstain_urgent'])}**. "
                 "No abstention evaluation is recorded in the project's result files; this is a calculation, and abstention does not remove under-triage. The XLM-R experiment has no abstention rule.")
    else:
        st.write("Abstention cannot be calculated (model or data missing). The XLM-R experiment has no abstention rule.")
    st.subheader("Red-flag screen: independent of the models")
    st.markdown("A hand-written keyword list (`prototype/safety.py`) runs on the text alone, so a model can never switch it off. It has no measured sensitivity, can miss emergencies, "
                "and also fires on negations. **No keyword match never means safe.** Rules in the current list:")
    st.markdown("\n".join(f"- {n}" for n, _ in safety.RED_FLAGS))


# ================================================================================================= I. evidence library
def evidence():
    st.header("Research evidence library")
    rows = INV.inventory()
    st.caption(f"{sum(r['available'] for r in rows)} of {len(rows)} catalogued artifacts are present on this computer (existence checked just now). Checkpoints are listed but never loaded here.")
    cats = sorted({r["category"] for r in rows})
    cat = st.multiselect("Category", cats, default=cats, key="ev_cats")
    only = st.toggle("Show only artifacts that exist", value=False, key="ev_only")
    sel = [r for r in rows if r["category"] in cat and (r["available"] or not only)]
    table([{"path": r["path"], "type": r["type"], "available": "yes" if r["available"] else "MISSING", "size KB": r["size_kb"], "category": r["category"],
            "public demo": r["public_demo"], "reproduced by": r["reproducible"]} for r in sel])
    st.subheader("Open an artifact")
    viewable = [r for r in sel if r["available"]]
    if not viewable:
        return
    path = st.selectbox("File", [r["path"] for r in viewable], key="ev_file")
    r = next(x for x in viewable if x["path"] == path)
    st.caption(r["note"])
    p = D.ROOT / path
    if p.suffix in (".pt", ".joblib", ".npz"):
        st.info("Binary artifact: not loaded in the browser. " + (f"Reproduce with: {r['reproducible']}" if r["reproducible"] != "n/a" else ""))
    elif p.stat().st_size > 2_000_000:
        st.info("File is larger than 2 MB and is not displayed.")
    elif p.suffix == ".png":
        st.image(str(p))
    elif p.suffix == ".md":
        with st.expander("Rendered Markdown", expanded=True):
            st.markdown(p.read_text(encoding="utf-8", errors="replace"))
    elif p.suffix == ".json":
        st.json(json.loads(p.read_text(encoding="utf-8")), expanded=False)
    else:
        st.code(p.read_text(encoding="utf-8", errors="replace")[:60000], language="python" if p.suffix == ".py" else None)
    with st.expander("Reproducibility: commands from the repository root"):
        st.markdown("The commands that regenerate the main artifacts are listed in `reports/final_submission/final_package/DEMO_COMMANDS.md` and the **Reproduced by** column above. "
                    "Re-running them rewrites tracked evidence, so do it deliberately.")
