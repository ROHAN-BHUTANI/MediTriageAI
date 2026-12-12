"""End-to-end tests of the Streamlit research workbench (prototype/app.py) with Streamlit's AppTest runner.
No external API is ever contacted: the provider call is replaced by a recording fake. XLM-R is switched off except in one skippable test."""
import re

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

from prototype import hx_demo, response_enhancer as RE, xlmr_urgency

pytestmark = pytest.mark.skipif(not hx_demo.available(), reason="TF-IDF artifact missing (python scripts/hx/exp_baselines_s2.py)")


DEMO = "G. Live research demo"


def page(name):
    at = AppTest.from_file("prototype/app.py", default_timeout=300)
    at.run()
    at.radio(key="nav").set_value(name).run()
    return at


def run(text, xlmr=False, setup=None):
    at = page(DEMO)
    if at.toggle:
        at.toggle(key="use_xlmr").set_value(xlmr)
    at.text_area(key="txt").set_value(text)
    if setup:
        setup(at)
    [b for b in at.button if b.label == "Analyze complaint"][0].click().run()
    return at


def md(at):
    return " ".join(m.value for m in at.markdown if "<style>" not in m.value)


def alert(at):
    return '<div class="mt-alert"' in md(at)


def calm(at):
    return "No configured emergency keyword" in md(at)


def bigs(at):
    return [re.search(r"mt-big'>(.*?)</div>", m.value).group(1) for m in at.markdown if "mt-big'>" in m.value]


def test_no_exceptions_and_core_sections_on_load():
    at = AppTest.from_file("prototype/app.py", default_timeout=300).run()
    assert not at.exception
    text = md(at)
    assert "MediTriageAI Research Workbench" in text and "trained ML model" in text or "word TF-IDF" in text
    assert any("Four systems" in h.value for h in at.subheader)
    assert any("not a medical device" in c.value for c in at.sidebar.caption)


@pytest.mark.parametrize("t", ["I have had a headache and fever since yesterday morning", "Mera bhut dard ho raha hai aur bukhar bhi hai",
                               "मुझे दो दिन से बुखार और सिरदर्द है"])
def test_valid_languages_give_model_card_and_explanation(t):
    at = run(t)
    assert not at.exception and not alert(at)
    assert calm(at) and "does <b>not</b> mean the situation is safe" in md(at)   # no keyword never reassures
    assert any("Plain-language" in s.value for s in at.subheader)
    assert any(c.value.startswith("Mode: template (deterministic, offline") for c in at.caption)
    assert "Original input" in md(at) and "uncalibrated" in " ".join(c.value for c in at.caption)


@pytest.mark.parametrize("t", ["my father is not breathing and his lips are blue", "I have chest pain and short of breath since morning",
                               "मेरे पिताजी को सीने में दर्द है और पसीना आ रहा है"])
def test_red_flag_alert_and_emergency_guidance(t):
    at = run(t)
    assert alert(at) and not calm(at) and "112" in md(at)


def test_alert_is_independent_of_model_output(monkeypatch):
    fake = {"urgency": {"probs": {"U5": 0.9, "U4": 0.1}, "top": "U5", "top_p": 0.9, "abstained": False},
            "specialist": {"probs": {"x": 1.0}, "top": "x", "top_p": 1.0, "abstained": False}}
    monkeypatch.setattr(hx_demo.HXBaseline, "predict", lambda self, text: fake)
    at = run("my father is not breathing and his lips are blue")
    assert alert(at)
    assert "U5" in " ".join(bigs(at))
    assert any("under-triage" in w.value for w in at.warning)     # model/safety disagreement is stated, warning not removed


def test_insufficient_blank_and_invalid_inputs():
    at = run("dard")
    assert not at.exception and "Not enough information" in bigs(at)
    for t, msg in (("", "Please enter a complaint."), ("12345 !!!", "letters"), ("fever " * 100, "too long")):
        at = run(t)
        assert not at.exception and any(msg in w.value for w in at.warning), t
        assert not bigs(at) and not alert(at) and not calm(at)


def test_ambiguous_complaint_handled():
    at = run("Tabiyat theek nahi lag rahi")
    assert not at.exception and bigs(at)


def test_xlmr_unavailable_is_reported_not_simulated(monkeypatch):
    monkeypatch.setattr(xlmr_urgency, "CKPT", xlmr_urgency.RUN / "does_not_exist.pt")
    at = run("I have had a headache and fever since yesterday morning")
    assert not at.exception
    assert "Unavailable" in bigs(at)
    assert not at.toggle                      # no switch offered when weights are absent
    assert "not available" in md(at).lower()


@pytest.mark.skipif(not xlmr_urgency.status()["available"], reason="trained XLM-R weights not on this computer")
def test_xlmr_runs_when_weights_present_and_matches_label_set():
    at = run("I have had a headache and fever since yesterday morning", xlmr=True)
    assert not at.exception
    assert bigs(at)[-1] in {"U1 (most urgent)", "U2", "U3", "U4", "U5 (least urgent)", "Insufficient information",
                            "Out of scope (not a clinical complaint)"}


def test_no_external_call_without_consent_and_fallback_on_failure(monkeypatch):
    calls = []
    monkeypatch.setenv("MEDITRIAGE_AI_API_KEY", "dummy-not-a-real-key")
    monkeypatch.setattr(RE, "_call_provider", lambda text, lang, timeout=20: calls.append(text) or "A person has had a headache and fever.")

    at = run("I have had a headache and fever since yesterday morning")
    assert not at.exception and not calls                      # key set, nothing ticked -> no request
    # open the optional step: tick the restatement box but NOT the consent box -> still no request
    at.checkbox[0].set_value(True).run()
    assert not calls
    # consent given -> exactly one call
    at.checkbox[1].set_value(True).run()
    assert len(calls) == 1 and any("llm-assisted" in c.value for c in at.caption)
    # provider failure -> deterministic fallback with a message
    def boom(text, lang, timeout=20):
        raise RuntimeError("network down")
    monkeypatch.setattr(RE, "_call_provider", boom)
    at.checkbox[1].set_value(False).run(); at.checkbox[1].set_value(True).run()
    assert not at.exception and any("template (deterministic" in c.value for c in at.caption)
    assert any("unavailable" in w.value for w in at.warning)


def test_explanation_does_not_change_estimates_or_alert():
    at = run("मेरे पिताजी को सीने में दर्द है और पसीना आ रहा है")
    before = (bigs(at), alert(at))
    for lang in RE.LANGS:
        [r for r in at.radio if r.label == "Explanation language"][0].set_value(lang).run()
        assert (bigs(at), alert(at)) == before


# ----------------------------------------------------------------------------------------- workbench sections
@pytest.mark.parametrize("name", ["A. Overview", "B. Dataset explorer", "C. Baseline experiments", "D. XLM-R experiment lab", "E. Embedding laboratory",
                                  "F. Architecture and pipeline", "G. Live research demo", "H. Error analysis and safety", "I. Evidence library"])
def test_every_section_renders_without_exception(name):
    at = page(name)
    assert not at.exception and not at.error


def test_dataset_loading_matches_split_counts():
    from prototype.workbench import data as D
    s = D.dataset_summary(D.dataset_docs())
    assert s["total"] == 4892 and s["families"] == 86
    assert {k: v["documents"] for k, v in s["parts"].items()} == {"train": 2532, "dev": 956, "eval": 1404}
    at = page("B. Dataset explorer")
    assert "4,892" in md(at) and "synthetic and AI-authored" in " ".join(i.value for i in at.info)


def test_metric_loading_and_baseline_charts():
    from prototype.workbench import data as D
    r = D.baseline_results()["results"]
    assert r["urg/tfidf_word/dev"]["macro_f1_present_classes"] == 0.489 and r["urg/tfidf_word/eval"]["macro_f1_present_classes"] == 0.537
    at = page("C. Baseline experiments")
    assert len(at.selectbox(key="bl_model").options) == 4
    at.selectbox(key="bl_model").set_value("tfidf_char").run()
    assert not at.exception and "0.572" in md(at)                  # char TF-IDF eval macro-F1 from results.json


def test_xlmr_evidence_shown_from_files_and_never_invents_curves():
    at = page("D. XLM-R experiment lab")
    text = md(at) + " ".join(c.value for c in at.caption)
    assert "three" in text and "no training curve is drawn" in text
    tables = [t.value.to_string() if hasattr(t.value, "to_string") else str(t.value) for t in at.table]
    joined = " ".join(tables)
    assert "0.625" in joined and "0.525" in joined and "0.508 to 0.706" in joined


def test_missing_artifacts_are_reported_not_invented(monkeypatch):
    from prototype.workbench import data as D
    monkeypatch.setattr(D, "ROOT", D.ROOT / "no_such_dir")
    assert D.dataset_docs() is None and D.baseline_results() is None and D.embedding_report() is None and D.embedding_vectors() is None
    assert all(v is None for v in D.xlmr_run().values())


def test_checkpoint_status_when_absent(monkeypatch):
    monkeypatch.setattr(xlmr_urgency, "CKPT", xlmr_urgency.RUN / "does_not_exist.pt")
    at = page("D. XLM-R experiment lab")
    assert not at.exception and any("not on this computer" in i.value for i in at.info)
    at = page("F. Architecture and pipeline")
    assert any("no shapes are shown" in i.value for i in at.info)


def test_embedding_report_and_token_inspection_use_real_rows():
    from prototype.workbench import data as D
    rep, vec = D.embedding_report(), D.embedding_vectors()
    assert rep["n_added_tokens"] == 39 and rep["vocab_size_after_injection"] - rep["base_vocab_size"] == 39
    assert vec["vectors"].shape[1] == 768 and vec["meta"]["global_step"] == 0
    at = page("E. Embedding laboratory")
    at.selectbox(key="emb_tok").set_value("kaal").run()
    assert not at.exception and "Cosine similarity to anchor row `kal`: **1.0000**" in md(at)


def test_error_analysis_shows_measured_under_triage():
    at = page("H. Error analysis and safety")
    t = md(at)
    assert "Measured under-triage: 35.7%" in t and "No keyword match never means safe" in t
    at.radio(key="ea_model").set_value("xlmr_base_finetuned").run()
    assert "Measured under-triage: 30.0%" in md(at)


def test_evidence_library_lists_real_files_and_flags_missing():
    from prototype.workbench import inventory as INV
    rows = {r["path"]: r for r in INV.inventory()}
    assert rows["data/meditriageai_hx/pilot_v1_2_style_balanced.jsonl"]["available"]
    assert not rows["results/xlm_roberta_large/checkpoint.pt"]["available"] or rows["results/xlm_roberta_large/checkpoint.pt"]["size_kb"] > 1000
    at = page("I. Evidence library")
    at.selectbox(key="ev_file").set_value("reports/final_submission/XLMR_LIMITATIONS.md").run()
    assert not at.exception


# ----------------------------------------------------------------------------------------- AI-assisted layer
def test_explainer_reads_real_model_coefficients():
    from prototype import ai_assist
    tf = hx_demo.HXBaseline()
    ex = ai_assist.explain_tfidf(tf.m["urgency"], "my father is not breathing and his lips are blue")
    assert ex["label"] in ai_assist.LABELS and ex["for"]
    assert ai_assist.explain_tfidf(tf.m["urgency"], "zzzz qqqq")["for"] == []


def test_second_opinion_needs_consent_validates_and_never_calms():
    from prototype import ai_assist as A
    calls = []
    fake = lambda t: calls.append(t) or '{"urgency": "U1", "reason": "says not breathing"}'
    assert A.second_opinion("x", False, call=fake)["ok"] is False and not calls          # no consent, no request
    assert A.second_opinion("x", True, call=fake)["urgency"] == "U1" and len(calls) == 1
    for bad in ("not json", '{"urgency": "U9", "reason": "x"}', '{"urgency": "U1"}', '{"urgency": "U1", "reason": "' + "w " * 60 + '"}'):
        assert A.second_opinion("x", True, call=lambda t, b=bad: b)["ok"] is False
    boom = lambda t: (_ for _ in ()).throw(RuntimeError("down"))
    assert A.second_opinion("x", True, call=boom) == {"ok": False, "error": "RuntimeError"}
    calm = {"ok": True, "urgency": "U5", "reason": "x"}
    assert A.cautious_reading(["U2"], [], calm)["label"] == "U2"                         # calmer opinion cannot lower
    assert A.cautious_reading(["U4"], [], {"ok": True, "urgency": "U1", "reason": "x"})["label"] == "U1"
    assert A.cautious_reading(["U5"], ["chest pain"], None) == {"label": "U1", "source": "safety screen"}


def test_demo_shows_explainer_and_hides_second_opinion_without_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    at = run("my father is not breathing and his lips are blue")
    assert not at.exception and any("AI-assisted explanation" in s.value for s in at.subheader)
    assert "Cautious reading: U1" in md(at) and not [c for c in at.checkbox if c.key == "so_consent"]


def test_demo_second_opinion_with_fake_provider(monkeypatch):
    from prototype import ai_assist as A
    monkeypatch.setenv("GEMINI_API_KEY", "dummy-not-a-real-key")
    calls = []
    monkeypatch.setattr(A, "_call_provider", lambda t, timeout=20: calls.append(t) or '{"urgency": "U1", "reason": "chest pain mentioned"}')
    at = run("mere pita ko seene me dard hai")
    assert not calls                                                                      # key set, no consent -> no request
    at.checkbox(key="so_consent").set_value(True).run()
    assert len(calls) == 1 and "External model says **U1**" in md(at) and "Cautious reading: U1" in md(at)
