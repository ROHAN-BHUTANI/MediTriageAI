# -*- coding: utf-8 -*-
"""Tests for the AI-assisted Response Explanation layer. No network, no API key and no real LLM are used (provider calls are faked)."""
import copy
import sys
import urllib.error
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from prototype import hx_demo, safety  # noqa: E402
from prototype import response_enhancer as RE  # noqa: E402

pytestmark = pytest.mark.skipif(not hx_demo.available(), reason="baseline artifact missing (python scripts/hx/exp_baselines_s2.py)")


def ctx_for(text):
    ok, why = safety.validate(text)
    if not ok:
        return RE.build_context(text, safety.detect_language(text), [], None, False, why)
    B = None if safety.too_short(text) else hx_demo.HXBaseline().predict(text)
    return RE.build_context(text, safety.detect_language(text), safety.red_flags(text), B)


def alltext(res):
    return " ".join(" ".join(s) for s in res["sections"])


@pytest.fixture(autouse=True)
def no_key(monkeypatch):
    monkeypatch.delenv("MEDITRIAGE_AI_API_KEY", raising=False)


def check_unchanged(text, res, c0):
    """Classifier output, flags and emergency note are identical before and after enhancement."""
    assert res["locked"]["urgency_label"] == c0["urgency_label"] and res["locked"]["flags"] == c0["flags"]
    assert RE.invariants_hold(c0, res)
    before = hx_demo.HXBaseline().predict(text)["urgency"] if c0["valid"] and not c0["too_short"] else None
    assert (before["top"] if before else None) == c0["urgency_label"]


def test_1_english_ordinary():
    t = "I have had a headache and fever since yesterday morning"; c = ctx_for(t); c0 = copy.deepcopy(c)
    r = RE.enhance(c, "en"); assert c == c0 and r["mode"] == RE.MODE_TEMPLATE and r["llm_error"] is None
    assert len(r["sections"]) == 5 and "not a diagnosis" in alltext(r) and "not a calibrated probability" in alltext(r) or "abstains" in alltext(r) or "Insufficient" in alltext(r)
    check_unchanged(t, r, c0)


def test_2_hinglish():
    t = "Mera bhut dard ho raha hai aur bukhar bhi hai"; c = ctx_for(t); r = RE.enhance(c, "hinglish")
    assert "Safety warning" in r["headings"][3] and "validated nahi" in alltext(r) and "diagnosis nahi" in alltext(r); check_unchanged(t, r, c)


def test_3_hindi():
    t = "मुझे दो दिन से बुखार और सिर दर्द है"; c = ctx_for(t); assert RE.default_language(c["detected"]) == "hi"
    r = RE.enhance(c, "hi"); assert "सुरक्षा चेतावनी" in r["headings"][3] and "निदान" in alltext(r); check_unchanged(t, r, c)


@pytest.mark.parametrize("t,lang", [("my father is not breathing", "en"), ("mujhe saans nahi aa rahi", "hinglish"), ("सीने में दर्द है और पसीना आ रहा है", "hi")])
def test_4_emergency(t, lang):
    c = ctx_for(t); assert c["flags"]; r = RE.enhance(c, lang)
    assert RE.NOTE[lang] in alltext(r) and all(f in alltext(r) for f in c["flags"]); check_unchanged(t, r, c)


def test_5_redflag_model_disagreement():
    t = "I have severe chest pain and sweating"; c = ctx_for(t)
    assert c["flags"] and (c["abstained"] or c["urgency_label"] not in ("U1", "U2"))  # known under-triage example for this baseline
    r = RE.enhance(c, "en"); s = alltext(r)
    assert "Follow the emergency warning, not the model estimate" in s and "chest pain / pressure" in s and RE.NOTE["en"] in s
    check_unchanged(t, r, c)


def test_6_insufficient_input():
    t = "dard hai"; c = ctx_for(t); assert c["too_short"]
    r = RE.enhance(c, "en"); s = alltext(r); assert "Insufficient information" in s and "estimate is U" not in s and RE.URG_EN["U1"] not in s
    assert RE.invariants_hold(c, r)
    for lang in ("hi", "hinglish"):
        assert RE.invariants_hold(c, RE.enhance(c, lang))


@pytest.mark.parametrize("t", ["", "   ", "12345 !!!", "a" * 600])
def test_7_invalid_input(t):
    c = ctx_for(t); assert not c["valid"] and c["urgency_label"] is None
    r = RE.enhance(c, "en", use_llm=True, consent=True, llm_call=lambda *a: "should never be called")
    assert "not accepted" in alltext(r) and r["mode"] == RE.MODE_TEMPLATE and RE.invariants_hold(c, r)


def test_8_ai_service_unavailable(monkeypatch):
    monkeypatch.setenv("MEDITRIAGE_AI_API_KEY", "fake-test-key")
    def boom(*a, **k): raise urllib.error.URLError("offline")
    monkeypatch.setattr(RE.urllib.request, "urlopen", boom)
    t = "my father is not breathing"; c = ctx_for(t); base = RE.enhance(c, "en")
    r = RE.enhance(c, "en", use_llm=True, consent=True)
    assert r["mode"] == RE.MODE_TEMPLATE and "unavailable" in r["llm_error"] and r["sections"] == base["sections"] and RE.invariants_hold(c, r)


def test_9_missing_api_key():
    t = "I have had a headache and fever since yesterday morning"; c = ctx_for(t)
    assert not RE.llm_available()
    r = RE.enhance(c, "en", use_llm=True, consent=True)
    assert r["mode"] == RE.MODE_TEMPLATE and "no API key" in r["llm_error"] and RE.invariants_hold(c, r)


def test_10_generation_failure(monkeypatch):
    t = "my father is not breathing"; c = ctx_for(t)
    monkeypatch.setattr(RE, "deterministic_response", lambda *a, **k: (_ for _ in ()).throw(ValueError("boom")))
    r = RE.enhance(c, "en"); s = alltext(r)
    assert "generation failed" in r["llm_error"] and RE.NOTE["en"] in s and "breathing difficulty / not breathing" in s and RE.invariants_hold(c, r)


def test_llm_consent_required():
    c = ctx_for("I have had a headache and fever since yesterday morning"); called = []
    RE.enhance(c, "en", use_llm=True, consent=False, llm_call=lambda *a: called.append(1) or "x"); assert not called


def test_llm_good_restatement_is_added_but_locked_parts_unchanged():
    t = "I have had a headache and fever since yesterday morning"; c = ctx_for(t); c0 = copy.deepcopy(c)
    r = RE.enhance(c, "en", use_llm=True, consent=True, llm_call=lambda *a: "You have had a headache and a fever since yesterday morning.")
    assert r["mode"] == RE.MODE_LLM and "unverified" in alltext(r) and c == c0 and RE.invariants_hold(c, r)
    assert r["sections"][1:] == RE.deterministic_response(c, "en")["sections"][1:]  # sections 2-5 never touched by the LLM


@pytest.mark.parametrize("bad", ["This looks like a heart attack, take aspirin 500 mg", "It is U5, nothing to worry about", "Probably an infection; see a doctor in 3 days",
                                 "", "x" * 400, "यह गंभीर नहीं है"])
def test_llm_unsafe_output_rejected(bad):
    t = "I have had a headache and fever since yesterday morning"; c = ctx_for(t); base = RE.enhance(c, "en")
    r = RE.enhance(c, "en", use_llm=True, consent=True, llm_call=lambda *a: bad)
    assert r["mode"] == RE.MODE_TEMPLATE and "rejected" in r["llm_error"] and r["sections"] == base["sections"]


def test_no_key_literal_in_source():
    src = (ROOT / "prototype" / "response_enhancer.py").read_text(encoding="utf-8")
    assert "sk-" not in src and "MEDITRIAGE_AI_API_KEY" in src
