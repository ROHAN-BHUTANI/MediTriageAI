"""Tests for the research-demo prototype (real tokenizer + real checkpoint, CPU)."""
import os

import pytest

pytest.importorskip("transformers")
from prototype import ai_layer
from prototype.engine import CKPT, Engine, MAX_LEN, normalise

pytestmark = pytest.mark.skipif(not CKPT.exists(), reason="demo checkpoint not present")


@pytest.fixture(scope="module")
def eng():
    return Engine()


def test_tokenizer_and_embedding_dims(eng):
    i = eng.info()
    assert i["vocab_after"] == i["vocab_before"] + i["added_tokens"] == 250041
    assert i["embedding_matrix"] == [250041, 768]
    # pooler.dense is saved in the checkpoint but unused: the model pools [CLS] from last_hidden_state directly
    assert eng.load_report["missing"] == []
    assert all("pooler" in k for k in eng.load_report["unexpected"])


def test_both_heads_and_probabilities(eng):
    r = eng.run("Mera bhut dard ho raha hai")
    assert len(r["probs_specialist"]) == 13 and len(r["probs_severity"]) == 5
    assert abs(sum(r["probs_specialist"]) - 1) < 1e-4 and abs(sum(r["probs_severity"]) - 1) < 1e-4
    assert r["shapes"]["cls_vector"] == [1, 768]
    assert ("bhut", 250014) in r["custom_token_hits"]


def test_batch_of_inputs_consistent(eng):
    a = [eng.run(t)["pred_specialist"] for t in ("fever", "pet dard", "chest pain")]
    assert all(x in eng.spec for x in a)
    assert eng.run("fever")["probs_specialist"] == eng.run("fever")["probs_specialist"]  # deterministic (eval mode)


def test_empty_long_and_non_english(eng):
    assert eng.run("")["seq_len"] == 2  # <s></s>
    long = eng.run("dard " * 500)
    assert long["seq_len"] == MAX_LEN and long["truncated"]
    assert eng.run("मुझे सीने में दर्द है")["seq_len"] > 2


def test_normalise_maps_variants():
    t, ch = normalise("meraa bhut dard")
    assert "bahut" in t and ("bhut", "bahut") in ch


def test_ai_layer_missing_key_and_failure(monkeypatch, eng):
    monkeypatch.delenv("MEDITRIAGE_AI_API_KEY", raising=False)
    assert not ai_layer.ai_available()
    assert ai_layer.ai_annotation("x", {})["ok"] is False
    monkeypatch.setenv("MEDITRIAGE_AI_API_KEY", "invalid")
    monkeypatch.setattr(ai_layer.urllib.request, "urlopen", lambda *a, **k: (_ for _ in ()).throw(OSError("offline")))
    r = ai_layer.ai_annotation("x", {})
    assert r["ok"] is False and "offline" in r["error"]
    fb = ai_layer.deterministic_fallback("meraa bhut dard", eng.run("meraa bhut dard"))
    assert "department" not in str(fb).lower().replace("specialist", "")  # fallback names no department/urgency
