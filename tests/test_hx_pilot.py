# -*- coding: utf-8 -*-
"""Tests for the MediTriageAI-HX pilot generator/validator (synthetic data; not clinical validation)."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "hx"))
import generate_pilot as G  # noqa: E402
import lexicon as L  # noqa: E402

DATA = ROOT / "data" / "meditriageai_hx" / "pilot_v1.jsonl"


def test_lexicon_complete():
    for c in L.CONCEPTS:
        for k in ("en", "hi", "ro", "hg"):
            assert len(c[k]) >= 2 and all(t.strip() for t in c[k]), (c["id"], k)
        assert c["u"] in ("U1", "U2", "U3", "U4", "U5")
    assert len({c["id"] for c in L.CONCEPTS}) == len(L.CONCEPTS)


def test_label_rule_stated_information_only():
    c = {x["id"]: x for x in L.CONCEPTS}["headache_severe"]
    assert G.assign_label(c, "sudden") == ("U2", False, None)
    assert G.assign_label(c, "gradual") == ("U3", False, None)
    lvl, unc, alt = G.assign_label(c, None)  # unstated onset must NOT raise the level; it is recorded as uncertainty
    assert (lvl, unc, alt) == ("U3", True, "U2")


def test_pilot_invariants():
    R = [json.loads(l) for l in open(DATA, encoding="utf-8")]
    assert 300 <= len(R) <= 500
    fam_split = {}
    for r in R:
        assert r["synthetic"] is True
        assert r["quality"]["clinician_review"] is None
        assert r["provenance"]["review_status"] != "clinician_reviewed"
        assert set(r["variants"]) == {"english", "hindi", "romanized_hindi", "hinglish"}
        if r["labels"]["insufficient_information"] or r["labels"]["out_of_scope"]:
            assert r["labels"]["urgency"] is None
        fam_split.setdefault(r["concept_family"], set()).add(r["quality"]["split_group"])
    assert all(len(s) == 1 for s in fam_split.values())  # no family crosses partitions


def test_generation_is_deterministic(tmp_path, monkeypatch):
    before = DATA.read_bytes()
    monkeypatch.setattr(G, "OUT", tmp_path / "p.jsonl")
    G.main()
    assert (tmp_path / "p.jsonl").read_bytes() == before


def test_schema_json_valid():
    s = json.load(open(ROOT / "data" / "meditriageai_hx" / "schema.json", encoding="utf-8"))
    assert s["properties"]["synthetic"]["const"] is True


def test_pilot_validates_against_json_schema():
    jsonschema = pytest.importorskip("jsonschema")
    s = json.load(open(ROOT / "data" / "meditriageai_hx" / "schema.json", encoding="utf-8"))
    R = [json.loads(l) for l in open(DATA, encoding="utf-8")]
    assert not [r["scenario_id"] for r in R if list(jsonschema.Draft7Validator(s).iter_errors(r))]


# ---- Gate 4 (v1.1 revised pilot) ----
V0 = ROOT / "data" / "meditriageai_hx" / "pilot_v1.jsonl"
V1 = ROOT / "data" / "meditriageai_hx" / "pilot_v1_1_revised.jsonl"
HASHES = ROOT / "reports" / "dataset_rebuild" / "gate4" / "ORIGINAL_HASHES_BEFORE_GATE4.txt"


def _load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def test_original_pilot_files_unchanged():
    import hashlib
    for line in open(HASHES, encoding="utf-8"):
        digest, name = line.split()
        assert hashlib.sha256((ROOT / name.lstrip("*")).read_bytes()).hexdigest() == digest, name


def test_v1_1_preserves_ids_labels_splits():
    a, b = _load(V0), _load(V1)
    assert [r["scenario_id"] for r in a] == [r["scenario_id"] for r in b]
    for x, y in zip(a, b):
        assert x["labels"] == y["labels"]
        assert x["quality"]["split_group"] == y["quality"]["split_group"]
        assert x["concept_family"] == y["concept_family"]
        assert y["provenance"]["derived_from"]["scenario_id"] == x["scenario_id"]


def test_v1_1_no_clinician_review_and_extra_variants():
    for r in _load(V1):
        assert r["quality"]["clinician_review"] is None
        assert r["quality"]["researcher_review"]["clinician"] is False
        assert r["quality"]["linguistic_review"]["native_speaker_reviewed"] is False
        assert r["provenance"]["review_status"] != "clinician_reviewed"
        assert set(r["extra_variants"]) == {"english", "hindi", "romanized_hindi", "hinglish"}
        assert all(r["extra_variants"][l][0]["text"].strip() for l in r["extra_variants"])


def test_v1_1_schema_valid_and_ambiguous_spellings_removed():
    jsonschema = pytest.importorskip("jsonschema")
    s = json.load(open(ROOT / "data" / "meditriageai_hx" / "schema_v1_1.json", encoding="utf-8"))
    import re
    for r in _load(V1):
        assert not list(jsonschema.Draft7Validator(s).iter_errors(r)), r["scenario_id"]
        for l in ("romanized_hindi", "hinglish"):
            assert not re.search(r"\b(he|or)\b", r["variants"][l]["text"], re.I) or "he" not in {a["variant"] for a in r["variants"][l]["variation_metadata"]["spelling_variants_applied"]}


def test_v1_1_age_only_from_explicit_text():
    for r in _load(V1):
        if r["scenario"]["age_group"] != "unspecified":
            assert r["scenario"]["age_basis"] == "explicit_in_text"
