# -*- coding: utf-8 -*-
"""Gate 4B tests: v1.2 additive-only, S2 split leakage, exposure marking, no clinician/native claims. Synthetic data; not clinical validation."""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data" / "meditriageai_hx"


def _load(n):
    return [json.loads(l) for l in open(D / n, encoding="utf-8") if l.strip()]


def test_v1_2_is_additive_over_v1_1():
    a, b = _load("pilot_v1_1_revised.jsonl"), _load("pilot_v1_2_style_balanced.jsonl")
    assert [r["scenario_id"] for r in a] == [r["scenario_id"] for r in b]
    for x, y in zip(a, b):
        for k in ("concept_family", "labels", "scenario", "variants", "extra_variants"):
            assert x[k] == y[k], (x["scenario_id"], k)
        assert x["quality"]["split_group"] == y["quality"]["split_group"]
        assert y["quality"]["clinician_review"] is None and y["quality"]["linguistic_review"]["native_speaker_reviewed"] is False
        assert set(y["style_variants"]) == {"english", "hindi", "romanized_hindi", "hinglish"}
        assert all(v[0]["text"].strip() for v in y["style_variants"].values())


def test_v1_1_source_hash_recorded_matches_file():
    log = json.load(open(D / "pilot_v1_2_changelog.json", encoding="utf-8"))
    assert log["source_sha256"] == hashlib.sha256((D / "pilot_v1_1_revised.jsonl").read_bytes()).hexdigest()
    assert log["output_sha256"] == hashlib.sha256((D / "pilot_v1_2_style_balanced.jsonl").read_bytes()).hexdigest()


def test_s2_families_partitioned_once_and_clusters_do_not_span():
    m = json.load(open(D / "splits_S2_family_map.json", encoding="utf-8"))
    fp = m["family_partition"]
    fams = {r["concept_family"] for r in _load("pilot_v1_2_style_balanced.jsonl")}
    assert set(fp) == fams and len(fp) == 86
    clusters = {}
    for n, v in fp.items():
        clusters.setdefault(v["cluster"], set()).add(v["s2"])
    assert all(len(p) == 1 for p in clusters.values())
    assert set(v["s2"] for v in fp.values()) == {"train", "dev", "eval"}


def test_s2_marks_everything_exposed_and_has_no_sealed_claim():
    m = json.load(open(D / "splits_S2_family_map.json", encoding="utf-8"))
    assert all(v["exposed"] is True for v in m["family_partition"].values())
    assert "untouched" not in json.dumps(m).lower().replace("never 'untouched'", "")


def test_s2_label_stays_with_family():
    m = json.load(open(D / "splits_S2_family_map.json", encoding="utf-8"))["family_partition"]
    for r in _load("pilot_v1_2_style_balanced.jsonl"):
        assert r["concept_family"] in m  # scenario inherits the partition of its family, so language variants and paraphrases never separate


def test_language_worksheet_native_columns_blank():
    rows = list(csv.DictReader(open(D / "pilot_v1_2_language_review_worksheet.csv", encoding="utf-8-sig")))
    assert len(rows) == 86 * 3 * 4
    assert all(r["native_reviewer_id"] == "" and r["automated_checks_are_validation"] == "NO" for r in rows)
