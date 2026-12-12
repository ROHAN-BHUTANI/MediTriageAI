# -*- coding: utf-8 -*-
"""Tests for the final-submission prototype additions: validation, red-flag screen, HX baseline demo mode. Synthetic data only."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from prototype import hx_demo, safety  # noqa: E402


def test_validation():
    assert safety.validate("")[0] is False
    assert safety.validate("   ")[0] is False
    assert safety.validate("12345 !!!")[0] is False
    assert safety.validate("a" * (safety.MAX_CHARS + 1))[0] is False
    assert safety.validate("mujhe bukhar hai")[0] is True
    assert safety.validate("मुझे बुखार है")[0] is True


def test_language_detection_is_script_only():
    assert safety.detect_language("मुझे बुखार है") == "hindi"
    assert safety.detect_language("I have fever") == "latin"
    assert safety.detect_language("mujhe bukhar hai") == "latin"  # Romanized Hindi is NOT distinguished from English
    assert safety.detect_language("!!!") == "unknown"


@pytest.mark.parametrize("t", ["my father is not breathing", "mujhe saans nahi aa rahi", "सीने में दर्द है", "he vomited blood", "I want to die"])
def test_red_flags_fire(t):
    assert safety.red_flags(t)


def test_red_flags_quiet_on_mild():
    assert not safety.red_flags("I have had a mild cough for a week")


def test_too_short_is_insufficient():
    assert safety.too_short("dard") and not safety.too_short("mujhe bahut dard hai")


@pytest.mark.skipif(not hx_demo.available(), reason="run scripts/hx/exp_baselines_s2.py first")
def test_baseline_outputs_are_probabilities_and_labelled():
    B = hx_demo.HXBaseline()
    assert "synthetic" in B.trained_on and "train families only" in B.trained_on
    r = B.predict("My father has a mild cough for a week")
    for k in ("urgency", "specialist"):
        assert abs(sum(r[k]["probs"].values()) - 1) < 1e-6
        assert isinstance(r[k]["abstained"], bool)
    assert set(r["urgency"]["probs"]) == {"U1", "U2", "U3", "U4", "U5", "INSUFF", "OOS"}
