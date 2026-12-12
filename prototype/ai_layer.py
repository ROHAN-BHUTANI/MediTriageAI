"""OPTIONAL AI-assist layer. Kept strictly separate from the ML model.

Rules enforced in code:
- never changes or replaces the ML prediction; it only returns an *annotation*
- never converts LLM text into a department/urgency label
- key only from env MEDITRIAGE_AI_API_KEY (never hardcoded); off unless the user ticks consent in the UI
- deterministic fallback (no network) is always available and invents no department/urgency mapping
"""
from __future__ import annotations

import json
import os
import urllib.request

from prototype.engine import normalise

PROMPT = ("You are a text-clarity assistant for a RESEARCH demo. Given a patient complaint (possibly Hinglish), "
          "(1) restate it in plain English, (2) list any ambiguities. Do NOT name a department, urgency level or diagnosis, "
          "do NOT give medical advice. If unsure say so. Reply in <=80 words.")


def deterministic_fallback(text: str, run: dict) -> dict:
    norm, changes = normalise(text)
    margin = sorted(run["probs_specialist"], reverse=True)
    return {
        "mode": "deterministic-fallback (no AI call)",
        "normalised_text": norm, "spelling_variants_mapped": changes,
        "custom_tokens_seen": [t for t, _ in run["custom_token_hits"]],
        "top1_minus_top2_prob_specialist": round(margin[0] - margin[1], 4),
        "specialist_entropy": round(run["entropy_specialist"], 3),
        "note": "Low margin/high entropy = the model is not confident; this is a statement about the model, not the patient.",
    }


def ai_available() -> bool:
    return bool(os.environ.get("MEDITRIAGE_AI_API_KEY"))


def ai_annotation(text: str, ml_pred: dict, timeout: int = 20) -> dict:
    """Returns {'ok':bool, 'text':str, 'disagreement': None}. Never a label. Any failure -> ok False (caller shows fallback)."""
    key = os.environ.get("MEDITRIAGE_AI_API_KEY")
    if not key:
        return {"ok": False, "error": "MEDITRIAGE_AI_API_KEY not set"}
    body = {"model": os.environ.get("MEDITRIAGE_AI_MODEL", "claude-haiku-5-5"), "max_tokens": 200,
            "system": PROMPT, "messages": [{"role": "user", "content": text[:1000]}]}
    req = urllib.request.Request("https://api.anthropic.com/v1/messages", data=json.dumps(body).encode(),
                                 headers={"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.load(r)
        return {"ok": True, "text": data["content"][0]["text"], "disagreement": None,
                "caveat": "LLM text is an unvalidated paraphrase, not a label and not a clinical opinion."}
    except Exception as e:  # network, auth, rate limit, schema: degrade, never crash
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}
