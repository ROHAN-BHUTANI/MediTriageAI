"""AI-assisted layer for the live demo: an offline explainer and an optional second opinion.

Two parts, kept separate from the trained models and from the red-flag screen:

1. explain_tfidf(): always available, no network. Shows which words and word pairs pushed the TF-IDF
   model towards (or away from) its predicted class. This is a direct read of the model's own
   coefficients (tf-idf weight x logistic-regression coefficient), not a generated story.

2. second_opinion(): optional, needs GEMINI_API_KEY in the environment AND the user's consent in the UI.
   The external model is asked for one urgency label and one short reason. The answer is validated; anything
   that does not parse is thrown away. It is a second opinion shown beside the models. It is never used to
   lower a warning: cautious_reading() can only move towards MORE urgent.

Not clinically validated. The live Gemini call was run once on 13 Dec 2026 with a synthetic sentence and returned an answer (reported by the author); it has not been evaluated for accuracy, and automated tests use a fake provider.
Only synthetic text should ever be sent.
"""
from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request

URG = ["U1", "U2", "U3", "U4", "U5"]
LABELS = URG + ["INSUFF", "OOS"]
DEFAULT_MODEL = "gemini-3.5-flash-lite"  # named by the API itself when gemini-2.5-flash was refused (13 Dec 2026); override with MEDITRIAGE_GEMINI_MODEL
ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

PROMPT = (
    "You help a RESEARCH demo that sorts short symptom complaints by urgency. Scale: U1 most urgent (immediate danger), "
    "U2 urgent, U3 moderate, U4 minor, U5 least urgent. Also INSUFF (too little information to judge) and OOS "
    "(not a health complaint). The complaint may be English, Hindi, Romanized Hindi or Hinglish. "
    "Use only what the complaint says. Do not diagnose and do not give treatment advice. "
    'Reply with JSON only: {"urgency": "<one label>", "reason": "<at most 30 words, quoting words from the complaint>"}.\n'
    "Complaint: "
)


def explain_tfidf(model: dict, text: str, label: str | None = None, k: int = 5) -> dict | None:
    """Top words/phrases for and against `label` (default: the predicted class). model = HXBaseline().m['urgency'] tuple."""
    vec, clf = model
    X = vec.transform([text])
    if X.nnz == 0:
        return {"label": label, "for": [], "against": [], "note": "No word of this text is in the model vocabulary, so there is nothing to explain."}
    classes = list(clf.classes_)
    if label is None:
        label = classes[int(clf.predict_proba(X)[0].argmax())]
    row = classes.index(label)
    names = vec.get_feature_names_out()
    coo = X.tocoo()
    contrib = sorted(((names[c], float(v) * float(clf.coef_[row][c])) for c, v in zip(coo.col, coo.data)), key=lambda r: -r[1])
    return {"label": label,
            "for": [(t, round(w, 3)) for t, w in contrib if w > 0][:k],
            "against": [(t, round(w, 3)) for t, w in reversed(contrib) if w < 0][:k],
            "note": "Score = tf-idf weight x model coefficient for this class. It shows what the model reacted to, not what is medically important."}


def explain_occlusion(predict, text: str, label: str | None = None, k: int = 5, max_words: int = 40) -> dict:
    """Occlusion explanation for any model: delete one word at a time and see how much the score of `label` (default: the predicted
    class) drops. predict(text) must return {'probs': {label: score}}. Offline; costs one model call per word. A word that lowers the
    score when deleted pushed the model TOWARDS the class; one that raises it pushed AWAY. It describes the model, not medicine."""
    words = text.split()
    if len(words) < 2:
        return {"label": label, "for": [], "against": [], "n_calls": 0, "note": "Too few words to explain."}
    if len(words) > max_words:
        return {"label": label, "for": [], "against": [], "n_calls": 0, "note": f"More than {max_words} words: explanation skipped to keep the demo fast."}
    base = predict(text)["probs"]
    if label is None:
        label = max(base, key=base.get)
    effects = []
    for i, w in enumerate(words):
        rest = " ".join(words[:i] + words[i + 1:])
        effects.append((w, round(base[label] - predict(rest)["probs"][label], 3)))
    return {"label": label, "base_score": round(base[label], 3),
            "for": sorted([e for e in effects if e[1] > 0], key=lambda e: -e[1])[:k],
            "against": sorted([e for e in effects if e[1] < 0], key=lambda e: e[1])[:k],
            "n_calls": len(words) + 1,
            "note": "Value = how much the score of this class falls when the word is deleted (occlusion). It shows what the model reacted to, not what is medically important."}


def provider_available() -> bool:
    return bool(os.environ.get("GEMINI_API_KEY"))


def _call_provider(text: str, timeout: int = 20) -> str:
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("GEMINI_API_KEY is not set")
    model = os.environ.get("MEDITRIAGE_GEMINI_MODEL", DEFAULT_MODEL)
    body = {"contents": [{"parts": [{"text": PROMPT + text}]}],
            "generationConfig": {"temperature": 0, "maxOutputTokens": 150, "responseMimeType": "application/json"}}
    req = urllib.request.Request(ENDPOINT.format(model=model), data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "x-goog-api-key": key})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.load(r)
    return data["candidates"][0]["content"]["parts"][0]["text"]


def parse_opinion(raw: str) -> dict | None:
    """Strict validation. Returns {'urgency','reason'} or None."""
    try:
        m = re.search(r"\{.*\}", raw, re.S)
        obj = json.loads(m.group(0)) if m else None
    except (ValueError, AttributeError):
        return None
    if not isinstance(obj, dict) or obj.get("urgency") not in LABELS or not isinstance(obj.get("reason"), str):
        return None
    reason = obj["reason"].strip()
    if not reason or len(reason.split()) > 45:
        return None
    return {"urgency": obj["urgency"], "reason": reason}


def second_opinion(text: str, consent: bool, call=None) -> dict:
    """Returns {'ok': bool, 'urgency', 'reason', 'error'}. No request is made without a key and consent."""
    if not consent:
        return {"ok": False, "error": "no consent"}
    call = call or _call_provider
    try:
        op = parse_opinion(call(text))
    except urllib.error.HTTPError as ex:  # show Google's status and message (never the key) so a wrong model name, quota or key problem is visible
        try:
            msg = json.load(ex)["error"]["message"][:200]
        except Exception:
            msg = ""
        return {"ok": False, "error": f"HTTPError {ex.code}" + (f": {msg}" if msg else "")}
    except Exception as ex:  # network, malformed response: fall back to nothing, never guess
        return {"ok": False, "error": f"{type(ex).__name__}"}
    if op is None:
        return {"ok": False, "error": "the external answer was not a valid label and was discarded"}
    return {"ok": True, **op}


def cautious_reading(model_labels: list[str], flags: list[str], opinion: dict | None) -> dict:
    """Most urgent view among the models, the red-flag screen and the optional second opinion.
    Only escalates; a calmer opinion never lowers anything. Not validated."""
    cands = {}
    for lab in model_labels:
        if lab in URG:
            cands[lab] = "model estimate"
    if opinion and opinion.get("ok") and opinion["urgency"] in URG:
        cands.setdefault(opinion["urgency"], "second opinion")
    if flags:
        cands["U1"] = "safety screen"
    if not cands:
        return {"label": None, "source": None}
    top = min(cands, key=URG.index)
    return {"label": top, "source": cands[top]}
