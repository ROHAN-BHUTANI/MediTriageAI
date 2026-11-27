"""Lexicon-based Hindi / Hinglish stress test for ED chief complaints.

HONEST SCOPE (state this in the paper):
* MIMIC-IV-ED is English-only. There is NO public Hindi/Hinglish ED triage corpus with
  ESI labels (verified by literature/dataset search, Nov 2026).
* We therefore create a *synthetic robustness benchmark*: the SAME patients and SAME
  gold ESI labels, with the chief complaint rendered into Hinglish (romanised) or
  Hindi (Devanagari) using a hand-written clinical lexicon. This measures how much a
  triage model degrades when the language changes, not real code-mixed patient speech.
* LEXICON_REVIEWED must be set True only after a native Hindi speaker reviews
  `LEXICON` (spelling, register, common alternatives). Until then, treat all
  multilingual numbers as preliminary.
"""
from __future__ import annotations

import re

import numpy as np

LEXICON_REVIEWED = False

# English abbreviation -> expanded (applied before translation)
ABBREV = {
    "abd": "abdominal", "cp": "chest pain", "sob": "shortness of breath", "n/v": "nausea vomiting",
    "n/v/d": "nausea vomiting diarrhea", "ha": "headache", "lbp": "low back pain", "si": "suicidal",
    "etoh": "alcohol", "ili": "fever cough", "s/p": "after", "l": "left", "r": "right",
    "lac": "laceration", "fx": "fracture", "bp": "bp",
}

# (hinglish, devanagari). Multi-word keys are matched first (longest match wins).
LEXICON: dict[str, tuple[str, str]] = {
    # phrases
    "chest pain": ("seene mein dard", "सीने में दर्द"),
    "abdominal pain": ("pet mein dard", "पेट में दर्द"),
    "back pain": ("peeth mein dard", "पीठ में दर्द"),
    "low back pain": ("kamar mein dard", "कमर में दर्द"),
    "shortness of breath": ("saans lene mein takleef", "सांस लेने में तकलीफ"),
    "sore throat": ("gale mein dard", "गले में दर्द"),
    "head injury": ("sir mein chot", "सिर में चोट"),
    "altered mental status": ("dimaagi halat kharab", "दिमागी हालत खराब"),
    "mental status": ("dimaagi halat", "दिमागी हालत"),
    "motor vehicle collision": ("gaadi ki takkar", "गाड़ी की टक्कर"),
    "vaginal bleeding": ("yoni se khoon", "योनि से खून"),
    "slurred speech": ("ladkhadati zubaan", "लड़खड़ाती ज़बान"),
    "allergic reaction": ("allergy ka reaction", "एलर्जी की प्रतिक्रिया"),
    "suicidal ideation": ("khudkushi ke vichaar", "खुदकुशी के विचार"),
    "high blood pressure": ("high bp", "उच्च रक्तचाप"),
    "dog bite": ("kutte ne kaata", "कुत्ते ने काटा"),
    "nausea vomiting": ("ji machlana aur ulti", "जी मचलना और उल्टी"),
    "fever cough": ("bukhar aur khansi", "बुखार और खांसी"),
    "after fall": ("girne ke baad", "गिरने के बाद"),
    # single words
    "pain": ("dard", "दर्द"), "chest": ("seena", "सीना"), "abdominal": ("pet", "पेट"),
    "stomach": ("pet", "पेट"), "back": ("peeth", "पीठ"), "headache": ("sir dard", "सिर दर्द"),
    "head": ("sir", "सिर"), "fever": ("bukhar", "बुखार"), "cough": ("khansi", "खांसी"),
    "dyspnea": ("saans ki takleef", "सांस की तकलीफ"), "vomiting": ("ulti", "उल्टी"),
    "nausea": ("ji machlana", "जी मचलना"), "diarrhea": ("dast", "दस्त"),
    "dizziness": ("chakkar", "चक्कर"), "dizzy": ("chakkar", "चक्कर"),
    "lightheaded": ("sir ghoomna", "सिर घूमना"), "weakness": ("kamzori", "कमज़ोरी"),
    "swelling": ("sujan", "सूजन"), "injury": ("chot", "चोट"), "fall": ("girna", "गिरना"),
    "leg": ("taang", "टांग"), "arm": ("baanh", "बाँह"), "hand": ("haath", "हाथ"),
    "foot": ("pair", "पैर"), "knee": ("ghutna", "घुटना"), "neck": ("gardan", "गर्दन"),
    "throat": ("gala", "गला"), "eye": ("aankh", "आँख"), "ear": ("kaan", "कान"),
    "shoulder": ("kandha", "कंधा"), "hip": ("kulha", "कूल्हा"), "wrist": ("kalai", "कलाई"),
    "finger": ("ungli", "उंगली"), "ankle": ("takhna", "टखना"), "rib": ("pasli", "पसली"),
    "rash": ("daane", "दाने"), "bleeding": ("khoon behna", "खून बहना"),
    "blood": ("khoon", "खून"), "seizure": ("daura", "दौरा"), "syncope": ("behoshi", "बेहोशी"),
    "confusion": ("uljhan", "उलझन"), "palpitations": ("dhadkan tez", "धड़कन तेज़"),
    "anxiety": ("ghabrahat", "घबराहट"), "depression": ("udaasi", "उदासी"),
    "wound": ("ghaav", "घाव"), "laceration": ("kata hua ghaav", "कटा हुआ घाव"),
    "fracture": ("haddi tootna", "हड्डी टूटना"), "burn": ("jalna", "जलना"),
    "pregnant": ("garbhavati", "गर्भवती"), "numbness": ("sunn hona", "सुन्न होना"),
    "urinary": ("peshab", "पेशाब"), "dysuria": ("peshab mein jalan", "पेशाब में जलन"),
    "hematuria": ("peshab mein khoon", "पेशाब में खून"), "constipation": ("kabz", "कब्ज़"),
    "fatigue": ("thakaan", "थकान"), "jaundice": ("peelia", "पीलिया"), "asthma": ("dama", "दमा"),
    "overdose": ("zyada dawa", "ज़्यादा दवा"), "infection": ("sankraman", "संक्रमण"),
    "unresponsive": ("behosh", "बेहोश"), "chills": ("thand lagna", "ठंड लगना"),
    "assault": ("hamla", "हमला"), "alcohol": ("sharab", "शराब"), "rectal": ("gudaa", "गुदा"),
    "eval": ("jaanch", "जांच"), "weak": ("kamzor", "कमज़ोर"), "swollen": ("soojha hua", "सूजा हुआ"),
    "left": ("baayein", "बाएं"), "right": ("daayein", "दाएं"), "lower": ("neeche", "नीचे"),
    "upper": ("upar", "ऊपर"), "facial": ("chehre", "चेहरे"), "flank": ("kokh", "कोख"),
    "epigastric": ("pet ke upar", "पेट के ऊपर"), "suicidal": ("khudkushi", "खुदकुशी"),
    "hypertension": ("high bp", "उच्च रक्तचाप"), "hypotension": ("low bp", "निम्न रक्तचाप"),
    "tachycardia": ("tez dhadkan", "तेज़ धड़कन"), "bradycardia": ("dheemi dhadkan", "धीमी धड़कन"),
    "after": ("ke baad", "के बाद"), "transfer": ("transfer", "ट्रांसफर"),
}

_TOKEN = re.compile(r"[a-z0-9/]+|[^a-z0-9/\s]+", re.I)
_KEYS_BY_LEN = sorted(LEXICON, key=lambda k: (-len(k.split()), -len(k)))


def _expand(text: str) -> list[str]:
    toks = _TOKEN.findall(text.lower())
    out: list[str] = []
    for t in toks:
        out.extend(ABBREV.get(t, t).split())
    return out


def render(text: str, script: str = "hinglish", p: float = 1.0, rng: np.random.Generator | None = None,
           allow: "set[str] | None" = None) -> str:
    """Render an English chief complaint into Hinglish ('hinglish'), Hindi ('hindi').

    p < 1 gives code-mixed output: each lexicon hit is translated with probability p.
    Unknown tokens (names, rare terms) are left in English - exactly what a real
    code-mixed utterance does.
    """
    assert script in ("hinglish", "hindi")
    idx = 0 if script == "hinglish" else 1
    rng = rng or np.random.default_rng(0)
    toks = _expand(text)
    out: list[str] = []
    i = 0
    while i < len(toks):
        hit = None
        for key in _KEYS_BY_LEN:
            if allow is not None and key not in allow:
                continue
            parts = key.split()
            if toks[i : i + len(parts)] == parts:
                hit = (key, len(parts))
                break
        if hit and (p >= 1.0 or rng.random() < p):
            out.append(LEXICON[hit[0]][idx])
            i += hit[1]
        else:
            out.append(toks[i])
            i += 1
    return " ".join(out)


def coverage(texts, script: str = "hinglish") -> dict:
    """Aggregate lexicon coverage: share of complaints fully / partially / not translated."""
    full = part = none = 0
    for t in texts:
        r = render(t, script).split()
        e = _expand(t)
        changed = sum(1 for a, b in zip(r, e) if a != b) if len(r) == len(e) else None
        if r == e:
            none += 1
        elif changed is not None and changed == len(e):
            full += 1
        else:
            part += 1
    n = full + part + none
    return {"fully_changed": full / n, "partially_changed": part / n, "unchanged": none / n, "n": n}


def render_series(series, script: str, p: float = 1.0, seed: int = 0, allow=None):
    rng = np.random.default_rng(seed)
    return [render(t, script, p, rng, allow) for t in series]


def split_keys(frac_heldout: float = 0.3, seed: int = 7):
    """Deterministic split of lexicon keys -> (train_keys, heldout_keys).

    Train-time augmentation uses only `train_keys`; the `heldout_keys` test whether a model
    generalises to Hindi/Hinglish words it never saw translated (the honest robustness test).
    """
    keys = sorted(LEXICON)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(keys))
    cut = int(len(keys) * frac_heldout)
    held = {keys[i] for i in perm[:cut]}
    return set(keys) - held, held
