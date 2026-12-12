# -*- coding: utf-8 -*-
"""Input validation, language detection and a RULE-BASED red-flag screen for the research demo.
The red-flag screen is NOT machine learning, NOT clinically validated and NOT exhaustive. It exists only to show escalation messaging;
a negative result never means a situation is safe. Keywords were written for this demo (not taken from a validated instrument)."""
import re

MAX_CHARS = 500
MIN_WORDS = 3
EMERGENCY_NOTE = ("If this could be an emergency (trouble breathing, unconsciousness, seizure, chest pain, heavy bleeding, thoughts of self-harm), "
                  "contact local emergency services now (India: 112) or go to the nearest emergency department. This tool cannot assess you.")

# (label, regex) - English, Hindi (Devanagari), Romanized Hindi / Hinglish. Deliberately small and conservative to over-flag rather than under-flag.
RED_FLAGS = [
    ("breathing difficulty / not breathing", r"not breathing|can'?t breathe|cannot breathe|unable to breathe|struggling to breathe|short of breath|saans (nahin|nahi|band)|sans (nahi|nahin)|साँस (नहीं|बंद)|सांस (नहीं|बंद)|साँस लेने में (तकलीफ|दिक्कत)|सांस फूल|choking|अटक"),
    ("unconscious / unresponsive / fainted", r"unconscious|unresponsive|not responding|passed out|fainted|collapsed|behosh|बेहोश|होश नहीं|hosh nahi"),
    ("seizure / fits", r"seizure|convulsion|fitting|\bfits?\b|daura pad|दौरा पड़|मिर्गी|mirgi"),
    ("chest pain / pressure", r"chest (pain|pressure|tightness)|pain in (my |the )?chest|seene (mein|me) (dard|bhaaripan|bharipan)|सीने (में|मे) (दर्द|भारीपन)|छाती (में|मे) (दर्द|भारीपन)|chhati (mein|me) dard"),
    ("heavy bleeding / vomiting blood", r"heavy bleeding|bleeding (a lot|badly|heavily)|won'?t stop bleeding|vomit(ing|ed)? blood|blood vomit|khoon (ki ulti|ulti)|bahut khoon|बहुत खून|खून की उल्टी"),
    ("stroke-like signs", r"face (is )?droop|slurred|slurring|sudden weakness|one side (of the body )?(weak|numb)|चेहरा (लटक|टेढ़ा)|बोली (लड़खड़|साफ़ नहीं)|boli ladkhad"),
    ("self-harm / overdose / poisoning", r"suicid|kill myself|end my life|want to die|overdose|took (a lot of )?(sleeping )?(pills|tablets)|poison|pesticide|जान देना|आत्महत्या|keetnashak|कीटनाशक|zeher|ज़हर|जहर"),
    ("severe allergic swelling / snakebite / large burn", r"tongue (is )?swell|face (is )?swell|throat (is )?swell|snake ?bite|bitten by (a )?snake|saanp (ne )?kat|साँप (ने )?काट|burn(t|ed) (badly|over)|आग (लगने|में जल)"),
]


def detect_language(text: str) -> str:
    """Script-based heuristic only: 'hindi' (Devanagari-dominant), 'latin' (English / Romanized Hindi / Hinglish are NOT distinguished), 'mixed', 'unknown'."""
    dev = sum("ऀ" <= c <= "ॿ" for c in text)
    lat = sum(c.isascii() and c.isalpha() for c in text)
    if dev + lat == 0:
        return "unknown"
    if dev / (dev + lat) > 0.6:
        return "hindi"
    if dev / (dev + lat) < 0.05:
        return "latin"
    return "mixed"


def validate(text: str) -> tuple[bool, str]:
    t = (text or "").strip()
    if not t:
        return False, "Please enter a complaint."
    if len(t) > MAX_CHARS:
        return False, f"Complaint is too long ({len(t)} characters; limit {MAX_CHARS})."
    if not re.search(r"[A-Za-zऀ-ॿ]", t):
        return False, "Please enter text containing letters (English, Hindi, Romanized Hindi or Hinglish)."
    return True, ""


def too_short(text: str) -> bool:
    return len(text.split()) < MIN_WORDS


def red_flags(text: str) -> list[str]:
    tl = text.lower()
    return [name for name, pat in RED_FLAGS if re.search(pat, tl)]
