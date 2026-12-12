# -*- coding: utf-8 -*-
"""AI-assisted Response Explanation layer (communication only). RESEARCH DEMO, NOT A MEDICAL DEVICE.

What it is
- A presentation layer. It receives the OUTPUT of the existing system (validation, red-flag screen, TF-IDF baseline) and writes five
  clearly separated sections: understanding, urgency estimate, explanation, safety warning, uncertainty.
- Two modes, always labelled honestly in the result:
    "template"     deterministic, offline, rule-driven text in English / Hindi / Hinglish. This is NOT an LLM.
    "llm-assisted" the same deterministic text, plus one optional LLM-written plain-language restatement of the complaint (section 1 only).

Safety design (enforced in code, tested in tests/test_response_enhancer.py)
- The classifier label, the red-flag list and the emergency note are copied from the inputs into a LOCKED block before anything else runs.
  The LLM never sees them and never writes them; it can only add one restatement sentence, which is validated and discarded on any doubt.
- The LLM restatement is rejected if it contains digits not in the complaint, an urgency code, or any diagnosis / medicine / treatment / reassurance word.
- No key, no consent, no network, a provider error or a rejected output -> the deterministic response is returned unchanged.
- The estimate is reported with the raw model score and an explicit "not a calibrated probability" statement; no certainty is claimed.
Not validated by clinicians or native speakers; the Hindi and Hinglish templates were written for this demo.
"""
from __future__ import annotations

import json
import os
import re
import urllib.request

from prototype import safety

LANGS = ("en", "hi", "hinglish")
LANG_NAMES = {"en": "English", "hi": "Hindi (हिन्दी)", "hinglish": "Hinglish"}
MODE_TEMPLATE = "template (deterministic, offline; not an LLM)"
MODE_LLM = "llm-assisted (optional external model; section 1 restatement only)"

URG_EN = {"U1": "U1 (most urgent)", "U2": "U2", "U3": "U3", "U4": "U4", "U5": "U5 (least urgent)"}
FLAG_HI = {
    "breathing difficulty / not breathing": "सांस लेने में तकलीफ / सांस नहीं आना",
    "unconscious / unresponsive / fainted": "बेहोशी / प्रतिक्रिया न देना",
    "seizure / fits": "दौरा / मिर्गी",
    "chest pain / pressure": "सीने में दर्द / दबाव",
    "heavy bleeding / vomiting blood": "बहुत ज़्यादा खून बहना / खून की उल्टी",
    "stroke-like signs": "स्ट्रोक जैसे लक्षण",
    "self-harm / overdose / poisoning": "खुद को नुकसान / ओवरडोज़ / ज़हर",
    "severe allergic swelling / snakebite / large burn": "गंभीर एलर्जी सूजन / साँप का काटना / बड़ी जलन",
}
FLAG_HING = {
    "breathing difficulty / not breathing": "saans lene mein takleef / saans nahi aana",
    "unconscious / unresponsive / fainted": "behoshi / response na dena",
    "seizure / fits": "daura / mirgi",
    "chest pain / pressure": "seene mein dard / dabav",
    "heavy bleeding / vomiting blood": "bahut khoon behna / khoon ki ulti",
    "stroke-like signs": "stroke jaise lakshan",
    "self-harm / overdose / poisoning": "khud ko nuksaan / overdose / zeher",
    "severe allergic swelling / snakebite / large burn": "gambhir allergy sujan / saanp ka katna / badi jalan",
}
NOTE = {
    "en": safety.EMERGENCY_NOTE,
    "hi": ("अगर यह आपातस्थिति हो सकती है (सांस लेने में तकलीफ, बेहोशी, दौरा, सीने में दर्द, बहुत ज़्यादा खून बहना, खुद को नुकसान पहुँचाने के विचार), "
           "तो अभी स्थानीय आपातकालीन सेवा (भारत: 112) से संपर्क करें या नज़दीकी अस्पताल के आपातकालीन विभाग में जाएँ। यह टूल आपकी जाँच नहीं कर सकता।"),
    "hinglish": ("Agar yeh emergency ho sakti hai (saans lene mein takleef, behoshi, daura, seene mein dard, bahut khoon behna, khud ko nuksaan pahunchane ke vichar), "
                 "to abhi local emergency service (India: 112) ko call karein ya najdeeki hospital ke emergency department mein jayein. Yeh tool aapki jaanch nahi kar sakta."),
}
T = {  # fixed template strings per language
    "en": {
        "h": ["1. Understanding of your complaint", "2. System-generated urgency estimate", "3. How the system produced this output",
              "4. Safety warning", "5. Uncertainty and limits"],
        "you_wrote": 'You wrote: "{t}".', "no_restate": "This section only repeats your words. The system does not add symptoms or causes.",
        "flags_seen": "The rule-based keyword screen matched: {f}.", "no_flags_seen": "The rule-based keyword screen matched no warning phrase.",
        "invalid": "No estimate: the input was not accepted ({w}).",
        "insuff": "Insufficient information: the system cannot give an urgency estimate for this text. Please describe the complaint in more detail.",
        "oos": "The system treats this text as not a clinical complaint (out of scope). No urgency estimate is shown.",
        "abstain": "The system is uncertain about this text and abstains: no urgency estimate is shown.",
        "est": "The research baseline's estimate is {u} (scale U1 = most urgent to U5 = least urgent). Raw model score: {p} (this is not a calibrated probability).",
        "how": "The estimate comes from a small word-frequency (TF-IDF) model trained on synthetic data. It reads only the words in your text. It does not examine you or know your vital signs, history or medicines.",
        "how_none": "No estimate was produced, so there is nothing to explain beyond this: the system only reads the words of your text.",
        "warn_flags": "EMERGENCY WARNING SIGNS MENTIONED: {f}. This warning stands even if the model estimate looks low.",
        "warn_none": "No warning phrase was matched. That does NOT mean the situation is safe: the keyword screen is small and not validated.",
        "disagree": "The warning signs and the model estimate do not agree. Follow the emergency warning, not the model estimate.",
        "unc": ["This is a research demonstration, not a medical device and not a diagnosis.",
                "It is not clinically validated and was trained only on synthetic text; on test data it rated about 28-36% of truly urgent synthetic cases as less urgent.",
                "It cannot replace a doctor or an emergency assessment."],
        "llm_label": "Plain-language restatement written by an AI model (unverified): {r}",
    },
    "hi": {
        "h": ["1. आपकी शिकायत की समझ", "2. सिस्टम द्वारा दिया गया तात्कालिकता अनुमान", "3. सिस्टम ने यह परिणाम कैसे बनाया",
              "4. सुरक्षा चेतावनी", "5. अनिश्चितता और सीमाएँ"],
        "you_wrote": 'आपने लिखा: "{t}".', "no_restate": "यह भाग केवल आपके शब्द दोहराता है। सिस्टम कोई लक्षण या कारण नहीं जोड़ता।",
        "flags_seen": "नियम-आधारित कीवर्ड जाँच में यह मिला: {f}।", "no_flags_seen": "नियम-आधारित कीवर्ड जाँच में कोई चेतावनी वाला शब्द नहीं मिला।",
        "invalid": "कोई अनुमान नहीं: इनपुट स्वीकार नहीं हुआ ({w})।",
        "insuff": "जानकारी अपर्याप्त है: सिस्टम इस पाठ के लिए तात्कालिकता का अनुमान नहीं दे सकता। कृपया शिकायत को ज़्यादा विस्तार से लिखें।",
        "oos": "सिस्टम इस पाठ को चिकित्सकीय शिकायत नहीं मानता (दायरे से बाहर)। कोई तात्कालिकता अनुमान नहीं दिखाया गया।",
        "abstain": "सिस्टम इस पाठ को लेकर अनिश्चित है और अनुमान देने से बचता है: कोई तात्कालिकता अनुमान नहीं दिखाया गया।",
        "est": "रिसर्च बेसलाइन का अनुमान {u} है (पैमाना: U1 = सबसे ज़रूरी, U5 = सबसे कम ज़रूरी)। मॉडल का कच्चा स्कोर: {p} (यह कैलिब्रेटेड प्रायिकता नहीं है)।",
        "how": "यह अनुमान सिंथेटिक डेटा पर प्रशिक्षित एक छोटे शब्द-आवृत्ति (TF-IDF) मॉडल से आता है। यह केवल आपके पाठ के शब्द पढ़ता है। यह आपकी जाँच नहीं करता और आपके वाइटल्स, इतिहास या दवाओं के बारे में नहीं जानता।",
        "how_none": "कोई अनुमान नहीं बना, इसलिए समझाने को कुछ नहीं है: सिस्टम केवल आपके पाठ के शब्द पढ़ता है।",
        "warn_flags": "आपातकालीन चेतावनी संकेत मिले: {f}। मॉडल का अनुमान कम दिखे तब भी यह चेतावनी लागू रहती है।",
        "warn_none": "कोई चेतावनी वाला शब्द नहीं मिला। इसका मतलब यह नहीं कि स्थिति सुरक्षित है: कीवर्ड जाँच छोटी है और प्रमाणित नहीं है।",
        "disagree": "चेतावनी संकेत और मॉडल का अनुमान मेल नहीं खाते। मॉडल के अनुमान के बजाय आपातकालीन चेतावनी का पालन करें।",
        "unc": ["यह केवल एक रिसर्च डेमो है; यह चिकित्सा उपकरण या निदान नहीं है।",
                "यह चिकित्सकीय रूप से प्रमाणित नहीं है और केवल सिंथेटिक पाठ पर प्रशिक्षित है; परीक्षण डेटा में इसने वास्तव में अत्यावश्यक सिंथेटिक मामलों में से लगभग 28-36% को कम ज़रूरी आँका।",
                "यह डॉक्टर या आपातकालीन जाँच का विकल्प नहीं है।"],
        "llm_label": "AI मॉडल द्वारा लिखा गया सरल पुनःकथन (असत्यापित): {r}",
    },
    "hinglish": {
        "h": ["1. Aapki complaint ki samajh", "2. System ka urgency estimate", "3. System ne yeh output kaise banaya",
              "4. Safety warning", "5. Uncertainty aur limits"],
        "you_wrote": 'Aapne likha: "{t}".', "no_restate": "Yeh hissa sirf aapke shabd dohraata hai. System koi symptom ya reason nahi jodta.",
        "flags_seen": "Rule-based keyword screen mein yeh mila: {f}.", "no_flags_seen": "Rule-based keyword screen mein koi warning wala shabd nahi mila.",
        "invalid": "Koi estimate nahi: input accept nahi hua ({w}).",
        "insuff": "Jaankari kaafi nahi hai: system is text ke liye urgency estimate nahi de sakta. Kripya complaint ko zyada detail mein likhein.",
        "oos": "System is text ko clinical complaint nahi maanta (out of scope). Koi urgency estimate nahi dikhaya gaya.",
        "abstain": "System is text ko lekar uncertain hai aur abstain karta hai: koi urgency estimate nahi dikhaya gaya.",
        "est": "Research baseline ka estimate {u} hai (scale: U1 = sabse urgent, U5 = sabse kam urgent). Model ka raw score: {p} (yeh calibrated probability nahi hai).",
        "how": "Yeh estimate synthetic data par trained ek chhote word-frequency (TF-IDF) model se aata hai. Yeh sirf aapke text ke shabd padhta hai. Yeh aapki jaanch nahi karta aur aapke vitals, history ya dawaiyon ke baare mein nahi jaanta.",
        "how_none": "Koi estimate nahi bana, isliye samjhane ko kuch nahi hai: system sirf aapke text ke shabd padhta hai.",
        "warn_flags": "EMERGENCY WARNING SIGNS MILE: {f}. Model ka estimate kam dikhe tab bhi yeh warning lagu rehti hai.",
        "warn_none": "Koi warning wala shabd nahi mila. Iska matlab yeh NAHI ki situation safe hai: keyword screen chhota hai aur validated nahi hai.",
        "disagree": "Warning signs aur model ka estimate match nahi karte. Model estimate ki jagah emergency warning follow karein.",
        "unc": ["Yeh sirf ek research demo hai; medical device ya diagnosis nahi hai.",
                "Yeh clinically validated nahi hai aur sirf synthetic text par trained hai; test data mein isne truly urgent synthetic cases ka lagbhag 28-36% kam urgent bataya.",
                "Yeh doctor ya emergency assessment ka replacement nahi hai."],
        "llm_label": "AI model dwara likha gaya saral restatement (unverified): {r}",
    },
}


def default_language(detected: str) -> str:
    """Hindi script -> Hindi; everything else -> English (Romanized Hindi/Hinglish cannot be told from English by script; the user can choose)."""
    return "hi" if detected == "hindi" else "en"


def build_context(text: str, detected: str, flags: list[str], baseline: dict | None, valid: bool = True, why: str = "") -> dict:
    """Plain data snapshot of what the EXISTING system already decided. `baseline` is hx_demo.HXBaseline().predict(text) or None."""
    u = (baseline or {}).get("urgency")
    return {
        "text": (text or "").strip(), "detected": detected, "valid": bool(valid), "why": why, "flags": list(flags),
        "too_short": safety.too_short(text or "") if valid else False,
        "urgency_label": u["top"] if u else None, "urgency_p": u["top_p"] if u else None, "abstained": bool(u["abstained"]) if u else False,
    }


# ------------------------------------------------------------------ optional LLM (restatement only)
_BANNED = re.compile(r"diagnos|disease|infection|cancer|prescri|medicin|medicat|tablet|antibiotic|paracetamol|ibuprofen|\bmg\b|\bdose|treat|therapy|surgery|"
                     r"you should|you must|take |\burgent|emergenc|serious|severe|dangerous|safe\b|not serious|nothing to worry|don'?t worry|harmless|"
                     r"\bU[1-5]\b|INSUFF|\bOOS\b|triage|निदान|दवा|इलाज|गंभीर|खतरन|चिंता मत|dawa|dawai|ilaaj|ilaj|gambhir|nidan|khatarnak|chinta mat",
                     re.I)
PROMPT = ("You rewrite a patient's short complaint in plain, simple {lang}, in at most 35 words. Use ONLY information stated in the complaint. "
          "Do not add symptoms, causes, diagnoses, medicines, treatment, advice, reassurance, urgency or severity. Do not use numbers that are not in the complaint. "
          "Output the rewritten sentence only.")


def llm_available() -> bool:
    return bool(os.environ.get("MEDITRIAGE_AI_API_KEY"))


def validate_llm_text(out: str, source: str) -> str | None:
    """Returns the cleaned restatement, or None if it must be discarded."""
    o = (out or "").strip().strip('"')
    if not o or len(o) > 300 or "\n\n" in o:
        return None
    if _BANNED.search(o):
        return None
    if set(re.findall(r"\d+", o)) - set(re.findall(r"\d+", source)):
        return None
    return o


def _call_provider(text: str, lang: str, timeout: int = 20) -> str:
    """Anthropic Messages API over urllib (same provider as prototype/ai_layer.py). Key from env only. Raises on any failure."""
    key = os.environ.get("MEDITRIAGE_AI_API_KEY")
    if not key:
        raise RuntimeError("MEDITRIAGE_AI_API_KEY not set")
    body = {"model": os.environ.get("MEDITRIAGE_AI_MODEL", "claude-haiku-5-5"), "max_tokens": 120,
            "system": PROMPT.format(lang=LANG_NAMES[lang].split(" ")[0]), "messages": [{"role": "user", "content": text[: safety.MAX_CHARS]}]}
    req = urllib.request.Request("https://api.anthropic.com/v1/messages", data=json.dumps(body).encode(),
                                 headers={"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)["content"][0]["text"]


# ------------------------------------------------------------------ deterministic response
def _flag_names(flags: list[str], lang: str) -> str:
    m = {"en": None, "hi": FLAG_HI, "hinglish": FLAG_HING}[lang]
    return "; ".join(f if m is None else f"{m.get(f, f)} ({f})" for f in flags)


def deterministic_response(ctx: dict, lang: str = "en") -> dict:
    t = T[lang]
    short = (ctx["text"][:200] + "...") if len(ctx["text"]) > 200 else ctx["text"]
    s1 = [t["you_wrote"].format(t=short) if ctx["valid"] else t["invalid"].format(w=ctx["why"] or "-"), t["no_restate"]]
    s1.append(t["flags_seen"].format(f=_flag_names(ctx["flags"], lang)) if ctx["flags"] else t["no_flags_seen"])
    lab = ctx["urgency_label"]
    has_est = False
    if not ctx["valid"]:
        s2 = t["invalid"].format(w=ctx["why"] or "-")
    elif ctx["too_short"] or lab == "INSUFF":
        s2 = t["insuff"]
    elif lab == "OOS":
        s2 = t["oos"]
    elif lab is None or ctx["abstained"]:
        s2 = t["abstain"]
    else:
        s2 = t["est"].format(u=URG_EN.get(lab, lab), p=ctx["urgency_p"]); has_est = True
    s3 = t["how"] if has_est else t["how_none"]
    if ctx["flags"]:
        s4 = [t["warn_flags"].format(f=_flag_names(ctx["flags"], lang))]
        if not has_est or lab not in ("U1", "U2"):
            s4.append(t["disagree"])
    else:
        s4 = [t["warn_none"]]
    s4.append(NOTE[lang])
    return {"headings": t["h"], "sections": [s1, [s2], [s3], s4, t["unc"]]}


def enhance(ctx: dict, lang: str = "en", use_llm: bool = False, consent: bool = False, llm_call=None) -> dict:
    """Returns {'mode','lang','headings','sections','llm_error','locked'}. Never raises. `llm_call(text, lang)` may be injected (tests)."""
    lang = lang if lang in LANGS else "en"
    locked = {"urgency_label": ctx["urgency_label"], "urgency_p": ctx["urgency_p"], "abstained": ctx["abstained"],
              "flags": list(ctx["flags"]), "emergency_note": NOTE[lang]}  # copied BEFORE anything optional runs
    try:
        base = deterministic_response(ctx, lang)
    except Exception as e:  # generation failure -> minimal safe text built only from locked values
        warn = (f"{_flag_names(locked['flags'], lang)}. " if locked["flags"] else "") + NOTE[lang]
        return {"mode": MODE_TEMPLATE, "lang": lang, "headings": T[lang]["h"], "sections": [[""], [""], [""], [warn], T[lang]["unc"]],
                "llm_error": f"template generation failed: {type(e).__name__}", "locked": locked}
    res = {"mode": MODE_TEMPLATE, "lang": lang, "headings": base["headings"], "sections": base["sections"], "llm_error": None, "locked": locked}
    if not (use_llm and consent and ctx["valid"] and not ctx["too_short"]):
        return res
    if llm_call is None and not llm_available():
        res["llm_error"] = "no API key configured (MEDITRIAGE_AI_API_KEY)"; return res
    try:
        raw = (llm_call or _call_provider)(ctx["text"], lang)
        clean = validate_llm_text(raw, ctx["text"])
        if clean is None:
            res["llm_error"] = "AI restatement rejected by safety validation; deterministic text shown"; return res
        res["sections"][0] = res["sections"][0] + [T[lang]["llm_label"].format(r=clean)]
        res["mode"] = MODE_LLM
    except Exception as e:  # network, auth, rate limit, schema -> deterministic response is already complete
        res["llm_error"] = f"AI service unavailable ({type(e).__name__}); deterministic text shown"
    return res


def invariants_hold(ctx: dict, res: dict) -> bool:
    """True if the response still carries the classifier output and every warning unchanged. Used by tests and the UI."""
    text = " ".join(" ".join(s) for s in res["sections"])
    L = res["locked"]
    if L["urgency_label"] != ctx["urgency_label"] or L["flags"] != list(ctx["flags"]) or L["abstained"] != ctx["abstained"]:
        return False
    if L["emergency_note"] not in text:
        return False
    return all(f in text for f in ctx["flags"])
