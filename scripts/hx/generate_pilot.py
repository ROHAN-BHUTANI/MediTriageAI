# -*- coding: utf-8 -*-
"""Generate the MediTriageAI-HX pilot (v0.1). SYNTHETIC, researcher-unreviewed, NOT clinically validated.

Scenario-first: labels are assigned from the stated scenario by a deterministic rule BEFORE any wording is rendered;
all four language variants are rendered from the same scenario spec and inherit its labels.
Run: python scripts/hx/generate_pilot.py   (seed fixed; output data/meditriageai_hx/pilot_v1.jsonl)
"""
import json
import random
import re
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lexicon as L

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "meditriageai_hx" / "pilot_v1.jsonl"
SEED = 20261211
VERSION = "0.1.0-pilot"
LANGS = {"english": "en", "hindi": "hi", "romanized_hindi": "ro", "hinglish": "hg"}
TIME_WORDS = re.compile(r"\b(days?|weeks?|hours?|months?|years?|since|yesterday|morning|tonight|today|minutes?|ago|night|once in a while|every)\b", re.I)

# borderline concepts: the stated text is compatible with an adjacent level; label stays on the rule's level, flagged uncertain
BORDERLINE = {"deep_cut": "U2", "wheeze_night": "U2", "panic_attacks": "U2", "rlq_pain_rising": "U2", "palpitations_episodes": "U2",
              "heartburn": "U3", "low_mood": "U3", "mild_cough_week": "U3", "knee_stiff_years": "U4", "occasional_headache_old": "U4",
              "fever_high": "U2", "vomit_diarrhoea": "U2"}


def assign_label(concept, onset):
    """Deterministic annotation rule (see TAXONOMY_PROPOSAL.md section D): stated information only; most urgent stated feature
    decides; unstated attributes never raise the level; if a missing attribute could change the level, record it as uncertainty."""
    level, uncertain, alt = concept["u"], False, None
    if concept["sudden"]:
        if onset == "sudden":
            level = concept["sudden"]
        elif onset is None:
            uncertain, alt = True, concept["sudden"]
    elif concept["id"] in BORDERLINE:
        uncertain, alt = True, BORDERLINE[concept["id"]]
    return level, uncertain, alt


def respell(text, rng, p=0.35):
    """Apply random Romanized spelling variants; returns (variant_text, changes)."""
    changes = []

    def sub(m):
        w = m.group(0)
        alts = L.SPELL.get(w.lower())
        if alts and rng.random() < p:
            a = rng.choice(alts)
            a = a.capitalize() if w[0].isupper() else a
            changes.append((w, a))
            return a
        return w
    return re.sub(r"[A-Za-z]+", sub, text), changes


def render(lang, concept, pidx, onset, dur, assoc, rng, ctx=None):
    k = LANGS[lang]
    core = concept[k][pidx]
    extra = []
    if onset:
        o = L.ONSET[onset][k]
        extra.append(rng.choice(o if k == "en" else o[concept["g"]]))
    if dur:
        n, unit = dur
        extra.append(rng.choice(L.DUR_FRAMES[k]).format(n=n, u=L.UNITS[unit][["en", "hi", "ro", "hg"].index(k)]))
    if assoc:
        extra.append(L.ASSOC[assoc][k])
    if ctx is not None:
        extra.append(L.CTX[k][ctx])
    parts = [core] + extra
    if len(parts) > 2 and rng.random() < 0.5:
        parts[1:] = rng.sample(parts[1:], len(parts) - 1)
    opener = rng.choice(L.OPEN[k])
    body = " ".join(parts)
    if opener and k in ("en", "ro", "hg") and not re.match(r"I\b", body):
        body = body[0].lower() + body[1:]
    text = (opener + body).replace("  ", " ").strip()
    if text and text[0].islower():
        text = text[0].upper() + text[1:]
    return text


def make_variants(spec_fn, rng):
    """spec_fn(lang)->canonical text. Romanized/Hinglish get spelling variants; original vs normalized recorded."""
    variants = {}
    en_tokens = set()
    for lang in LANGS:
        norm = spec_fn(lang)
        orig, ch = (respell(norm, rng) if lang in ("romanized_hindi", "hinglish") else (norm, []))
        variants[lang] = {"text": orig, "original_spelling": orig, "normalized_spelling": norm,
                          "language_composition": None, "code_switching_pattern": None,
                          "variation_metadata": {"spelling_variants_applied": [{"canonical": a, "variant": b} for a, b in ch]}}
        if lang == "english":
            en_tokens = set(re.findall(r"[a-z]+", norm.lower()))
    for lang in ("romanized_hindi", "hinglish"):
        toks = re.findall(r"[a-z]+", variants[lang]["normalized_spelling"].lower())
        share = round(sum(t in en_tokens for t in toks) / max(1, len(toks)), 3)
        variants[lang]["language_composition"] = {"script": "latin", "english_token_share": share}
        variants[lang]["code_switching_pattern"] = ("intra_sentential_mix" if 0.2 <= share <= 0.85 else
                                                    "mostly_english_words" if share > 0.85 else "mostly_romanized_hindi")
    variants["english"]["language_composition"] = {"script": "latin", "english_token_share": 1.0}
    variants["english"]["code_switching_pattern"] = "none"
    variants["hindi"]["language_composition"] = {"script": "devanagari", "english_token_share": 0.0}
    variants["hindi"]["code_switching_pattern"] = "none"
    return variants


def main():
    rng = random.Random(SEED)
    specs = []  # (family, concept, pidx, onset, dur, assoc, kind)
    for c in L.CONCEPTS:
        en_all = " ".join(c["en"])
        dur_ok = (not c["now"]) and not TIME_WORDS.search(en_all) and not c["sudden"]
        for p in (0, 1):
            if c["sudden"]:
                for onset in ("sudden", "gradual", None):
                    specs.append((c["id"], c, p, onset, None, None, None, "clinical"))
                continue
            specs.append((c["id"], c, p, None, None, None, None, "clinical"))
            specs.append((c["id"], c, p, None, None, None, rng.randrange(3), "clinical"))
        if c["assoc"] and not c["sudden"] and c["u"] in ("U4",):
            specs.append((c["id"], c, rng.randrange(2), None, None, rng.choice(list(L.ASSOC)), None, "clinical"))
        if c["assoc"] and dur_ok and c["u"] in ("U4", "U3"):
            unit = rng.choice(["days", "weeks"]) if c["u"] == "U4" else rng.choice(["hours", "days"])
            n = rng.randint(2, 3) if unit == "weeks" else rng.randint(2, 6) if unit == "days" else rng.randint(3, 12)
            specs.append((c["id"], c, rng.randrange(2), "gradual" if c["u"] == "U3" else None, (n, unit), None, None, "clinical"))
    # insufficient-information and out-of-scope families
    for i, v in enumerate(L.VAGUE):
        for p in (0, 1):
            specs.append((f"vague_{i}", v, p, None, None, None, None, "insufficient"))
            specs.append((f"vague_{i}", v, p, None, None, "tired", None, "insufficient"))
    for i, v in enumerate(L.OUT_OF_SCOPE):
        for p in (0, 1):
            specs.append((f"oos_{i}", v, p, None, None, None, None, "oos"))

    # family-level split (stratified by urgency) so no concept family crosses partitions
    fam_label = {}
    for fam, c, *_, kind in specs:
        fam_label[fam] = c.get("u") if kind == "clinical" else kind
    by_stratum = defaultdict(list)
    for fam, s in sorted(fam_label.items()):
        by_stratum[s].append(fam)
    split_of = {}
    for s, fams in by_stratum.items():
        r = random.Random(SEED + hash(s) % 1000 if False else SEED)
        fams = sorted(fams)
        r.shuffle(fams)
        n = len(fams)
        n_test = max(1, round(0.12 * n)) if n >= 4 else 0
        n_chal = max(1, round(0.12 * n)) if n >= 4 else 0
        n_dev = max(1, round(0.15 * n)) if n >= 3 else 0
        for i, f in enumerate(fams):
            split_of[f] = ("test" if i < n_test else "challenge" if i < n_test + n_chal else "dev" if i < n_test + n_chal + n_dev else "train")

    now = datetime(2026, 12, 11, tzinfo=timezone.utc).isoformat()
    records = []
    for i, (fam, c, p, onset, dur, assoc, ctx, kind) in enumerate(specs):
        sid = f"HX-P1-{i:04d}"
        local = random.Random(SEED * 31 + i)
        if kind == "clinical":
            level, unc, alt = assign_label(c, onset)
            labels = {"primary_specialist": c["spec"], "secondary_specialists": [], "urgency": level, "uncertain": unc,
                      "insufficient_information": False, "out_of_scope": False, "label_confidence": "medium" if unc else "high",
                      "alternative_urgency": alt,
                      "rationale": (f"Stated features only; most urgent stated feature determines the level. Concept '{c['id']}'. "
                                    + (f"Onset not stated or ambiguous: level {alt} would apply if onset were sudden/at the upper boundary; the label does not assume it."
                                       if unc else "No unstated information was inferred."))}
            stated = [c["en"][p]] + ([L.ASSOC[assoc]["en"]] if assoc else [])
            scen = {"stated_symptoms": stated, "duration": f"{dur[0]} {dur[1]}" if dur else None, "onset": onset,
                    "associated_symptoms": [L.ASSOC[assoc]["en"]] if assoc else [], "severity_description": None, "context": L.CTX["en"][ctx] if ctx is not None else None,
                    "age_group": "unspecified", "missing_information": ([] if (onset or not c["sudden"]) else ["onset"]),
                    "ambiguity_flags": (["boundary_case"] if unc else [])}
            fn = lambda lang, c=c, p=p, onset=onset, dur=dur, assoc=assoc, ctx=ctx, local=local: render(lang, c, p, onset, dur, assoc, local, ctx)
        else:
            ins = kind == "insufficient"
            labels = {"primary_specialist": None, "secondary_specialists": [], "urgency": None, "uncertain": False,
                      "insufficient_information": ins, "out_of_scope": not ins, "label_confidence": "high", "alternative_urgency": None,
                      "rationale": ("No defined symptom or risk feature is stated; no level can be assigned without inventing information."
                                    if ins else "Not a health complaint (administrative/logistical request).")}
            stated = [c["en"][p]]
            scen = {"stated_symptoms": [] if not ins else ["unspecified feeling of being unwell"], "duration": None, "onset": None,
                    "associated_symptoms": [L.ASSOC[assoc]["en"]] if assoc else [], "severity_description": None, "context": None,
                    "age_group": "unspecified", "missing_information": ["symptom type", "duration", "severity"] if ins else [],
                    "ambiguity_flags": ["vague"] if ins else ["not_a_health_complaint"]}

            def fn(lang, c=c, p=p, assoc=assoc, local=local):
                k = LANGS[lang]
                t = local.choice(L.OPEN[k]) + c[k][p]
                if assoc:
                    t += " " + L.ASSOC[assoc][k]
                return (t[0].upper() + t[1:]).strip()
        variants = make_variants(fn, local)
        records.append({
            "scenario_id": sid, "dataset_version": VERSION, "synthetic": True, "concept_family": fam,
            "provenance": {"generation_batch": "pilot_v1_batch_001", "generator_model": "claude-sonnet-5-5 (authored lexicon) + scripts/hx/generate_pilot.py",
                           "generator_version": "0.1.0", "generated_at": now, "source_scenario": f"{fam}#phrasing{p}",
                           "annotation_method": "deterministic rule applied to stated scenario before wording (see SYNTHETIC_GENERATION_PROTOCOL.md)",
                           "review_status": "generated"},
            "variants": variants, "scenario": scen, "labels": labels,
            "quality": {"automated_qa": "not_run", "researcher_review": None, "clinician_review": None, "duplicate_similarity": None,
                        "translation_consistency": None, "contradiction_flags": [], "split_group": split_of[fam]},
        })
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(records)} scenarios -> {OUT}")


if __name__ == "__main__":
    main()
