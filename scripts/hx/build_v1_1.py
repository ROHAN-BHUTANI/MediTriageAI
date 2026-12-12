# -*- coding: utf-8 -*-
"""Build pilot_v1_1_revised from the immutable pilot_v1 (read-only). Labels and splits are NOT changed. Never overwrites v1 files.

Changes (all logged per scenario): (1) two meaning-drift fixes, (2) revert ambiguous respellings 'he'/'or' for 'hai'/'aur',
(3) age_group from explicit text only, (4) one additional authored phrasing (C) per family as extra_variants for all four languages,
(5) AI-assisted researcher-review and linguistic-review fields. clinician_review stays null.

Usage: python scripts/hx/build_v1_1.py
"""
import copy
import csv
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "hx"))
import lexicon as L  # noqa: E402
import lexicon_v11 as X  # noqa: E402
import generate_pilot as G  # noqa: E402
import gate4_analysis as A  # noqa: E402

SRC = ROOT / "data/meditriageai_hx/pilot_v1.jsonl"
OUT = ROOT / "data/meditriageai_hx/pilot_v1_1_revised.jsonl"
LANGS = ["english", "hindi", "romanized_hindi", "hinglish"]
VERSION = "0.1.1-pilot-revised"

# safe respelling: 'he' and 'or' collide with English words and are removed from the variation set
L.SPELL = {k: [a for a in v if a not in ("he", "or")] for k, v in L.SPELL.items()}
L.SPELL = {k: v for k, v in L.SPELL.items() if v}

TEXT_FIXES = {  # (family, source phrasing) -> language -> [(old, new)]
    ("testicular_pain", 1): {"hindi": [("कमर के निचले हिस्से में", "जाँघ के जोड़ के पास")],
                             "romanized_hindi": [("kamar ke nichle hisse mein", "jaangh ke jod ke paas")]},
    ("open_fracture", 0): {"english": [("sticking out of my forearm", "sticking out near my wrist")],
                           "hinglish": [("forearm se bone", "wrist ke paas se bone")]},
}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def apply_fixes(r, log):
    fam = r["concept_family"]
    ph = int(r["provenance"]["source_scenario"].split("#phrasing")[1])
    for lang, pairs in TEXT_FIXES.get((fam, ph), {}).items():
        v = r["variants"][lang]
        for old, new in pairs:
            hit = False
            for key in ("text", "original_spelling", "normalized_spelling"):
                if old in v[key]:
                    v[key] = v[key].replace(old, new)
                    hit = True
            assert hit, (r["scenario_id"], lang, old)
            log.append({"field": f"variants.{lang}.text", "change": "meaning_alignment", "old": old, "new": new})


OPENERS_RE = {"english": r"^(Hello doctor|Hi|Please help|Sir|Good morning), ", "romanized_hindi": r"^(Namaste doctor|Doctor sahab|Sir|Kripya madad kijiye), ",
              "hinglish": r"^(Hello doctor|Doctor sahab|Sir|Please help kijiye|Hi), "}


def lower_after_opener(text, lang):
    m = re.match(OPENERS_RE[lang], text)
    if not m:
        return text
    rest = text[m.end():]
    if re.match(r"I\b|I'", rest):
        return text
    if len(rest) > 1 and rest[1].isupper():  # acronym such as OPD
        return text
    return text[:m.end()] + rest[0].lower() + rest[1:]


def fix_caps(r, log):
    if not (r["labels"]["insufficient_information"] or r["labels"]["out_of_scope"]):
        return
    for lang in OPENERS_RE:
        v = r["variants"][lang]
        for key in ("text", "original_spelling", "normalized_spelling"):
            new = lower_after_opener(v[key], lang)
            if new != v[key]:
                if key == "text":
                    log.append({"field": f"variants.{lang}.text", "change": "capitalization_after_opener", "old": v[key][:40], "new": new[:40]})
                v[key] = new


GRADUAL_RE = re.compile(r"(dheere|slowly|gradually|building up|धीरे)", re.I)


def drop_gradual_on_injury(r, log):
    if r["scenario"].get("onset") != "gradual" or r["concept_family"] not in ("ankle_no_weight", "deep_cut"):
        return
    for lang in LANGS:
        v = r["variants"][lang]
        for key in ("text", "original_spelling", "normalized_spelling"):
            parts = re.split(r"(?<=[.।])\s+", v[key])
            v[key] = " ".join(p for p in parts if not GRADUAL_RE.search(p))
    r["scenario"]["onset"] = None
    log.append({"field": "scenario.onset", "change": "removed_contradictory_gradual_onset_clause", "old": "gradual", "new": None})


def revert_ambiguous_spelling(r, log):
    for lang in ("romanized_hindi", "hinglish"):
        v = r["variants"][lang]
        meta = v.get("variation_metadata", {}).get("spelling_variants_applied", [])
        bad = [m for m in meta if m["variant"] in ("he", "or")]
        if not bad:
            continue
        for key in ("text", "original_spelling"):
            t = v[key]
            for m in bad:
                t = re.sub(rf"\b{m['variant']}\b", m["canonical"], t, flags=re.I)
            v[key] = t
        v["variation_metadata"]["spelling_variants_applied"] = [m for m in meta if m["variant"] not in ("he", "or")]
        log.append({"field": f"variants.{lang}.text", "change": "reverted_ambiguous_respelling", "old": [m["variant"] for m in bad], "new": [m["canonical"] for m in bad]})


def extra_variants(r, idx, seen, attempt=0):
    fam = r["concept_family"]
    rng = random.Random(G.SEED * 31 + idx + 100003 + 7919 * attempt)
    sc = r["scenario"]
    texts = dict(zip(LANGS, X.EXTRA[fam]))
    out = {}
    kind = "clinical" if not (r["labels"]["insufficient_information"] or r["labels"]["out_of_scope"]) else "other"
    onset, dur = sc.get("onset"), None
    if sc.get("duration"):
        n, u = sc["duration"].split()
        dur = (int(n), u)
    assoc = next((k for k, v in L.ASSOC.items() if v["en"] in sc.get("associated_symptoms", [])), None)
    ctx = next((i for i, c in enumerate(L.CTX["en"]) if c == sc.get("context")), None)
    if kind == "clinical":
        base = next(c for c in L.CONCEPTS if c["id"] == fam)
        c2 = dict(base)
        for k, lang in zip(("en", "hi", "ro", "hg"), LANGS):
            c2[k] = list(base[k]) + [texts[lang]]
        fn = lambda lang: G.render(lang, c2, 2, onset, dur, assoc, rng, ctx)  # noqa: E731
    else:
        def fn(lang):
            k = G.LANGS[lang]
            op = rng.choice(L.OPEN[k])
            tx = texts[lang]
            if op and k != "hi" and not re.match(r"I\b|I'", tx) and not (len(tx) > 1 and tx[1].isupper()):
                tx = tx[0].lower() + tx[1:]
            t = op + tx
            if assoc:
                t += " " + L.ASSOC[assoc][k]
            return (t[0].upper() + t[1:]).strip()
    for lang in LANGS:
        norm = fn(lang)
        orig, ch = (G.respell(norm, rng) if lang in ("romanized_hindi", "hinglish") else (norm, []))
        if (lang, orig) in seen:
            return None
        out[lang] = [{"text": orig, "normalized_spelling": norm, "phrasing_id": "C", "source": "scripts/hx/lexicon_v11.py (AI-authored; not native-speaker reviewed)",
                      "spelling_variants_applied": [{"canonical": a, "variant": b} for a, b in ch]}]
    for lang in LANGS:
        seen.add((lang, out[lang][0]["text"]))
    return out


def main():
    orig_hash = sha(SRC)
    R0 = [json.loads(l) for l in open(SRC, encoding="utf-8") if l.strip()]
    now = datetime(2026, 12, 11, tzinfo=timezone.utc).isoformat()
    R1, changelog = [], []
    seen = set()
    for r0 in R0:
        r = copy.deepcopy(r0)
        idx = int(r["scenario_id"].split("-")[-1])
        log = []
        apply_fixes(r, log)
        fix_caps(r, log)
        drop_gradual_on_injury(r, log)
        revert_ambiguous_spelling(r, log)
        ag = A.age_attr(r0)
        if ag:
            r["scenario"]["age_group"] = ag
            r["scenario"]["age_basis"] = "explicit_in_text"
            log.append({"field": "scenario.age_group", "change": "derived_from_explicit_text", "old": "unspecified", "new": ag})
        else:
            r["scenario"]["age_basis"] = "not_stated"
        ev = None
        for attempt in range(60):
            ev = extra_variants(r, idx, seen, attempt)
            if ev:
                break
        if ev is None:
            raise SystemExit(f"could not make a unique phrasing-C text for {r['scenario_id']}")
        r["extra_variants"] = ev
        log.append({"field": "extra_variants", "change": "added_phrasing_C_all_languages", "old": None, "new": "C", "attempts": attempt + 1})
        r["dataset_version"] = VERSION
        r["provenance"]["derived_from"] = {"dataset": "pilot_v1.jsonl", "sha256": orig_hash, "scenario_id": r0["scenario_id"]}
        r["provenance"]["generator_version"] = "0.1.0 + gate4 build_v1_1.py"
        r["quality"]["split_version"] = "S1 (unchanged from pilot_v1)"
        r["quality"]["clinician_review"] = None
        R1.append((r, log))
    recs = [r for r, _ in R1]
    for r, log in R1:
        rv = A.review_scenario(r, v11=True)
        r["quality"]["researcher_review"] = {"status": rv["status"], "concerns": rv["concerns"], "reviewer_type": "ai_assisted_researcher_review",
                                             "human_researcher_confirmed": False, "clinician": False, "date": "2026-12-11"}
        r["quality"]["linguistic_review"] = {"status": rv["linguistic_status"], "flags": rv["linguistic_flags"], "native_speaker_reviewed": False,
                                             "external_language_tool_used": False}
        r["provenance"]["review_status"] = {"rejected": "rejected", "revision_required": "generated"}.get(rv["status"], "researcher_reviewed")
        changelog.append({"scenario_id": r["scenario_id"], "family": r["concept_family"], "changes": log, "label_changed": False, "split_changed": False})
    with OUT.open("w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (ROOT / "data/meditriageai_hx/pilot_v1_1_changelog.json").write_text(json.dumps(
        {"derived_from": "pilot_v1.jsonl", "source_sha256": orig_hash, "version": VERSION,
         "summary": dict(Counter(c["change"] for e in changelog for c in e["changes"])), "scenarios": changelog}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", len(recs), OUT.name, dict(Counter(c["change"] for e in changelog for c in e["changes"])))


if __name__ == "__main__":
    main()
