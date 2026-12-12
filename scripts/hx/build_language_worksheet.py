# -*- coding: utf-8 -*-
"""Gate 4B: language-review worksheet (one row per family x text kind x language). Automated flags are NOT validation.
Native-speaker columns are left blank on purpose. Uncertain terms are PRESERVED and flagged for review, never auto-corrected."""
import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "data/meditriageai_hx/pilot_v1_2_style_balanced.jsonl"
OUT = ROOT / "data/meditriageai_hx/pilot_v1_2_language_review_worksheet.csv"
LANGS = ["english", "hindi", "romanized_hindi", "hinglish"]
# terms whose English-equivalence or register the author was not sure of -> routed to human review
UNCERTAIN = {"दौरा": "seizure vs. attack/panic-attack ambiguity", "daura": "seizure vs. attack ambiguity", "सुस्त": "drowsy vs. lazy", "sust": "drowsy vs. lazy",
             "जी मचल": "nausea idiom", "ji machal": "nausea idiom", "बदन": "body-ache idiom", "badan": "body-ache idiom", "ढीला": "floppy (infant) wording", "dheela": "floppy (infant) wording",
             "अंडकोष": "formal register for testicle", "andkosh": "formal register for testicle", "मासिक धर्म": "formal register for periods", "maasik dharm": "formal register for periods",
             "मुँहासे": "acne term", "muhaase": "acne term", "मस्सा": "skin tag term", "massa": "skin tag term", "घरघराहट": "wheeze term", "gharghraahat": "wheeze term"}


def auto_flags(lang, t, others):
    f = []
    if lang in ("romanized_hindi", "hinglish") and re.search(r"[ऀ-ॿ]", t):
        f.append("devanagari_in_latin_script_field")
    if lang == "hindi" and re.search(r"[A-Za-z]{3,}", t):
        f.append("latin_words_in_hindi_field")
    if lang == "hinglish" and t.lower() == others.get("romanized_hindi", "").lower():
        f.append("hinglish_identical_to_romanized")
    if not t.strip():
        f.append("empty")
    return ";".join(f)


def uncertain(t):
    tl = t.lower()
    return ";".join(f"{k}={v}" for k, v in UNCERTAIN.items() if k in tl)


def main():
    R = [json.loads(l) for l in open(SRC, encoding="utf-8")]
    seen, rows = set(), []
    for r in R:
        fam = r["concept_family"]
        if fam in seen:
            continue
        seen.add(fam)
        kinds = {"original": {l: r["variants"][l]["text"] for l in LANGS},
                 "phrasingC": {l: r["extra_variants"][l][0]["text"] for l in LANGS},
                 "style_cf": {l: r["style_variants"][l][0]["text"] for l in LANGS}}
        for kind, d in kinds.items():
            for l in LANGS:
                rows.append({"unit_id": f"{fam}|{kind}|{l}", "concept_family": fam, "scenario_id_example": r["scenario_id"], "kind": kind, "language": l, "text": d[l],
                             "origin": "AI-authored (Claude via scripts/hx); not human-written", "automated_flags": auto_flags(l, d[l], d), "uncertain_terms_preserved": uncertain(d[l]),
                             "automated_checks_are_validation": "NO",
                             "native_reviewer_id": "", "meaning_matches_english(Y/N/partial)": "", "natural_register(Y/N/partial)": "", "script_spelling_ok(Y/N)": "", "suggested_revision": "", "review_date": ""})
    with open(OUT, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(len(rows), "rows;", sum(1 for x in rows if x["automated_flags"]), "auto-flagged;", sum(1 for x in rows if x["uncertain_terms_preserved"]), "uncertain-term rows")


if __name__ == "__main__":
    main()
