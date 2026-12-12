# -*- coding: utf-8 -*-
"""Gate 4B: build pilot_v1_2_style_balanced.jsonl from the READ-ONLY v1.1 file. Never overwrites v1.0 / v1.1.
Adds (additive; IDs, labels, splits, original variants unchanged):
  style_variants.{lang}[0]   authored counterfactual (scripts/hx/lexicon_v12_style.py), same clinical content, different person/form
  surface_variants.{lang}[0] label-neutral surface perturbation, applied to a class-stratified random third of scenarios
"""
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent))
from lexicon_v12_style import STYLE  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "data/meditriageai_hx/pilot_v1_1_revised.jsonl"
OUT = ROOT / "data/meditriageai_hx/pilot_v1_2_style_balanced.jsonl"
LOG = ROOT / "data/meditriageai_hx/pilot_v1_2_changelog.json"
SEED = 20261212
LANGS = ["english", "hindi", "romanized_hindi", "hinglish"]
SRC_NOTE = "scripts/hx/lexicon_v12_style.py (AI-authored; not native-speaker reviewed; not clinician reviewed)"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def ulabel(r):
    lb = r["labels"]
    return "INSUFF" if lb["insufficient_information"] else "OOS" if lb["out_of_scope"] else lb["urgency"]


def informal(t, lang):
    """class-uniform informal surface: drop final punctuation; lowercase Latin-script text (keeps acronyms)."""
    t = re.sub(r"[.!?।]+$", "", t.strip())
    if lang != "hindi":
        t = " ".join(w if (w.isupper() and len(w) > 1) else w.lower() for w in t.split())
    return t


def main():
    src_hash = sha(SRC)
    R = [json.loads(l) for l in open(SRC, encoding="utf-8") if l.strip()]
    rng = random.Random(SEED)
    by_cls = defaultdict(list)
    for i, r in enumerate(R):
        by_cls[ulabel(r)].append(i)
    surf = set()
    for c, idx in by_cls.items():  # exactly one third of each class
        idx = sorted(idx)
        rng.shuffle(idx)
        surf.update(idx[: round(len(idx) / 3)])
    missing = sorted({r["concept_family"] for r in R} - set(STYLE))
    assert not missing, missing
    n_style = n_surf = 0
    for i, r in enumerate(R):
        person, form, reg, *txt = STYLE[r["concept_family"]]
        r["dataset_version"] = "0.1.2-pilot-style-balanced"
        r["style_variants"] = {
            lang: [{"text": t, "phrasing_id": "S", "person": person, "form": form, "register": reg, "source": SRC_NOTE}]
            for lang, t in zip(LANGS, txt)
        }
        n_style += 1
        if i in surf:
            r["surface_variants"] = {
                lang: [{"text": informal(t, lang), "phrasing_id": "S-informal", "derived_from": "style_variants", "source": "scripts/hx/build_v1_2.py deterministic perturbation"}]
                for lang, t in zip(LANGS, txt)
            }
            n_surf += 1
        r["provenance"]["derived_from_v12"] = {"dataset": SRC.name, "sha256": src_hash}
        r["provenance"]["generator_version"] = str(r["provenance"].get("generator_version", "")) + " + gate4b build_v1_2.py"
        r["quality"]["split_version"] = "S1 (unchanged; all texts EXPOSED, see GATE4B_EVALUATION_REPAIR.md; S2 proposed in splits_S2_family_map.json)"
        r["quality"]["automated_qa"] = "not_rerun_on_v1_2_additions"
    with open(OUT, "w", encoding="utf-8") as f:
        for r in R:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    log = {"source": SRC.name, "source_sha256": src_hash, "output": OUT.name, "output_sha256": sha(OUT), "seed": SEED,
           "records": len(R), "style_variants_added": n_style, "surface_variants_added": n_surf,
           "surface_per_class": dict(Counter(ulabel(R[i]) for i in surf)),
           "unchanged": ["scenario_id", "concept_family", "labels", "scenario", "variants", "extra_variants", "split_group"],
           "note": "Texts are AI-authored. No native-speaker or clinician review. style_variants reuse the same text for all scenarios of a family."}
    json.dump(log, open(LOG, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(log)


if __name__ == "__main__":
    main()
