# -*- coding: utf-8 -*-
"""Post-build for pilot_v1_1_revised: automated QA (validator on main + phrasing-C views), schema, hashes, split info, review sheet."""
import csv
import hashlib
import json
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "data/meditriageai_hx"
G4 = ROOT / "reports/dataset_rebuild/gate4/v1_1"
LANGS = ["english", "hindi", "romanized_hindi", "hinglish"]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    G4.mkdir(parents=True, exist_ok=True)
    src = D / "pilot_v1_1_revised.jsonl"
    R = [json.loads(l) for l in open(src, encoding="utf-8")]
    cview = G4 / "phrasingC_view.jsonl"
    with cview.open("w", encoding="utf-8") as f:
        for r in R:
            c = json.loads(json.dumps(r))
            for l in LANGS:
                e = r["extra_variants"][l][0]
                c["variants"][l] = {**r["variants"][l], "text": e["text"], "original_spelling": e["text"], "normalized_spelling": e["normalized_spelling"]}
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    env = {"PYTHONIOENCODING": "utf-8"}
    import os
    env = {**os.environ, **env}
    for name, data in (("main", src), ("phrasingC", cview)):
        subprocess.run([sys.executable, str(ROOT / "scripts/validate_hx_dataset.py"), "--data", str(data), "--out-dir", str(G4 / f"qa_{name}")], check=True, env=env,
                       stdout=subprocess.DEVNULL)
    qa = {n: json.load(open(G4 / f"qa_{n}/qa_status.json", encoding="utf-8")) for n in ("main", "phrasingC")}
    for r in R:
        s = [qa[n][r["scenario_id"]]["automated_qa"] for n in qa]
        r["quality"]["automated_qa"] = "passed" if all(x == "passed" for x in s) else "failed"
        r["quality"]["translation_consistency"] = qa["main"][r["scenario_id"]]["translation_consistency"]
        r["quality"]["duplicate_similarity"] = qa["main"][r["scenario_id"]]["duplicate_similarity"]
    with src.open("w", encoding="utf-8") as f:
        for r in R:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    # schema v1.1 = frozen schema + additive fields
    s = json.load(open(D / "schema.json", encoding="utf-8"))
    s["version"] = "1.1.0-pilot-revised"
    s["title"] = "MediTriageAI-HX scenario record (v1.1, additive over 1.0.0-pilot-frozen)"
    s["properties"]["extra_variants"] = {"type": "object", "description": "Additional authored phrasings linked to the same scenario_id", "properties": {l: {"type": "array", "items": {"type": "object", "required": ["text", "phrasing_id"]}} for l in LANGS}}
    s["properties"]["scenario"]["properties"]["age_basis"] = {"enum": ["explicit_in_text", "not_stated"]}
    s["properties"]["scenario"]["properties"]["age_group"] = {"enum": ["unspecified", "infant", "child"]}
    (D / "schema_v1_1.json").write_text(json.dumps(s, ensure_ascii=False, indent=2), encoding="utf-8")
    # split information (families per split, per class); split S1 is inherited unchanged
    fam_split = {}
    for r in R:
        fam_split.setdefault(r["concept_family"], r["quality"]["split_group"])
    cnt = Counter(fam_split.values())
    scen = Counter(r["quality"]["split_group"] for r in R)
    by_u = defaultdict(lambda: Counter())
    for r in R:
        lb = r["labels"]
        by_u["INSUFF" if lb["insufficient_information"] else "OOS" if lb["out_of_scope"] else lb["urgency"]][r["quality"]["split_group"]] += 1
    info = {"split_version": "S1 (identical to pilot_v1)", "families_per_split": dict(cnt), "scenarios_per_split": dict(scen),
            "urgency_x_split_scenarios": {k: dict(v) for k, v in sorted(by_u.items())}, "family_to_split": dict(sorted(fam_split.items()))}
    (D / "pilot_v1_1_split_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    # class distribution
    dist = {"urgency": dict(Counter(("INSUFF" if r["labels"]["insufficient_information"] else "OOS" if r["labels"]["out_of_scope"] else r["labels"]["urgency"]) for r in R)),
            "specialist": dict(Counter(r["labels"]["primary_specialist"] or "none" for r in R)),
            "age_group": dict(Counter(r["scenario"]["age_group"] for r in R)), "uncertain": sum(r["labels"]["uncertain"] for r in R),
            "researcher_review_status": dict(Counter(r["quality"]["researcher_review"]["status"] for r in R)),
            "linguistic_review_status": dict(Counter(r["quality"]["linguistic_review"]["status"] for r in R)),
            "automated_qa": dict(Counter(r["quality"]["automated_qa"] for r in R))}
    (D / "pilot_v1_1_class_distribution.json").write_text(json.dumps(dist, indent=1), encoding="utf-8")
    # review sheet
    with (D / "pilot_v1_1_review_sheet.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["scenario_id", "concept_family", "split", "urgency", "alternative_urgency", "specialist", "uncertain", "age_group",
                    "english", "hindi", "romanized_hindi", "hinglish", "english_C", "hindi_C", "romanized_hindi_C", "hinglish_C",
                    "ai_researcher_status", "linguistic_status", "concerns", "human_researcher_decision", "native_speaker_notes", "clinician_review_NOT_AVAILABLE"])
        for r in R:
            lb, q = r["labels"], r["quality"]
            w.writerow([r["scenario_id"], r["concept_family"], q["split_group"], lb["urgency"], lb["alternative_urgency"], lb["primary_specialist"], lb["uncertain"], r["scenario"]["age_group"]]
                       + [r["variants"][l]["text"] for l in LANGS] + [r["extra_variants"][l][0]["text"] for l in LANGS]
                       + [q["researcher_review"]["status"], q["linguistic_review"]["status"], " | ".join(q["researcher_review"]["concerns"]), "", "", ""])
    hashes = {p.name: sha(p) for p in sorted(D.glob("pilot_v1_1*")) if p.is_file()}
    hashes["schema_v1_1.json"] = sha(D / "schema_v1_1.json")
    (D / "pilot_v1_1_hashes.json").write_text(json.dumps({"note": "hashes of v1.1 artefacts (this file excluded)", **hashes}, indent=1), encoding="utf-8")
    print(json.dumps(dist, indent=1))


if __name__ == "__main__":
    main()
