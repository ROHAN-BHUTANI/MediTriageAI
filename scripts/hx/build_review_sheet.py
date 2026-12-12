# -*- coding: utf-8 -*-
"""Build the human review spreadsheet from pilot_v1.jsonl + QA status. Reviewer columns are blank; clinician column must stay blank
unless a qualified clinician actually reviews. Usage: python scripts/hx/build_review_sheet.py"""
import csv
import json
from pathlib import Path

D = Path(__file__).resolve().parents[2] / "data" / "meditriageai_hx"
R = [json.loads(l) for l in open(D / "pilot_v1.jsonl", encoding="utf-8")]
st = json.load(open(D / "pilot_v1_qa_status.json", encoding="utf-8"))
cols = ["scenario_id", "split", "status", "urgency", "alt_urgency", "uncertain", "insufficient_info", "out_of_scope", "specialist", "rationale",
        "english", "hindi", "romanized_hindi", "hinglish", "auto_qa_flags", "REVIEW_decision (approve/reject/revise)", "flag_unnatural",
        "flag_label_mismatch", "flag_clinical_inconsistency", "flag_translation_mismatch", "flag_ambiguity", "reviewer_comment", "reviewer_name",
        "clinician_review (leave blank unless a qualified clinician reviewed)"]
with open(D / "pilot_v1_review_sheet.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f)
    w.writerow(cols)
    for r in R:
        v, l, s = r["variants"], r["labels"], st[r["scenario_id"]]
        w.writerow([r["scenario_id"], r["quality"]["split_group"], "automated_qa_passed" if s["automated_qa"] == "passed" else "generated",
                    l["urgency"] or "", l["alternative_urgency"] or "", l["uncertain"], l["insufficient_information"], l["out_of_scope"],
                    l["primary_specialist"] or "", l["rationale"], v["english"]["text"], v["hindi"]["text"], v["romanized_hindi"]["text"],
                    v["hinglish"]["text"], "; ".join(s["flags"])] + [""] * 9)
print("review sheet rows", len(R))
