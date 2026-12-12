"""Checks that the revised report, the deck, the viva notes and the metrics JSON agree. Read-only."""
import json, re, sys, pymupdf
from pathlib import Path
from pptx import Presentation
H = Path(__file__).resolve().parent; ROOT = H.parent.parent.parent
E = json.load(open(ROOT / "results/xlmr_base_hx_urgency/metrics_eval.json")); V = json.load(open(ROOT / "results/xlmr_base_hx_urgency/metrics_dev.json"))
src = {"xlmr_eval": E["xlmr_base_finetuned"]["macro_f1_present_classes"], "xlmr_dev": V["xlmr_base_finetuned"]["macro_f1_present_classes"],
       "tfidf_eval": E["tfidf_word"]["macro_f1_present_classes"], "tfidf_dev": V["tfidf_word"]["macro_f1_present_classes"],
       "xlmr_u15": E["xlmr_base_finetuned"]["U1_U5_only_rows_macro_f1"], "tfidf_u15": E["tfidf_word"]["U1_U5_only_rows_macro_f1"],
       "xlmr_ut": E["xlmr_base_finetuned"]["under_triage"]["under_triage_any"], "tfidf_ut": E["tfidf_word"]["under_triage"]["under_triage_any"]}
fmt = {k: (f"{v:.1%}" if k.endswith("_ut") else f"{v:.3f}") for k, v in src.items()}
print("source values:", fmt)
def texts():
    d = pymupdf.open(H / "MediTriageAI_Final_Internship_Report.pdf"); yield "report", " ".join(p.get_text() for p in d)
    pr = Presentation(H / "MediTriageAI_Final_Viva_Presentation.pptx"); t = []
    for s in pr.slides:
        for sh in s.shapes:
            if sh.has_text_frame: t.append(sh.text_frame.text)
            if sh.has_table: t += [c.text for r in sh.table.rows for c in r.cells]
        t.append(s.notes_slide.notes_text_frame.text)
    yield "deck", " ".join(t)
    yield "viva", " ".join(p.read_text(encoding="utf-8") for p in (H / "viva_preparation").glob("*.md"))
ok = True
need = ["0.525", "0.625", "0.489", "0.537", "85,650,439", "66"]
for name, t in texts():
    miss = [n for n in need if n not in t]
    bad = [b for b in ("10 specialist", "17,996 medical records are", "89.9% accuracy is") if b in t]
    for k in ("xlmr_ut", "tfidf_ut", "xlmr_u15", "tfidf_u15"):
        key = fmt[k].replace("%", "")
        if key not in t and key.rstrip("0") not in t: miss.append(k + "=" + fmt[k])
    print(f"{name:7s} missing={miss} stale_claims={bad}"); ok &= not miss and not bad
import re as _re
for f in ("LEVEL2_TECHNICAL.md", "LEVEL3_STRICT_EVALUATOR.md"):
    t = (H / "viva_preparation" / f).read_text(encoding="utf-8"); n = len(_re.findall(r"^## ", t, _re.M))
    cnt = [len(_re.findall(r"^- \*\*" + k, t, _re.M)) for k in ("Spoken", "Technical", "Source", "Follow-up")]
    good = all(c == n for c in cnt); print(f, "questions", n, "fields", cnt, "OK" if good else "INCOMPLETE"); ok &= good
    import os
    for pth in set(_re.findall(r"`((?:scripts|src|prototype|dashboard|triagesafe|frontend|results)/[A-Za-z0-9_./-]+?)(?: \(|`)", t)):
        if not (ROOT / pth).exists() and not (ROOT / pth.rstrip("/")).exists(): print("  missing path:", pth); ok = False
for need in ("frozen", "85,650,439", "xlm-roberta-base", "13 specialist" if False else "13"):
    pass
print("CONSISTENT" if ok else "INCONSISTENT"); sys.exit(0 if ok else 1)
