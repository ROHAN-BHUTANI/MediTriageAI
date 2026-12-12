"""Measure the optional Gemini second opinion on a sample of the eval partition (synthetic text only).
Needs GEMINI_API_KEY and makes one paid API call per document, so it asks for --yes. Not run by the tests.
Reports: exact agreement with the true label, urgent (U1/U2) under-triage of the second opinion alone,
and of the cautious reading (most urgent of TF-IDF and second opinion). Output: reports/final_submission/second_opinion_eval.json
Usage: python scripts/eval_second_opinion.py --n 100 --yes
"""
import argparse, json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from prototype import ai_assist, hx_demo
from prototype.workbench.data import dataset_docs

ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=100); ap.add_argument("--yes", action="store_true")
a = ap.parse_args()
if not ai_assist.provider_available():
    sys.exit("Set GEMINI_API_KEY first.")
if not a.yes:
    sys.exit(f"This sends {a.n} synthetic texts to an external service. Re-run with --yes to confirm.")
docs = [d for d in dataset_docs() if d["part"] == "eval"]
step = max(1, len(docs) // a.n)
sample = docs[::step][: a.n]
tf = hx_demo.HXBaseline()
rows = []
for d in sample:
    op = ai_assist.second_opinion(d["text"], True)
    p = tf.predict(d["text"])["urgency"]
    labs = [] if p["abstained"] else [p["top"]]
    cr = ai_assist.cautious_reading(labs, [], op)["label"]
    rows.append({"true": d["urg"], "tfidf": None if p["abstained"] else p["top"], "opinion": op.get("urgency"), "cautious": cr, "ok": op["ok"]})
    time.sleep(0.5)
def rate(key):
    u = [r for r in rows if r["true"] in ("U1", "U2")]
    return round(sum(r[key] not in ("U1", "U2") for r in u) / max(len(u), 1), 3), len(u)
out = {"n": len(rows), "answered": sum(r["ok"] for r in rows), "exact_agreement_opinion": round(sum(r["opinion"] == r["true"] for r in rows) / len(rows), 3),
       "urgent_not_rated_U1_U2": {"tfidf": rate("tfidf"), "opinion": rate("opinion"), "cautious": rate("cautious")},
       "note": "sample of the exposed eval partition; synthetic text; exploratory; not a validation"}
(ROOT / "reports/final_submission/second_opinion_eval.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print(json.dumps(out, indent=1))
