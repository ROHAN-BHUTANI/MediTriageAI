# -*- coding: utf-8 -*-
"""Check that the app's XLM-R wrapper (prototype/xlmr_urgency.py) reproduces the stored experiment predictions.
Compares the wrapper's argmax label with results/xlmr_base_hx_urgency/predictions_<part>_xlmr_base_finetuned.json for every k-th document.
Writes a NEW file (reports/final_submission/XLMR_APP_INFERENCE_CHECK.json); never touches the experiment's own results.
Usage: python scripts/xlmr/verify_app_inference.py [step]   (default step 12 -> about 120 eval + 80 dev documents)"""
import json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts/hx"))
from exp_baselines_s2 import load  # noqa
from prototype.xlmr_urgency import XLMRUrgency, RUN  # noqa
step = int(sys.argv[1]) if len(sys.argv) > 1 else 12
m = XLMRUrgency(); docs = load(); out = {"checkpoint_sha256": m.sha256, "step": step}; t0 = time.time()
for part in ("eval", "dev"):
    te = [d for d in docs if d["part"] == part]
    stored = json.load(open(RUN / f"predictions_{part}_xlmr_base_finetuned.json", encoding="utf-8"))
    assert len(stored) == len(te) and all(s["sid"] == d["sid"] and s["lang"] == d["lang"] and s["kind"] == d["kind"] for s, d in zip(stored, te)), "record order mismatch"
    idx = list(range(0, len(te), step)); agree = sum(m.predict(te[i]["text"])["top"] == stored[i]["pred"] for i in idx)
    out[part] = {"documents_checked": len(idx), "agree_with_stored_prediction": agree}
    print(part, len(idx), "checked;", agree, "agree", flush=True)
out["seconds"] = round(time.time() - t0)
json.dump(out, open(ROOT / "reports/final_submission/XLMR_APP_INFERENCE_CHECK.json", "w"), indent=1); print(out)
