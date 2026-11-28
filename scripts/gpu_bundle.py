"""Collect a COMPACT aggregate-only bundle of all result JSONs (no patient data, no probabilities).

Run on the GPU machine after every training run:  python scripts/gpu_bundle.py
Prints nothing sensitive; writes results/triagesafe/bundle.json (a few tens of KB).
Restore on the laptop with scripts/gpu_unbundle.py.
"""
import json
from pathlib import Path

R = Path(__file__).resolve().parents[1] / "results" / "triagesafe"
KEEP = ["n", "accuracy", "macro_f1", "weighted_f1", "balanced_accuracy", "qwk", "within_one_acc",
        "per_class_recall", "per_class_f1", "under_triage_rate", "over_triage_rate", "severe_under_triage_rate",
        "critical_under_triage_rate", "critical_flag_rate", "ece", "brier"]


def prune(m):
    return {k: m[k] for k in KEEP if k in m}


bundle = {"runs": {}, "conformal": {}, "preflight": {}}
for d in sorted(p for p in R.iterdir() if p.is_dir()):
    for kind in ("final", "dev"):
        f = d / f"metrics_{kind}.json"
        if f.exists() and not (kind == "dev" and "final" in bundle["runs"].get(d.name, {})):
            j = json.loads(f.read_text())
            conds = {c: {sp: prune(v) for sp, v in e.items()} for c, e in j["conditions"].items()}
            bundle["runs"].setdefault(d.name, {})[kind] = {"conditions": conds, "train_minutes": j.get("train_minutes")}
    if (d / "preflight.json").exists():
        bundle["preflight"][d.name] = json.loads((d / "preflight.json").read_text()).get("preflight")
for f in sorted(R.glob("conformal_*.json")):
    j = json.loads(f.read_text())
    j.pop("tradeoff_curve", None)
    bundle["conformal"][f.name] = j
out = R / "bundle.json"
out.write_text(json.dumps(bundle, separators=(",", ":")))
print("bundle.json bytes:", out.stat().st_size, "| runs:", list(bundle["runs"]), "| conformal:", list(bundle["conformal"]))
