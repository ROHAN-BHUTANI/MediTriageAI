"""Restore a bundle.json (from the GPU machine) into the local results layout used by ts_make_tables.py.

Usage: python scripts/gpu_unbundle.py results/triagesafe/colab/bundle.json
"""
import json
import sys
from pathlib import Path

R = Path(__file__).resolve().parents[1] / "results" / "triagesafe"
b = json.loads(Path(sys.argv[1]).read_text())
for run, kinds in b["runs"].items():
    for kind, j in kinds.items():
        d = R / run
        d.mkdir(parents=True, exist_ok=True)
        (d / f"metrics_{kind}.json").write_text(json.dumps({"conditions": j["conditions"], "train_minutes": j.get("train_minutes"),
                                                             "source": "restored from GPU bundle"}, indent=1))
for name, j in b["conformal"].items():
    (R / name).write_text(json.dumps(j, indent=1))
print("restored runs:", list(b["runs"]), "| conformal:", list(b["conformal"]))
