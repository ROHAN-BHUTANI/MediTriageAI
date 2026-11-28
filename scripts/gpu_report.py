"""Print a COMPACT, checksummed text report of aggregate results (for reading off a notebook screen).

Every line ends with '#<crc32>' computed over the text before '#', so a transcription can be verified
locally by scripts/gpu_ingest.py. Aggregates only - no patient data.

Usage: python scripts/gpu_report.py [run_name ...]      (no args = every finished run + conformal files)
"""
import json
import sys
import zlib
from pathlib import Path

R = Path(__file__).resolve().parents[1] / "results" / "triagesafe"
CONDS = ["english", "hinglish", "hindi", "mixed", "heldout_hinglish", "heldout_hindi"]


def emit(*cells):
    s = "|".join(str(c) for c in cells)
    print(f"{s}#{zlib.crc32(s.encode()) & 0xFFFFFF:06x}")


def f4(x):
    return f"{x:.4f}"


want = set(sys.argv[1:])
for d in sorted(p for p in R.iterdir() if p.is_dir()):
    f = d / "metrics_final.json"
    if not f.exists() or (want and d.name not in want):
        continue
    conds = json.loads(f.read_text())["conditions"]
    for c in CONDS:
        if c in conds:
            v = conds[c]["valB"]["macro_f1"]
            t = conds[c].get("test", {}).get("macro_f1")
            emit("R", d.name, c, f4(v), f4(t) if t is not None else "NA")
    if "english" in conds and "test" in conds["english"]:
        m = conds["english"]["test"]
        emit("H", d.name, *[f4(m[k]) for k in ("accuracy", "balanced_accuracy", "macro_f1", "qwk", "critical_under_triage_rate",
                                                "under_triage_rate", "over_triage_rate", "ece")],
             *[f4(x) for x in m["per_class_recall"]])
for f in sorted(R.glob("conformal_*_final.json")):
    if want and not any(w in f.name for w in want):
        continue
    j = json.loads(f.read_text())
    tag = j["model"].replace("/", "_")
    for op in j["operating_points"]:
        k = op["critical"]
        emit("C", tag, op["alpha"], f4(op["lam_critical"]), *[f4(k[x]) for x in (
            "s1_recall_as_critical", "s2_recall_as_critical", "critical_miss", "flag_rate", "flag_ppv", "accuracy")])
    for r in j["coverage_check"]:
        emit("V", tag, r["alpha"], *[f4(r[x]) for x in ("mean_critical_miss", "p95_critical_miss", "max_critical_miss",
                                                       "frac_reps_above_alpha", "mean_flag_rate")])
