"""Rebuild local result JSONs from transcribed gpu_report.py lines (CRC-verified).

Usage: python scripts/gpu_ingest.py results/triagesafe/colab/report_*.txt
Lines failing the checksum are rejected and listed - re-read them off the screen and fix.
"""
import json
import sys
import zlib
from pathlib import Path

R = Path(__file__).resolve().parents[1] / "results" / "triagesafe"
runs, conf, bad = {}, {}, []
for path in sys.argv[1:]:
    for ln in Path(path).read_text().splitlines():
        ln = ln.strip()
        if not ln or "#" not in ln:
            continue
        body, crc = ln.rsplit("#", 1)
        if f"{zlib.crc32(body.encode()) & 0xFFFFFF:06x}" != crc.strip():
            bad.append(ln)
            continue
        p = body.split("|")
        kind = p[0]
        if kind == "R":
            _, run, c, v, t = p
            e = runs.setdefault(run, {"conditions": {}})["conditions"].setdefault(c, {})
            e["valB"] = {"macro_f1": float(v)}
            if t != "NA":
                e["test"] = {"macro_f1": float(t)}
        elif kind == "H":
            _, run, acc, bacc, mf1, qwk, crit, under, over, ece, *rec = p
            runs.setdefault(run, {"conditions": {}})["conditions"].setdefault("english", {}).setdefault("test", {}).update(
                accuracy=float(acc), balanced_accuracy=float(bacc), macro_f1=float(mf1), qwk=float(qwk),
                critical_under_triage_rate=float(crit), under_triage_rate=float(under), over_triage_rate=float(over),
                ece=float(ece), per_class_recall=[float(x) for x in rec])
        elif kind == "C":
            _, tag, a, lam, s1, s2, miss, flag, ppv, acc = p
            j = conf.setdefault(tag, {"model": tag, "mode": "final", "operating_points": [], "coverage_check": []})
            j["operating_points"].append({"alpha": float(a), "lam_critical": float(lam), "critical": {
                "s1_recall_as_critical": float(s1), "s2_recall_as_critical": float(s2), "critical_miss": float(miss),
                "flag_rate": float(flag), "flag_ppv": float(ppv), "accuracy": float(acc)}})
        elif kind == "V":
            _, tag, a, mean, p95, mx, frac, flag = p
            j = conf.setdefault(tag, {"model": tag, "mode": "final", "operating_points": [], "coverage_check": []})
            j["coverage_check"].append({"alpha": float(a), "mean_critical_miss": float(mean), "p95_critical_miss": float(p95),
                                        "max_critical_miss": float(mx), "frac_reps_above_alpha": float(frac),
                                        "mean_flag_rate": float(flag)})
if bad:
    print("REJECTED (bad checksum) - re-transcribe:")
    for b in bad:
        print("  ", b)
    sys.exit(1)
for run, j in runs.items():
    d = R / run
    d.mkdir(parents=True, exist_ok=True)
    j["source"] = "transcribed from GPU notebook report (CRC-verified)"
    (d / "metrics_final.json").write_text(json.dumps(j, indent=1))
for tag, j in conf.items():
    (R / f"conformal_{tag}_final.json").write_text(json.dumps(j, indent=1))
print("ingested runs:", list(runs), "| conformal:", list(conf))
