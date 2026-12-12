"""Rule-based repo inventory. Read-only: classifies, moves nothing. Output: FINAL_FILE_INVENTORY.csv + summary rows."""
import os, csv, json, collections, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT = os.path.dirname(os.path.abspath(__file__))
SKIP_DIRS = {".git", ".venv", "node_modules", "__pycache__", ".pytest_cache"}
DEMO, REPRO, SUBM, HIST, TEMP = ("REQUIRED FOR DEMONSTRATION", "REQUIRED FOR REPRODUCIBILITY", "REQUIRED FOR FINAL SUBMISSION",
                                 "HISTORICAL ARCHIVE", "TEMPORARY-GENERATED-REDUNDANT")
RULES = [  # first match wins; (prefix, class, note)
 ("reports/final_submission/final_package/", SUBM, "final package"),
 ("reports/final_submission/", SUBM, "final submission reports and experiment results"),
 ("prototype/", DEMO, "Streamlit demo"), ("dashboard/", DEMO, "FastAPI backend"), ("frontend/dist", DEMO, "built React app"),
 ("frontend/", DEMO, "React source"), ("DEMO_README.md", DEMO, ""), ("README.md", DEMO, ""),
 ("scripts/pipeline_demo.py", DEMO, "research pipeline demo"),
 ("results/xlmr_base_hx_urgency/", REPRO, "XLM-R run outputs (never delete)"), ("results/xlm_roberta_large/", DEMO, "untrained step-0 checkpoint used by app"),
 ("results/", REPRO, "evaluation outputs (never delete)"),
 ("src/", REPRO, "source"), ("scripts/", REPRO, "scripts"), ("tests/", REPRO, "tests"), ("triagesafe/", REPRO, "Track B library"),
 ("configs/", REPRO, "configs"), ("config/", REPRO, "configs"), ("data/meditriageai_hx/", REPRO, "HX dataset"),
 ("data/external_yale/", REPRO, "credentialed/local data: keep local"), ("data/mimic_derived/", REPRO, "credentialed-derived: keep local"),
 ("data/mm_mcmed/", REPRO, "credentialed-derived: keep local"), ("data/dashboard/", DEMO, "Track B local artifacts (git-ignored)"),
 ("data/processed/", HIST, "legacy processed data"), ("data/", HIST, "legacy data"),
 ("requirements.txt", REPRO, ""), ("environment.yml", REPRO, ""), ("pytest.ini", REPRO, ""), ("LICENSE", SUBM, ""),
 ("paper/", SUBM, "manuscript"), ("presentation/", SUBM, "earlier deck"),
 ("reports/viva_preparation/", SUBM, "earlier viva material"),
 ("reports/", HIST, "earlier audits and phase reports (never delete)"),
 ("docs/legacy/", HIST, "legacy docs"), ("docs1/", HIST, "legacy docs"), ("docs/", HIST, "docs"),
 ("pod_upload/", HIST, "upload bundle"), ("reconstruction/", HIST, ""), ("ref/", HIST, "reference material"),
 ("scratch/", TEMP, "scratch (candidate for archive)"), ("logs/", HIST, "training logs (never delete)"),
 ("graphify-out/", TEMP, "generated graph output"), (".planning/", TEMP, "planning notes"), (".claude/", TEMP, "tool config"),
 ("analysis/", HIST, ""), ("experiments/", HIST, ""), ("notebooks/", HIST, ""), ("meditriage/", REPRO, "package"),
 ("models/", HIST, "model files (never delete)"), ("dashboard_web/", HIST, "older dashboard"), ("paper_artifacts/", SUBM, ""),
]
def classify(rel):
    r = rel.replace("\\", "/")
    for pre, c, n in RULES:
        if r.startswith(pre): return c, n
    if r.endswith(".md") or r.endswith(".cff"): return SUBM, "root documentation"
    return HIST, "unclassified: kept"
rows = []; counts = collections.Counter(); sizes = collections.Counter(); skipped = {}
for dp, dns, fns in os.walk(ROOT):
    rel_dir = os.path.relpath(dp, ROOT)
    for d in list(dns):
        if d in SKIP_DIRS:
            skipped[os.path.join(rel_dir, d).replace("\\", "/").lstrip("./")] = TEMP; dns.remove(d)
    for fn in fns:
        p = os.path.join(dp, fn); rel = os.path.relpath(p, ROOT).replace("\\", "/")
        try: sz = os.path.getsize(p)
        except OSError: sz = -1
        c, n = classify(rel)
        if fn.endswith((".pyc", ".tmp", ".bak")) or fn.startswith("~$"): c, n = TEMP, "generated/lock"
        rows.append((rel, c, sz, n)); counts[c] += 1; sizes[c] += max(sz, 0)
with open(os.path.join(OUT, "FINAL_FILE_INVENTORY.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["path", "classification", "bytes", "note"]); w.writerows(rows)
top = collections.defaultdict(lambda: collections.Counter())
for rel, c, sz, n in rows: top[rel.split("/")[0] if "/" in rel else "(root files)"][c] += 1
json.dump({"counts": counts, "sizes_mb": {k: round(v / 1e6, 1) for k, v in sizes.items()}, "skipped": skipped,
           "top": {k: dict(v) for k, v in top.items()}, "total": len(rows)}, open(os.path.join(OUT, "inventory_summary.json"), "w"), indent=1)
print(len(rows), dict(counts), {k: round(v/1e6) for k, v in sizes.items()}); print(skipped)
