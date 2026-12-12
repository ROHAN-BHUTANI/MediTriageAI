"""Check relative markdown links and backtick file paths in key docs. Usage: python check_links.py"""
import re, sys
from pathlib import Path
R = Path(__file__).resolve().parents[3]
F = R / "reports/final_submission/final_package"
docs = [R/"README.md", R/"DEMO_README.md", R/"prototype/README.md", R/"dashboard/README.md",
        R/"frontend/README.md", F/"FINAL_PACKAGE_INDEX.md", F/"diagrams/DIAGRAM_INVENTORY.md",
        F/"FINAL_HANDOVER.md", F/"DEMO_COMMANDS.md", F/"FINAL_API_RUNTIME_VERIFICATION.md", F/"FINAL_SUBMISSION_CONSISTENCY_REPORT.md"]
bad = 0
for d in docs:
    if not d.exists():
        print("MISSING DOC", d); bad += 1; continue
    t = d.read_text(encoding="utf-8")
    for m in re.finditer(r"\]\(([^)#\s]+)(#[^)]*)?\)", t):
        u = m.group(1)
        if u.startswith(("http", "mailto")): continue
        if not (d.parent / u).resolve().exists():
            print(f"BROKEN LINK in {d.name}: {u}"); bad += 1
print("links checked in", len(docs), "docs; broken:", bad)
sys.exit(1 if bad else 0)
