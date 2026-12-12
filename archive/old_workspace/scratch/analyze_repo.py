"""Fast analyze entire repository for inventory and dependency mapping."""
import os, sys, ast
from pathlib import Path
from collections import defaultdict

repo_root = Path(".")
inventory = []
skip_dirs = {".git", ".pytest_cache", "__pycache__", ".gemini", "graphify-out", ".planning"}

for root, dirs, files in os.walk(repo_root):
    # filter in-place
    dirs[:] = [d for d in dirs if d not in skip_dirs and not d.startswith(".")]
    
    for f in files:
        if f.startswith("."):
            continue
        fpath = Path(root) / f
        rel_path = fpath.relative_to(repo_root)
        size = fpath.stat().st_size
        ext = fpath.suffix.lower()
        
        parts = rel_path.parts
        top = parts[0]
        if top == "meditriage":
            subsystem = f"meditriage.{parts[1]}" if len(parts) > 1 else "meditriage"
        elif top in ("src", "scripts", "models", "tests", "docs", "docs1", "datasets", "results", "paper_artifacts", "reconstruction", "ref", "scratch", "configs", "analysis"):
            subsystem = top
        else:
            subsystem = "root"
            
        loc = 0
        imports = []
        if ext in (".py", ".md", ".json", ".yaml", ".yml", ".txt", ".sh", ".ps1", ".ini"):
            # skip reading giant files > 5MB
            if size < 5 * 1024 * 1024:
                try:
                    with open(fpath, "r", encoding="utf-8", errors="ignore") as fp:
                        content = fp.read()
                        loc = len(content.splitlines())
                        if ext == ".py":
                            try:
                                tree = ast.parse(content)
                                for node in ast.walk(tree):
                                    if isinstance(node, ast.Import):
                                        for n in node.names:
                                            imports.append(n.name)
                                    elif isinstance(node, ast.ImportFrom):
                                        if node.module:
                                            imports.append(node.module)
                            except:
                                pass
                except:
                    pass
                
        inventory.append({
            "path": str(rel_path).replace("\\", "/"),
            "subsystem": subsystem,
            "size": size,
            "loc": loc,
            "ext": ext,
            "imports": list(set(imports)),
        })

print(f"Total files cataloged: {len(inventory)}")
subsystems = defaultdict(int)
loc_by_subsystem = defaultdict(int)
for item in inventory:
    subsystems[item["subsystem"]] += 1
    loc_by_subsystem[item["subsystem"]] += item["loc"]

print("\nFiles and LOC by Subsystem:")
for sub, count in sorted(subsystems.items()):
    print(f"  {sub:25s}: {count:4d} files, {loc_by_subsystem[sub]:6d} LOC")
