"""Fast scan repository code and docs for secrets and tokens."""
import os, re
from pathlib import Path

patterns = [
    re.compile(r'ghp_[a-zA-Z0-9]{36}'),
    re.compile(r'hf_[a-zA-Z0-9]{34}'),
    re.compile(r'AKIA[0-9A-Z]{16}'),
    re.compile(r'(?i)api[_-]?key\s*=\s*["\'][a-zA-Z0-9_\-]{20,}["\']'),
]

skip_dirs = {'.git', '.pytest_cache', '__pycache__', 'scratch', 'graphify-out', 'datasets', 'results', '.planning'}

found = []
for root, dirs, files in os.walk('.'):
    dirs[:] = [d for d in dirs if d not in skip_dirs and not d.startswith('.')]
    for f in files:
        if f.endswith(('.py', '.json', '.yaml', '.yml', '.md', '.sh', '.ps1')):
            fpath = Path(root) / f
            if fpath.stat().st_size > 2 * 1024 * 1024:
                continue
            try:
                content = fpath.read_text(encoding='utf-8', errors='ignore')
                for pat in patterns:
                    if pat.search(content):
                        found.append(str(fpath))
            except:
                pass

print(f"Secrets scan complete. Findings: {len(found)}")
for f in found:
    print(f"  Finding in: {f}")
