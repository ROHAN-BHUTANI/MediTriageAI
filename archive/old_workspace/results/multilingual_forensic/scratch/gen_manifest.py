"""Regenerate FINAL_MANIFEST.txt with all forensic files."""
import os, hashlib, sys
sys.stdout.reconfigure(encoding='utf-8')

BASE = 'results/multilingual_forensic'
files = sorted([f for f in os.listdir(BASE) if os.path.isfile(os.path.join(BASE, f))])

lines = []
for fname in files:
    fpath = os.path.join(BASE, fname)
    size = os.path.getsize(fpath)
    sha = hashlib.sha256(open(fpath, 'rb').read()).hexdigest()
    lines.append((fname, size, sha))
    print(f"  {fname:55s} {size:>10,}  {sha[:24]}...")

manifest_path = os.path.join(BASE, 'FINAL_MANIFEST.txt')
with open(manifest_path, 'w', encoding='utf-8') as f:
    f.write("# MediTriageAI Forensic Audit - Complete File Manifest\n")
    f.write("# Generated: 2026-08-14\n")
    hdr = "filename"
    sz = "size"
    f.write(f"# {hdr:55s} {sz:>10s}  sha256\n")
    f.write("-" * 130 + "\n")
    for name, size, sha in lines:
        f.write(f"{name:55s} {size:>10d}  {sha}\n")

print(f"\nManifest updated with {len(lines)} files.")
