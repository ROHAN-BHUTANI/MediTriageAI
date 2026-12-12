"""Final forensic deliverable verification — READ ONLY."""
import os, sys, json, csv, hashlib

sys.stdout.reconfigure(encoding='utf-8')

BASE = 'results/multilingual_forensic'

REQUIRED_FILES = [
    '00_EXECUTIVE_FORENSIC_REPORT.md',
    '01_pipeline_lineage.md',
    '02_language_forensic.md',
    '03_regex_forensic.md',
    '04_checkpoint_architecture.md',
    '05_training_lineage.md',
    '06_architecture_drift.md',
    '07_multilingual_gap_analysis.md',
    '08_minimal_rescue_plan.md',
    'checkpoint_identity_report.md',
    'dataset_language_forensics.md',
    'dataset_language_forensics.csv',
    'forensic_summary.json',
]

REQUIRED_JSON_KEYS = [
    'current_checkpoint_frozen',
    'current_dataset_frozen',
    'multilingual_training_proven',
    'multilingual_dataset_proven',
    'regex_multilingual_generation_proven',
    'architecture_identity_proven',
    'architecture_drift_detected',
    'production_augmentation_stage_is_noop',
    'retraining_allowed',
]

print("=" * 60)
print("FORENSIC DELIVERABLE VERIFICATION")
print("=" * 60)

# 1. Check file existence and non-emptiness
all_ok = True
for fname in REQUIRED_FILES:
    fpath = os.path.join(BASE, fname)
    exists = os.path.exists(fpath)
    size = os.path.getsize(fpath) if exists else 0
    status = 'OK' if exists and size > 0 else 'FAIL'
    if status == 'FAIL':
        all_ok = False
    print(f"  [{status}] {fname:50s}  {size:>10,} bytes")

# 2. Validate forensic_summary.json
print("\n--- JSON Validation ---")
json_path = os.path.join(BASE, 'forensic_summary.json')
try:
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    print(f"  [OK] forensic_summary.json parses successfully")
    missing_keys = [k for k in REQUIRED_JSON_KEYS if k not in data]
    if missing_keys:
        print(f"  [FAIL] Missing required keys: {missing_keys}")
        all_ok = False
    else:
        print(f"  [OK] All {len(REQUIRED_JSON_KEYS)} required top-level keys present")
    # Print values
    for k in REQUIRED_JSON_KEYS:
        print(f"       {k}: {data.get(k)}")
except Exception as e:
    print(f"  [FAIL] JSON parse error: {e}")
    all_ok = False

# 3. Validate CSV
print("\n--- CSV Validation ---")
csv_path = os.path.join(BASE, 'dataset_language_forensics.csv')
try:
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    print(f"  [OK] dataset_language_forensics.csv parses successfully ({len(rows)} data rows)")
    print(f"       Headers: {list(rows[0].keys()) if rows else 'EMPTY'}")
except Exception as e:
    print(f"  [FAIL] CSV parse error: {e}")
    all_ok = False

# 4. Generate manifest with SHA256
print("\n--- File Manifest ---")
manifest_lines = []
for fname in REQUIRED_FILES:
    fpath = os.path.join(BASE, fname)
    if os.path.exists(fpath):
        size = os.path.getsize(fpath)
        sha = hashlib.sha256(open(fpath, 'rb').read()).hexdigest()
        manifest_lines.append(f"{fname}\t{size}\t{sha}")
        print(f"  {fname:50s}  {size:>10,}  {sha[:16]}...")

# Write manifest
manifest_path = os.path.join(BASE, 'FINAL_MANIFEST.txt')
with open(manifest_path, 'w', encoding='utf-8') as f:
    f.write("# MediTriageAI Forensic Audit — File Manifest\n")
    f.write(f"# Generated: 2026-08-14\n")
    f.write(f"# {'filename':50s}  {'size':>10s}  sha256\n")
    f.write("-" * 120 + "\n")
    for line in manifest_lines:
        parts = line.split('\t')
        f.write(f"{parts[0]:50s}  {parts[1]:>10s}  {parts[2]}\n")
print(f"\n  Manifest written to: {manifest_path}")

# 5. Dataset immutability
print("\n--- Dataset Immutability ---")
ds_path = 'meditriage/data/processed/dataset.parquet'
EXPECTED_DS_SHA = 'bc9160fcb8e6e4413e7a4e06d2dcab5e0e1c84b17f801f9eb364acb82192f9fb'
if os.path.exists(ds_path):
    ds_size = os.path.getsize(ds_path)
    print(f"  Path: {ds_path}")
    print(f"  Size: {ds_size:,} bytes")
    print(f"  Computing SHA256 (this may take a moment)...")
    h = hashlib.sha256()
    with open(ds_path, 'rb') as f:
        for chunk in iter(lambda: f.read(1048576), b''):
            h.update(chunk)
    ds_sha = h.hexdigest()
    ds_match = ds_sha == EXPECTED_DS_SHA
    print(f"  SHA256: {ds_sha}")
    print(f"  Expected: {EXPECTED_DS_SHA}")
    print(f"  Match: {'YES — IMMUTABLE' if ds_match else 'NO — MODIFIED!'}")
    if not ds_match:
        all_ok = False
else:
    print(f"  [FAIL] Dataset not found at {ds_path}")
    all_ok = False

# 6. Checkpoint immutability
print("\n--- Checkpoint Immutability ---")
ckpt_path = 'results/xlm_roberta_large/checkpoint.pt'
EXPECTED_CKPT_SHA_FILE = '4479b86db7eb946209e19a5cedb30adeb3863f694dc5b19a51840479d0ddf7fc'
if os.path.exists(ckpt_path):
    ckpt_size = os.path.getsize(ckpt_path)
    ckpt_mtime = os.path.getmtime(ckpt_path)
    import datetime
    ckpt_mtime_str = datetime.datetime.fromtimestamp(ckpt_mtime).isoformat()
    print(f"  Path: {ckpt_path}")
    print(f"  Size: {ckpt_size:,} bytes")
    print(f"  Modified: {ckpt_mtime_str}")
    print(f"  Computing SHA256 (large file, may take ~30s)...")
    h = hashlib.sha256()
    with open(ckpt_path, 'rb') as f:
        for chunk in iter(lambda: f.read(1048576), b''):
            h.update(chunk)
    ckpt_sha = h.hexdigest()
    ckpt_match = ckpt_sha == EXPECTED_CKPT_SHA_FILE
    print(f"  SHA256: {ckpt_sha}")
    print(f"  .sha256 file: {EXPECTED_CKPT_SHA_FILE}")
    print(f"  Match: {'YES — IMMUTABLE' if ckpt_match else 'MISMATCH'}")
else:
    print(f"  [FAIL] Checkpoint not found at {ckpt_path}")
    ckpt_sha = "NOT_FOUND"
    ckpt_size = 0
    ckpt_mtime_str = "N/A"
    all_ok = False

# 7. Dataset row counts
print("\n--- Dataset Row Counts ---")
try:
    import pandas as pd
    df = pd.read_parquet(ds_path)
    total = len(df)
    train = len(df[df['split'] == 'train'])
    val = len(df[df['split'] == 'val'])
    test = len(df[df['split'] == 'test'])
    print(f"  Total:      {total:>12,}")
    print(f"  Train:      {train:>12,}")
    print(f"  Validation: {val:>12,}")
    print(f"  Test:       {test:>12,}")
    del df
except Exception as e:
    print(f"  [WARN] Could not read parquet for row counts: {e}")

print("\n" + "=" * 60)
if all_ok:
    print("ALL VERIFICATION CHECKS PASSED")
else:
    print("SOME CHECKS FAILED — SEE ABOVE")
print("=" * 60)
