"""Production dataset forensic analysis script."""
import sys, json, hashlib
from pathlib import Path
from collections import Counter

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import pandas as pd

dataset_path = REPO / "meditriage" / "data" / "processed" / "dataset.parquet"
print(f"Dataset path: {dataset_path}")
print(f"File size: {dataset_path.stat().st_size:,} bytes")

# SHA256
print("Computing SHA256 (this may take a moment for 1.3GB)...")
h = hashlib.sha256()
with open(dataset_path, "rb") as f:
    while True:
        chunk = f.read(8192 * 1024)
        if not chunk:
            break
        h.update(chunk)
print(f"SHA256: {h.hexdigest()}")

# Load and analyze
print("\nLoading parquet...")
df = pd.read_parquet(dataset_path)
print(f"RAW PARQUET ROWS: {len(df):,}")
print(f"Columns: {list(df.columns)}")
print(f"Dtypes:\n{df.dtypes}")

# Split counts
if "split" in df.columns:
    split_counts = df["split"].value_counts()
    print(f"\nRAW SPLIT COUNTS:")
    for s, c in sorted(split_counts.items()):
        print(f"  {s}: {c:,}")

# Schema validation simulation
from src.schema import validate_and_translate_schema
df_validated = validate_and_translate_schema(df)
print(f"\nVALIDATED ROWS: {len(df_validated):,}")
print(f"DROPPED ROWS: {len(df) - len(df_validated):,}")

if "split" in df_validated.columns:
    val_split = df_validated["split"].value_counts()
    print(f"\nVALIDATED SPLIT COUNTS:")
    for s, c in sorted(val_split.items()):
        print(f"  {s}: {c:,}")

# Label coverage
from src.model import SPECIALIST_CLASSES, SEVERITY_LABELS
spec_map = {cls_name: idx for idx, cls_name in enumerate(SPECIALIST_CLASSES)}
sev_map = {lbl_name: idx for idx, lbl_name in enumerate(SEVERITY_LABELS)}

dept_col = "department" if "department" in df_validated.columns else None
triage_col = "triage_level" if "triage_level" in df_validated.columns else None

if dept_col:
    dept_mapped = df_validated[dept_col].map(spec_map)
    has_spec = dept_mapped.notna()
    print(f"\nSPECIALIST LABEL COVERAGE:")
    print(f"  Has valid specialist label: {has_spec.sum():,}")
    print(f"  Missing specialist (-1): {(~has_spec).sum():,}")
    dept_dist = df_validated[dept_col].value_counts()
    print(f"  Department distribution:")
    for d, c in dept_dist.head(20).items():
        print(f"    {d}: {c:,}")

if triage_col:
    sev_mapped = df_validated[triage_col].map(sev_map)
    has_sev = sev_mapped.notna()
    print(f"\nSEVERITY LABEL COVERAGE:")
    print(f"  Has valid severity label: {has_sev.sum():,}")
    print(f"  Missing severity (-1): {(~has_sev).sum():,}")
    sev_dist = df_validated[triage_col].value_counts()
    print(f"  Severity distribution:")
    for s, c in sev_dist.head(10).items():
        print(f"    {s}: {c:,}")

if dept_col and triage_col:
    both = has_spec & has_sev
    print(f"\nDUAL-LABEL COVERAGE:")
    print(f"  Has BOTH specialist AND severity: {both.sum():,}")
    print(f"  Specialist only: {(has_spec & ~has_sev).sum():,}")
    print(f"  Severity only: {(~has_spec & has_sev).sum():,}")
    print(f"  Neither: {(~has_spec & ~has_sev).sum():,}")

# Dataset source distribution
if "dataset_source" in df_validated.columns:
    print(f"\nDATASET SOURCE DISTRIBUTION:")
    for s, c in df_validated["dataset_source"].value_counts().items():
        print(f"  {s}: {c:,}")

# Language distribution
if "language" in df_validated.columns:
    print(f"\nLANGUAGE DISTRIBUTION:")
    for l, c in df_validated["language"].value_counts().items():
        print(f"  {l}: {c:,}")

# Compute expected batch count
train_df = df_validated[df_validated["split"] == "train"] if "split" in df_validated.columns else pd.DataFrame()
# After schema validation, load_split_rows also validates text
train_rows_after_text_filter = len(train_df[train_df["raw_text"].notna()]) if "raw_text" in train_df.columns else len(train_df)
import math
expected_batches = math.ceil(train_rows_after_text_filter / 32)
print(f"\nTRAINING SCALE:")
print(f"  Validated train rows: {len(train_df):,}")
print(f"  Train rows after text filter: {train_rows_after_text_filter:,}")
print(f"  Batch size: 32")
print(f"  Expected batches/epoch: {expected_batches:,}")
print(f"  Expected total samples: {train_rows_after_text_filter:,}")
print(f"  Expected batches × 32: {expected_batches * 32:,}")
print(f"  Actual reported batches: 255,015")
print(f"  255,015 × 32 = {255015 * 32:,}")

print("\n=== Dataset forensics complete ===")
