"""Forensic audit: trace exact row count through the complete pipeline."""
import sys
import time
sys.path.insert(0, '.')

import pandas as pd
from src.model import SPECIALIST_CLASSES, SEVERITY_LABELS

# ============================================================
# STEP 1: Raw parquet
# ============================================================
print("=" * 60)
print("STEP 1: Raw parquet file")
print("=" * 60)
pq = pd.read_parquet(r'meditriage\data\processed\dataset.parquet')
print(f"Total rows: {len(pq)}")
print(f"Per split: {dict(pq['split'].value_counts())}")
print()

# ============================================================
# STEP 2: Schema validation (simulate validate_and_translate_schema)
# ============================================================
print("=" * 60)
print("STEP 2: Schema validation")
print("=" * 60)

from src.schema import validate_and_translate_schema

# Take a sample for speed — but we need to count accurately.
# Since the full validation on 10M rows is slow, let's time it.
t0 = time.monotonic()
df_validated = validate_and_translate_schema(pq)
t1 = time.monotonic()
print(f"After schema validation: {len(df_validated)} rows (took {t1-t0:.1f}s)")
print(f"Dropped by schema: {len(pq) - len(df_validated)}")
print(f"Per split: {dict(df_validated['split'].value_counts())}")
print()

# ============================================================
# STEP 3: Per-split filtering + label mapping (simulate load_split_rows)
# ============================================================
print("=" * 60)
print("STEP 3: Per-split label mapping")
print("=" * 60)

for split_name in ['train', 'val', 'test']:
    df_split = df_validated[df_validated['split'] == split_name].copy()
    
    # Drop NaN raw_text
    before_text_filter = len(df_split)
    df_split = df_split.dropna(subset=['raw_text'])
    after_text_filter = len(df_split)
    
    # Count label IDs
    dept_ids = df_split['department'].apply(
        lambda x: SPECIALIST_CLASSES.index(x) if pd.notna(x) and x in SPECIALIST_CLASSES else -1
    )
    triage_ids = df_split['triage_level'].apply(
        lambda x: SEVERITY_LABELS.index(x) if pd.notna(x) and x in SEVERITY_LABELS else -1
    )
    
    dept_valid = (dept_ids != -1).sum()
    triage_valid = (triage_ids != -1).sum()
    both_invalid = ((dept_ids == -1) & (triage_ids == -1)).sum()
    
    print(f"  {split_name}:")
    print(f"    Before text filter: {before_text_filter}")
    print(f"    After text filter:  {after_text_filter} (dropped {before_text_filter - after_text_filter})")
    print(f"    Valid specialist:    {dept_valid} ({100*dept_valid/after_text_filter:.2f}%)")
    print(f"    Valid severity:     {triage_valid} ({100*triage_valid/after_text_filter:.2f}%)")
    print(f"    Both labels=-1:    {both_invalid} ({100*both_invalid/after_text_filter:.2f}%)")
    print()

# ============================================================
# STEP 4: What gets seen by the loss function
# ============================================================
print("=" * 60)
print("STEP 4: Loss function impact")
print("=" * 60)
print("In trainer.py _extract_batch_targets():")
print("  triage_targets = batch['labels_severity']  → this is what gets evaluated")
print("  dept_targets = batch['labels_specialist']   → this is used in loss but NOT in eval")
print()
print("In meditriage/training/losses.py MultiTaskLoss:")
print("  If dept_targets contains -1, the loss may or may not handle it.")
print("  If triage_targets contains -1, and the loss doesn't mask it,")
print("  the model is training against invalid labels!")
print()

# Verify the loss function handles -1
print("Checking MultiTaskLoss handling of -1 labels...")
import torch
from meditriage.training.losses import MultiTaskLoss
loss_fn = MultiTaskLoss(loss_type='focal_ordinal')

# Test with valid labels
logits_triage = torch.randn(4, 5)
logits_dept = torch.randn(4, 8)
valid_triage = torch.tensor([0, 1, 2, 3])
valid_dept = torch.tensor([0, 1, 2, 3])

loss, metrics = loss_fn(logits_triage, valid_triage, logits_dept, valid_dept)
print(f"  Loss with all valid labels: {loss.item():.4f}")

# Test with -1 labels (invalid)
invalid_triage = torch.tensor([-1, -1, -1, -1])
invalid_dept = torch.tensor([-1, -1, -1, -1])
try:
    loss2, metrics2 = loss_fn(logits_triage, invalid_triage, logits_dept, invalid_dept)
    print(f"  Loss with ALL -1 labels: {loss2.item():.4f}")
except Exception as e:
    print(f"  EXCEPTION with -1 labels: {e}")

# Mixed: some valid, some -1
mixed_triage = torch.tensor([0, -1, 2, -1])
mixed_dept = torch.tensor([0, -1, 2, -1])
try:
    loss3, metrics3 = loss_fn(logits_triage, mixed_triage, logits_dept, mixed_dept)
    print(f"  Loss with mixed labels: {loss3.item():.4f}")
except Exception as e:
    print(f"  EXCEPTION with mixed labels: {e}")
