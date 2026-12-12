"""Audit model parameters, class balance, multilingual composition, and loss function."""
import json, sys, os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import pyarrow.parquet as pq
import pandas as pd
from transformers import XLMRobertaModel, XLMRobertaConfig
from src.model import MediTriageTransformer, JointLoss, SPECIALIST_CLASSES, SEVERITY_LABELS
from src.dataset import load_split_rows

df = pq.read_table("meditriage/data/canonical/v1.0.0/dataset.parquet").to_pandas()

# === MODEL ARCHITECTURE AUDIT ===
config = XLMRobertaConfig.from_pretrained("xlm-roberta-base")
encoder = XLMRobertaModel(config)
model = MediTriageTransformer(encoder)

total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
encoder_params = sum(p.numel() for p in model.encoder.parameters())
spec_head_params = sum(p.numel() for p in model.classifier_specialist.parameters())
sev_head_params = sum(p.numel() for p in model.classifier_severity.parameters())

print("=== MODEL ARCHITECTURE AUDIT ===")
print(f"Backbone:                 xlm-roberta-base")
print(f"Hidden size:              {config.hidden_size}")
print(f"Transformer layers:       {config.num_hidden_layers}")
print(f"Attention heads:          {config.num_attention_heads}")
print(f"Total parameters:         {total_params:,}")
print(f"Trainable parameters:     {trainable_params:,}")
print(f"Encoder parameters:       {encoder_params:,}")
print(f"Specialist head params:   {spec_head_params:,} (13 classes)")
print(f"Severity head params:     {sev_head_params:,} (5 classes)")

# === LOSS FUNCTION AUDIT ===
print("\n=== LOSS FUNCTION AUDIT ===")
loss_fn = JointLoss()
# Case 1: normal batch
spec_logits = torch.randn(8, 13)
sev_logits = torch.randn(8, 5)
spec_labels = torch.randint(0, 13, (8,))
sev_labels = torch.randint(0, 5, (8,))
loss_normal = loss_fn(spec_logits, sev_logits, spec_labels, sev_labels)
print(f"Normal batch joint loss:  {loss_normal['joint_loss'].item():.4f}")

# Case 2: all severity labels unknown (-1)
sev_labels_unknown = torch.full((8,), -1, dtype=torch.long)
loss_unknown = loss_fn(spec_logits, sev_logits, spec_labels, sev_labels_unknown)
print(f"All unknown severity loss: {loss_unknown['joint_loss'].item():.4f} (Severity loss: {loss_unknown['severity_loss'].item():.4f}, NaN: {torch.isnan(loss_unknown['joint_loss']).item()})")

# === CLASS BALANCE AUDIT ===
print("\n=== CLASS BALANCE AUDIT (TRAIN SPLIT) ===")
train_df = df[df["split"] == "train"]
print(f"Train rows: {len(train_df):,}")

print("\n--- Departments (Train) ---")
dept_counts = train_df["department"].value_counts()
max_dept = dept_counts.max()
for dept in SPECIALIST_CLASSES:
    c = dept_counts.get(dept, 0)
    pct = 100 * c / len(train_df)
    ratio = f"1:{max_dept/c:.1f}" if c > 0 else "N/A"
    print(f"  {dept:20s}: {c:6,} ({pct:5.1f}%) [Ratio: {ratio}]")

print("\n--- Severity (Train) ---")
sev_counts = train_df["triage_level"].dropna().value_counts()
labeled_train = len(train_df[train_df["triage_level"].notna()])
unknown_train = len(train_df[train_df["triage_level"].isna()])
max_sev = sev_counts.max() if len(sev_counts) > 0 else 1
for sev in SEVERITY_LABELS:
    c = sev_counts.get(sev, 0)
    pct_tot = 100 * c / len(train_df)
    pct_lab = 100 * c / labeled_train if labeled_train > 0 else 0
    ratio = f"1:{max_sev/c:.1f}" if c > 0 else "N/A"
    print(f"  {sev}: {c:5,} ({pct_tot:4.1f}% of train, {pct_lab:5.1f}% of labeled) [Ratio: {ratio}]")
print(f"  UNKNOWN: {unknown_train:,} ({100*unknown_train/len(train_df):.1f}% of train)")

# === MULTILINGUAL COMPOSITION AUDIT ===
print("\n=== MULTILINGUAL COMPOSITION AUDIT ===")
for split in ["train", "val", "test"]:
    sdf = df[df["split"] == split]
    print(f"\n--- Split: {split} ({len(sdf):,} rows) ---")
    langs = sdf["language"].value_counts().to_dict()
    print(f"  Languages: {langs}")
    augs = sdf["augmentation_type"].dropna().value_counts().to_dict()
    print(f"  Augmentations: {augs}")
