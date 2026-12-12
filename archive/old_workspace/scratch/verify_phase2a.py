"""Phase 2A: 100-Sample Pipeline Dry Run Verification Script."""

import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import MediTriageDataset, load_split_rows
from src.model import JointLoss, MediTriageTransformer
from src.schema import validate_and_translate_schema


def main():
    print("=" * 70)
    print("PHASE 2A: 100-SAMPLE PIPELINE DRY RUN")
    print("=" * 70)

    # 1. Dataset Integrity Pre-check
    train_parquet_path = PROJECT_ROOT / "data" / "mimic_iv_ed" / "splits" / "train.parquet"
    assert train_parquet_path.exists(), f"Missing {train_parquet_path}"
    
    sha256_before = hashlib.sha256(open(train_parquet_path, "rb").read()).hexdigest()
    print(f"[CHECK 1] train.parquet SHA-256: {sha256_before}")

    # 2. Select exactly 100 samples deterministically (seed 42)
    df_raw = pd.read_parquet(train_parquet_path)
    print(f"[CHECK 2] Raw train.parquet total rows: {len(df_raw)}")
    
    # Deterministic sample of 100 rows
    df_100 = df_raw.sample(n=100, random_state=42).copy()
    print(f"[CHECK 2] Selected 100 samples with seed=42.")
    
    # Class distribution in the 100 samples
    counts_esi = df_100["mimic_esi"].value_counts().sort_index().to_dict()
    counts_triage = df_100["triage_level"].value_counts().sort_index().to_dict()
    print(f"[CHECK 2] mimic_esi counts: {counts_esi}")
    print(f"[CHECK 2] triage_level counts: {counts_triage}")

    # 3. Schema Adapter Verification
    df_adapted = validate_and_translate_schema(df_100)
    assert "raw_text" in df_adapted.columns, "Schema translation failed: 'raw_text' not found!"
    assert len(df_adapted) == 100, f"Expected 100 rows after schema validation, got {len(df_adapted)}"
    print(f"[CHECK 3] Schema adapter success. 'raw_text' present. Valid rows: {len(df_adapted)}")

    # Target Mapping Check
    # Verify bijective mapping: S1->0, S2->1, S3->2, S4->3, S5->4
    SEVERITY_LABELS = ["S1", "S2", "S3", "S4", "S5"]
    sev_map = {lbl: idx for idx, lbl in enumerate(SEVERITY_LABELS)}
    mapped_targets = df_adapted["triage_level"].map(sev_map)
    for row_idx, (orig_esi, mapped_idx) in enumerate(zip(df_100["mimic_esi"], mapped_targets)):
        expected_idx = orig_esi - 1
        assert mapped_idx == expected_idx, f"Row {row_idx}: ESI {orig_esi} mapped to {mapped_idx}, expected {expected_idx}"
    print("[CHECK 3] Target mapping 100% verified (ESI 1..5 -> Index 0..4).")

    # 4. Tokenizer & Dataset Loader Test
    tokenizer = AutoTokenizer.from_pretrained("xlm-roberta-base")
    print(f"[CHECK 4] Tokenizer loaded: {type(tokenizer).__name__}, vocab_size={tokenizer.vocab_size}")

    # Convert adapted df to records format expected by MediTriageDataset
    spec_map = {cls_name: idx for idx, cls_name in enumerate([
        "CARDIO_PULM", "ED", "ENT_OPHTHALMO", "GEN_MED", "GI", "NEURO",
        "OBGYN", "ONCOLOGY_HEME", "ORTHO", "PEDS", "PSYCH", "RENAL_URO", "SURGERY"
    ])}
    
    dept_series = df_adapted["department"].astype(object).map(spec_map).fillna(-1).astype(int)
    triage_series = df_adapted["triage_level"].astype(object).map(sev_map).fillna(-1).astype(int)

    rows = []
    for idx, (_, r) in enumerate(df_adapted.iterrows()):
        rows.append({
            "id": str(r.get("stay_id", idx)),
            "split": "train",
            "dataset_source": "mimic_iv_ed",
            "language": "en",
            "text": str(r["raw_text"]),
            "label_specialist_id": int(dept_series.iloc[idx]),
            "label_severity_id": int(triage_series.iloc[idx]),
        })

    dataset = MediTriageDataset(rows, tokenizer, max_length=128)
    loader = DataLoader(dataset, batch_size=32, shuffle=False)

    print(f"[CHECK 4] Dataset created: {len(dataset)} items. DataLoader batches: {len(loader)}")

    # Inspect first batch
    batch_0 = next(iter(loader))
    input_ids = batch_0["input_ids"]
    attention_mask = batch_0["attention_mask"]
    labels_specialist = batch_0["labels_specialist"]
    labels_severity = batch_0["labels_severity"]

    print(f"[CHECK 5] Batch 0 tensor shapes:")
    print(f"  - input_ids: {input_ids.shape}, dtype={input_ids.dtype}")
    print(f"  - attention_mask: {attention_mask.shape}, dtype={attention_mask.dtype}")
    print(f"  - labels_specialist: {labels_specialist.shape}, dtype={labels_specialist.dtype}, unique={torch.unique(labels_specialist).tolist()}")
    print(f"  - labels_severity: {labels_severity.shape}, dtype={labels_severity.dtype}, unique={torch.unique(labels_severity).tolist()}")

    assert input_ids.shape == (32, 128)
    assert attention_mask.shape == (32, 128)
    assert labels_severity.shape == (32,)
    assert labels_specialist.shape == (32,)
    assert (labels_specialist == -1).all(), "Department labels should all be -1 (masked)!"

    # 5. Model Forward Pass
    encoder = AutoModel.from_pretrained("xlm-roberta-base")
    model = MediTriageTransformer(encoder)
    model.eval()

    with torch.no_grad():
        spec_logits, sev_logits = model(input_ids, attention_mask)

    print(f"[CHECK 6] Forward pass output shapes:")
    print(f"  - spec_logits: {spec_logits.shape}")
    print(f"  - sev_logits: {sev_logits.shape}")
    assert spec_logits.shape == (32, 13)
    assert sev_logits.shape == (32, 5)

    # 6. Loss Computation Test
    model.train()
    spec_logits_tr, sev_logits_tr = model(input_ids, attention_mask)
    loss_fn = JointLoss()
    loss_dict = loss_fn(spec_logits_tr, sev_logits_tr, labels_specialist, labels_severity)

    joint_loss = loss_dict["joint_loss"]
    spec_loss = loss_dict["specialist_loss"]
    sev_loss = loss_dict["severity_loss"]

    print(f"[CHECK 7] Loss values:")
    print(f"  - joint_loss: {joint_loss.item():.6f}")
    print(f"  - specialist_loss: {spec_loss.item():.6f} (Expected: 0.0 due to ignore_index=-1)")
    print(f"  - severity_loss: {sev_loss.item():.6f}")

    assert torch.isfinite(joint_loss), "Loss is not finite!"
    assert not torch.isnan(joint_loss), "Loss is NaN!"
    assert not torch.isinf(joint_loss), "Loss is Inf!"
    assert spec_loss.item() == 0.0, "Specialist loss should be 0.0 on MIMIC-IV-ED!"

    # 7. Backward Pass & Gradient Sanity Check
    model.zero_grad()
    joint_loss.backward()

    # Check gradients in severity head
    sev_weight_grad = model.classifier_severity.weight.grad
    assert sev_weight_grad is not None, "classifier_severity.weight has no gradient!"
    assert torch.isfinite(sev_weight_grad).all(), "NaN/Inf gradient in classifier_severity.weight!"
    print(f"[CHECK 8] classifier_severity.weight grad norm: {sev_weight_grad.norm().item():.6f}")

    # Check gradients in specialist head (should be 0 because loss was 0)
    spec_weight_grad = model.classifier_specialist.weight.grad
    if spec_weight_grad is not None:
        spec_grad_norm = spec_weight_grad.norm().item()
        print(f"[CHECK 8] classifier_specialist.weight grad norm: {spec_grad_norm:.6f} (Expected: 0.0)")
        assert spec_grad_norm == 0.0, "Specialist head received non-zero gradient!"

    # Check gradients in encoder
    encoder_first_param = next(encoder.parameters())
    assert encoder_first_param.grad is not None, "Encoder received no gradients!"
    assert torch.isfinite(encoder_first_param.grad).all(), "NaN/Inf in encoder gradients!"
    print(f"[CHECK 8] Encoder first param grad norm: {encoder_first_param.grad.norm().item():.6f}")

    # 8. Post-check Dataset Integrity
    sha256_after = hashlib.sha256(open(train_parquet_path, "rb").read()).hexdigest()
    assert sha256_before == sha256_after, "CRITICAL: train.parquet was modified during dry run!"
    print(f"[CHECK 9] Dataset integrity verified. Hash untouched: {sha256_after}")

    print("=" * 70)
    print("ALL CHECKS PASSED: DRY RUN PASS")
    print("=" * 70)


if __name__ == "__main__":
    main()
