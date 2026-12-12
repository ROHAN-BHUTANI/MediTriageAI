"""Experiment B Pre-Flight Small Controlled Test Script.

Compares Unweighted Baseline vs Class-Weighted Cross-Entropy Loss on 1,000 train / 1,000 val samples.
Seed: 42, Epochs: 1, Batch Size: 32, Max Seq Length: 32.
"""

import hashlib
import json
import logging
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import MediTriageDataset
from src.model import SEVERITY_LABELS, MediTriageTransformer
from src.schema import validate_and_translate_schema

# Set CPU threads
torch.set_num_threads(12)


def seed_everything(seed: int = 42):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_subset(path: Path, max_rows: int, seed: int = 42):
    df = pd.read_parquet(path)
    df = validate_and_translate_schema(df)
    df = df.sample(n=max_rows, random_state=seed).copy()
    sev_map = {lbl: idx for idx, lbl in enumerate(SEVERITY_LABELS)}
    sev_labels = df["triage_level"].map(sev_map).tolist()

    rows = []
    for idx, (_, r) in enumerate(df.iterrows()):
        rows.append({
            "id": str(r.get("stay_id", idx)),
            "split": str(r.get("split", "train")),
            "dataset_source": "mimic_iv_ed",
            "language": "en",
            "text": str(r["raw_text"]),
            "label_specialist_id": -1,
            "label_severity_id": int(sev_labels[idx]),
        })
    return rows


def run_test_run(
    class_weights: torch.Tensor | None,
    train_rows: list[dict],
    val_rows: list[dict],
    tokenizer: Any,
    seed: int = 42,
) -> dict[str, Any]:
    seed_everything(seed)
    device = torch.device("cpu")

    train_ds = MediTriageDataset(train_rows, tokenizer, max_length=32)
    val_ds = MediTriageDataset(val_rows, tokenizer, max_length=32)

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)

    encoder = AutoModel.from_pretrained("xlm-roberta-base")
    model = MediTriageTransformer(encoder)
    model.to(device)

    encoder_params = [p for n, p in model.named_parameters() if "encoder" in n and p.requires_grad]
    head_params = [p for n, p in model.named_parameters() if "encoder" not in n and p.requires_grad]

    optimizer = torch.optim.AdamW(
        [{"params": encoder_params, "lr": 2e-5}, {"params": head_params, "lr": 1e-4}],
        weight_decay=0.01,
    )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * len(train_loader)), num_training_steps=len(train_loader)
    )

    criterion = nn.CrossEntropyLoss(
        weight=class_weights.to(device) if class_weights is not None else None,
        ignore_index=-1,
    )

    # Train loop
    model.train()
    running_loss = 0.0
    total_samples = 0
    step_losses = []
    grad_norms = {}

    start_t = time.monotonic()
    for step, batch in enumerate(train_loader):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels_sev = batch["labels_severity"].to(device)

        optimizer.zero_grad()
        _, sev_logits = model(input_ids, attention_mask)
        loss = criterion(sev_logits, labels_sev)
        loss.backward()

        if step == 0:
            # Capture step 0 gradient norms
            grad_norms["classifier_severity_weight"] = float(model.classifier_severity.weight.grad.norm().item())
            grad_norms["classifier_specialist_weight"] = float(
                model.classifier_specialist.weight.grad.norm().item()
                if model.classifier_specialist.weight.grad is not None
                else 0.0
            )
            grad_norms["encoder_word_embeddings"] = float(
                model.encoder.embeddings.word_embeddings.weight.grad.norm().item()
            )

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        b_sz = input_ids.size(0)
        running_loss += loss.item() * b_sz
        total_samples += b_sz
        step_losses.append(loss.item())

    train_t = time.monotonic() - start_t
    epoch_train_loss = running_loss / total_samples

    # Final step gradient norms
    grad_norms["final_step_classifier_severity_weight"] = float(model.classifier_severity.weight.grad.norm().item())

    # Validation loop
    model.eval()
    val_loss_sum = 0.0
    val_samples = 0
    all_logits = []
    all_targets = []

    val_start = time.monotonic()
    with torch.no_grad():
        for batch in val_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels_sev = batch["labels_severity"].to(device)

            _, sev_logits = model(input_ids, attention_mask)
            loss_val = criterion(sev_logits, labels_sev)

            b_sz = input_ids.size(0)
            val_loss_sum += loss_val.item() * b_sz
            val_samples += b_sz

            all_logits.append(sev_logits.cpu())
            all_targets.append(labels_sev.cpu())

    val_t = time.monotonic() - val_start
    val_loss = val_loss_sum / val_samples

    all_logits_t = torch.cat(all_logits, dim=0)
    all_targets_t = torch.cat(all_targets, dim=0)

    val_probs = F.softmax(all_logits_t, dim=-1).numpy()
    val_preds = np.argmax(val_probs, axis=-1)
    val_labels = all_targets_t.numpy()

    acc = float(accuracy_score(val_labels, val_preds))
    bal_acc = float(balanced_accuracy_score(val_labels, val_preds))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        val_labels, val_preds, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        val_labels, val_preds, average="weighted", zero_division=0
    )
    p_per, r_per, f1_per, sup_per = precision_recall_fscore_support(
        val_labels, val_preds, labels=[0, 1, 2, 3, 4], average=None, zero_division=0
    )
    cm = confusion_matrix(val_labels, val_preds, labels=[0, 1, 2, 3, 4]).tolist()

    per_class = {}
    for idx, name in enumerate(SEVERITY_LABELS):
        per_class[name] = {
            "precision": round(float(p_per[idx]), 4),
            "recall": round(float(r_per[idx]), 4),
            "f1": round(float(f1_per[idx]), 4),
            "support": int(sup_per[idx]),
            "predicted_count": int(np.sum(val_preds == idx)),
        }

    return {
        "is_weighted": class_weights is not None,
        "weights": class_weights.tolist() if class_weights is not None else None,
        "initial_step_loss": round(float(step_losses[0]), 6),
        "final_step_loss": round(float(step_losses[-1]), 6),
        "epoch_train_loss": round(float(epoch_train_loss), 6),
        "val_loss": round(float(val_loss), 6),
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "macro_precision": round(float(macro_p), 4),
        "macro_recall": round(float(macro_r), 4),
        "macro_f1": round(float(macro_f1), 4),
        "weighted_f1": round(float(weighted_f1), 4),
        "per_class": per_class,
        "confusion_matrix": cm,
        "gradient_norms": grad_norms,
        "train_time_sec": round(train_t, 2),
        "val_time_sec": round(val_t, 2),
    }


def main():
    train_p = PROJECT_ROOT / "data" / "mimic_iv_ed" / "splits" / "train.parquet"
    val_p = PROJECT_ROOT / "data" / "mimic_iv_ed" / "splits" / "val.parquet"

    tokenizer = AutoTokenizer.from_pretrained("xlm-roberta-base")
    train_rows = load_subset(train_p, max_rows=1000, seed=42)
    val_rows = load_subset(val_p, max_rows=1000, seed=42)

    # 1. Exact weights from full train split (N=292,652)
    # Counts: S1=16808, S2=97583, S3=157540, S4=19952, S5=769
    train_counts = torch.tensor([16808.0, 97583.0, 157540.0, 19952.0, 769.0])
    N = 292652.0
    K = 5.0
    inv_freq_weights = N / (K * train_counts)
    print("Exact Inverse-Frequency Weights:", inv_freq_weights.tolist())

    # 2. Run Unweighted Test
    print("\n--- Running Unweighted Control Test ---")
    res_unweighted = run_test_run(None, train_rows, val_rows, tokenizer, seed=42)
    print(f"Unweighted - Train Loss: {res_unweighted['epoch_train_loss']}, Val Loss: {res_unweighted['val_loss']}")
    print(f"Unweighted - Macro F1: {res_unweighted['macro_f1']}, Balanced Acc: {res_unweighted['balanced_accuracy']}, Acc: {res_unweighted['accuracy']}")
    print("Unweighted - Confusion Matrix:", res_unweighted["confusion_matrix"])

    # 3. Run Class-Weighted Test
    print("\n--- Running Class-Weighted Test ---")
    res_weighted = run_test_run(inv_freq_weights, train_rows, val_rows, tokenizer, seed=42)
    print(f"Weighted - Train Loss: {res_weighted['epoch_train_loss']}, Val Loss: {res_weighted['val_loss']}")
    print(f"Weighted - Macro F1: {res_weighted['macro_f1']}, Balanced Acc: {res_weighted['balanced_accuracy']}, Acc: {res_weighted['accuracy']}")
    print("Weighted - Confusion Matrix:", res_weighted["confusion_matrix"])

    # 4. Save test comparison
    out_file = PROJECT_ROOT / "results" / "experiment_b_preflight_comparison.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w") as f:
        json.dump({
            "unweighted": res_unweighted,
            "weighted": res_weighted,
            "class_weights": inv_freq_weights.tolist(),
        }, f, indent=2)
    print(f"\nSaved test comparison to {out_file}")


if __name__ == "__main__":
    main()
