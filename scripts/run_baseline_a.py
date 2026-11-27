"""Authoritative Execution Script for Baseline Experiment A (Natural Distribution).

Model: Text-Only XLM-RoBERTa (xlm-roberta-base) + 5-Class Severity Head
Dataset: MIMIC-IV-ED v2.2 (data/mimic_iv_ed/splits/train.parquet, val.parquet)
Specification: Phase 2 Baseline Experiment A (Natural Class Distribution)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import random
import sys
import time
from datetime import datetime, timezone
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

from src.checkpoint_manager import save_checkpoint
from src.dataset import MediTriageDataset
from src.model import SEVERITY_LABELS, SPECIALIST_CLASSES, MediTriageTransformer
from src.schema import validate_and_translate_schema

# Configure logger
logger = logging.getLogger("meditriage.baseline_a")
if not logger.handlers:
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s: %(message)s"))
    logger.addHandler(sh)
    logger.setLevel(logging.INFO)


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def compute_calibration_metrics(probs: np.ndarray, labels: np.ndarray, num_bins: int = 10) -> dict[str, float]:
    """Compute Expected Calibration Error (ECE) and Multi-class Brier Score."""
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == labels).astype(float)

    bin_boundaries = np.linspace(0, 1, num_bins + 1)
    ece = 0.0

    for i in range(num_bins):
        bin_lower, bin_upper = bin_boundaries[i], bin_boundaries[i + 1]
        in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
        prop_in_bin = np.mean(in_bin)
        if prop_in_bin > 0:
            accuracy_in_bin = np.mean(accuracies[in_bin])
            avg_confidence_in_bin = np.mean(confidences[in_bin])
            ece += np.abs(accuracy_in_bin - avg_confidence_in_bin) * prop_in_bin

    # Brier score
    num_classes = probs.shape[1]
    one_hot = np.zeros_like(probs)
    for i, l in enumerate(labels):
        if 0 <= l < num_classes:
            one_hot[i, l] = 1.0
    brier_score = float(np.mean(np.sum((probs - one_hot) ** 2, axis=-1)))

    return {
        "ece": round(float(ece), 4),
        "brier_score": round(brier_score, 4),
    }


def load_partition_data(parquet_path: Path, max_rows: int | None = None) -> list[dict[str, Any]]:
    """Load and adapt Parquet partition into dictionary rows."""
    logger.info(f"Reading dataset partition: {parquet_path}")
    df = pd.read_parquet(parquet_path)
    df = validate_and_translate_schema(df)

    if max_rows is not None and max_rows > 0 and len(df) > max_rows:
        logger.info(f"Selecting deterministic subset of {max_rows} rows (natural distribution preserved)")
        df = df.sample(n=max_rows, random_state=42).copy()

    # Mask specialist labels as -1 (no triage-time department supervision)
    dept_labels = [-1] * len(df)
    
    # Severity label mapping (S1->0, S2->1, S3->2, S4->3, S5->4)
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
            "label_specialist_id": dept_labels[idx],
            "label_severity_id": int(sev_labels[idx]),
        })

    logger.info(f"Loaded {len(rows)} records from {parquet_path.name}")
    return rows


def run_baseline_a(
    train_path: Path,
    val_path: Path,
    output_dir: Path,
    max_train_rows: int | None = None,
    max_val_rows: int | None = None,
    batch_size: int = 32,
    gradient_accumulation_steps: int = 2,
    encoder_lr: float = 2e-5,
    classifier_lr: float = 1e-4,
    weight_decay: float = 0.01,
    max_length: int = 64,
    seed: int = 42,
) -> dict[str, Any]:
    """Execute 1-epoch baseline training and validation."""
    seed_everything(seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    # System & Hardware telemetry
    has_cuda = torch.cuda.is_available()
    device = torch.device("cuda:0" if has_cuda else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if has_cuda else "None (CPU)"
    
    if not has_cuda:
        cpu_cores = os.cpu_count() or 4
        torch.set_num_threads(cpu_cores)
        logger.info(f"Configured PyTorch CPU threads: {torch.get_num_threads()}")

    logger.info("=" * 70)
    logger.info("BASELINE EXPERIMENT A: NATURAL DISTRIBUTION TEXT-ONLY XLM-R")
    logger.info("=" * 70)
    logger.info(f"Hardware: {gpu_name} | Device: {device}")
    logger.info(f"PyTorch: {torch.__version__} | Transformers: {import_transformers_version()}")
    logger.info(f"Batch Size: {batch_size} | Grad Accum: {gradient_accumulation_steps} | Eff Batch: {batch_size * gradient_accumulation_steps}")
    logger.info(f"Encoder LR: {encoder_lr} | Head LR: {classifier_lr} | Weight Decay: {weight_decay}")
    logger.info(f"Max Seq Length: {max_length} | Seed: {seed}")
    logger.info("=" * 70)

    # 1. Dataset verification & hashing
    train_sha = hashlib.sha256(open(train_path, "rb").read()).hexdigest()
    val_sha = hashlib.sha256(open(val_path, "rb").read()).hexdigest()
    logger.info(f"train.parquet SHA-256: {train_sha}")
    logger.info(f"val.parquet SHA-256:   {val_sha}")

    # 2. Tokenizer & Dataset construction
    tokenizer = AutoTokenizer.from_pretrained("xlm-roberta-base")
    train_rows = load_partition_data(train_path, max_rows=max_train_rows)
    val_rows = load_partition_data(val_path, max_rows=max_val_rows)

    train_ds = MediTriageDataset(train_rows, tokenizer, max_length=max_length)
    val_ds = MediTriageDataset(val_rows, tokenizer, max_length=max_length)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=has_cuda,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size * 2,
        shuffle=False,
        num_workers=0,
        pin_memory=has_cuda,
    )

    # Record class distribution in training partition
    train_labels = [r["label_severity_id"] for r in train_rows]
    train_dist = {f"S{i+1}": train_labels.count(i) for i in range(5)}
    train_dist_pct = {k: round(v / len(train_labels) * 100, 2) for k, v in train_dist.items()}
    logger.info(f"Training Class Distribution: {train_dist} ({train_dist_pct}%)")

    # 3. Model construction
    logger.info("Building XLM-RoBERTa base model...")
    encoder = AutoModel.from_pretrained("xlm-roberta-base")
    model = MediTriageTransformer(encoder)
    model.to(device)

    # Parameter groups for partitioned learning rates
    encoder_params = [p for n, p in model.named_parameters() if "encoder" in n and p.requires_grad]
    head_params = [p for n, p in model.named_parameters() if "encoder" not in n and p.requires_grad]

    optimizer = torch.optim.AdamW(
        [
            {"params": encoder_params, "lr": encoder_lr},
            {"params": head_params, "lr": classifier_lr},
        ],
        weight_decay=weight_decay,
    )

    total_training_steps = len(train_loader) // gradient_accumulation_steps
    warmup_steps = int(0.1 * total_training_steps)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=max(1, total_training_steps)
    )

    # Unweighted baseline cross-entropy loss (ignore_index=-1 masks specialist head)
    criterion = nn.CrossEntropyLoss(ignore_index=-1)

    # 4. Training Loop (1 Epoch)
    logger.info(f"Beginning Epoch 1/1 ({len(train_loader)} batches)...")
    model.train()
    running_train_loss = 0.0
    total_train_samples = 0
    start_time = time.monotonic()

    optimizer.zero_grad()
    for step, batch in enumerate(train_loader):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels_sev = batch["labels_severity"].to(device)
        labels_spec = batch["labels_specialist"].to(device)

        spec_logits, sev_logits = model(input_ids, attention_mask)
        
        # Supervised unweighted severity loss
        loss_sev = criterion(sev_logits, labels_sev)
        
        # Masked specialist loss (safely handles all -1 without NaN)
        spec_mask = labels_spec != -1
        if spec_mask.any():
            loss_spec = criterion(spec_logits[spec_mask], labels_spec[spec_mask])
        else:
            loss_spec = torch.tensor(0.0, device=device)
        
        loss = loss_sev
        
        loss_scaled = loss / gradient_accumulation_steps
        loss_scaled.backward()

        batch_sz = input_ids.size(0)
        running_train_loss += loss.item() * batch_sz
        total_train_samples += batch_sz

        if (step + 1) % gradient_accumulation_steps == 0 or (step + 1) == len(train_loader):
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        if (step + 1) % max(1, len(train_loader) // 10) == 0 or (step + 1) == len(train_loader):
            current_lr = optimizer.param_groups[0]["lr"]
            avg_loss_so_far = running_train_loss / total_train_samples
            elapsed = time.monotonic() - start_time
            logger.info(
                f"Step [{step+1}/{len(train_loader)}] ({(step+1)/len(train_loader)*100:.1f}%) | "
                f"Train Loss: {avg_loss_so_far:.4f} | LR: {current_lr:.2e} | Elapsed: {elapsed:.1f}s"
            )

    train_duration = time.monotonic() - start_time
    epoch_train_loss = running_train_loss / total_train_samples
    logger.info(f"Training Complete in {train_duration:.2f}s. Epoch 1 Train Loss: {epoch_train_loss:.4f}")

    # 5. Validation Pass
    logger.info(f"Running Validation Pass over {len(val_rows)} validation samples...")
    model.eval()
    val_loss_sum = 0.0
    val_samples_count = 0
    all_sev_logits = []
    all_sev_targets = []

    val_start = time.monotonic()
    with torch.no_grad():
        for batch in val_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels_sev = batch["labels_severity"].to(device)

            _, sev_logits = model(input_ids, attention_mask)
            loss_sev = criterion(sev_logits, labels_sev)

            b_sz = input_ids.size(0)
            val_loss_sum += loss_sev.item() * b_sz
            val_samples_count += b_sz

            all_sev_logits.append(sev_logits.cpu())
            all_sev_targets.append(labels_sev.cpu())

    val_duration = time.monotonic() - val_start
    val_loss = val_loss_sum / val_samples_count
    logger.info(f"Validation Pass Complete in {val_duration:.2f}s. Validation Loss: {val_loss:.4f}")

    # 6. Metrics Calculation
    all_sev_logits_tensor = torch.cat(all_sev_logits, dim=0)
    all_sev_targets_tensor = torch.cat(all_sev_targets, dim=0)

    val_probs = F.softmax(all_sev_logits_tensor, dim=-1).numpy()
    val_preds = np.argmax(val_probs, axis=-1)
    val_labels = all_sev_targets_tensor.numpy()

    # Overall metrics
    acc = float(accuracy_score(val_labels, val_preds))
    balanced_acc = float(balanced_accuracy_score(val_labels, val_preds))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        val_labels, val_preds, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        val_labels, val_preds, average="weighted", zero_division=0
    )

    # Per-class metrics
    p_per_class, r_per_class, f1_per_class, support_per_class = precision_recall_fscore_support(
        val_labels, val_preds, labels=[0, 1, 2, 3, 4], average=None, zero_division=0
    )

    # 5x5 Confusion Matrix
    cm = confusion_matrix(val_labels, val_preds, labels=[0, 1, 2, 3, 4]).tolist()

    # Calibration metrics
    cal_metrics = compute_calibration_metrics(val_probs, val_labels)

    # Per-class dictionary
    per_class_summary = {}
    for idx, name in enumerate(SEVERITY_LABELS):
        per_class_summary[name] = {
            "precision": round(float(p_per_class[idx]), 4),
            "recall": round(float(r_per_class[idx]), 4),
            "f1": round(float(f1_per_class[idx]), 4),
            "support": int(support_per_class[idx]),
            "predicted_count": int(np.sum(val_preds == idx)),
        }

    # Summary payload
    results_payload = {
        "experiment_name": "BASELINE_EXPERIMENT_A",
        "model_architecture": "XLM-RoBERTa Base Text-Only (Dual-Head Architecture, Severity Active)",
        "backbone_model": "xlm-roberta-base",
        "dataset_source": "MIMIC-IV-ED v2.2 (data/mimic_iv_ed/splits/)",
        "train_sha256": train_sha,
        "val_sha256": val_sha,
        "train_samples_evaluated": len(train_rows),
        "val_samples_evaluated": len(val_rows),
        "epochs": 1,
        "seed": seed,
        "batch_size": batch_size,
        "effective_batch_size": batch_size * gradient_accumulation_steps,
        "encoder_learning_rate": encoder_lr,
        "classifier_learning_rate": classifier_lr,
        "weight_decay": weight_decay,
        "max_seq_length": max_length,
        "hardware": {
            "gpu_name": gpu_name,
            "cuda_available": has_cuda,
            "pytorch_version": torch.__version__,
            "transformers_version": import_transformers_version(),
        },
        "timings": {
            "train_duration_seconds": round(train_duration, 2),
            "val_duration_seconds": round(val_duration, 2),
            "total_duration_seconds": round(train_duration + val_duration, 2),
        },
        "training_metrics": {
            "epoch_1_train_loss": round(float(epoch_train_loss), 6),
            "class_distribution_train": train_dist,
            "class_distribution_train_pct": train_dist_pct,
        },
        "validation_metrics": {
            "val_loss": round(float(val_loss), 6),
            "accuracy": round(acc, 4),
            "balanced_accuracy": round(balanced_acc, 4),
            "macro_precision": round(float(macro_p), 4),
            "macro_recall": round(float(macro_r), 4),
            "macro_f1": round(float(macro_f1), 4),
            "weighted_f1": round(float(weighted_f1), 4),
            "per_class": per_class_summary,
            "confusion_matrix_5x5": cm,
            "calibration": cal_metrics,
        },
        "s5_critical_audit": {
            "s5_val_support": per_class_summary["S5"]["support"],
            "s5_predicted_count": per_class_summary["S5"]["predicted_count"],
            "s5_precision": per_class_summary["S5"]["precision"],
            "s5_recall": per_class_summary["S5"]["recall"],
            "s5_f1": per_class_summary["S5"]["f1"],
        },
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }

    # 7. Save Artifacts & Checkpoint
    checkpoint_path = output_dir / "checkpoint.pt"
    logger.info(f"Saving baseline checkpoint to {checkpoint_path}...")
    torch.save(
        {
            "epoch": 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "results": results_payload,
            "config": {
                "model_name": "xlm-roberta-base",
                "batch_size": batch_size,
                "max_length": max_length,
                "encoder_lr": encoder_lr,
                "classifier_lr": classifier_lr,
                "seed": seed,
            },
        },
        checkpoint_path,
    )

    metrics_json_path = output_dir / "metrics.json"
    with open(metrics_json_path, "w") as f:
        json.dump(results_payload, f, indent=2)
    logger.info(f"Metrics saved to {metrics_json_path}")

    return results_payload


def import_transformers_version() -> str:
    import transformers
    return transformers.__version__


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Baseline Experiment A on MIMIC-IV-ED.")
    parser.add_argument("--max-train-rows", type=int, default=None)
    parser.add_argument("--max-val-rows", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--output-dir", type=str, default="results/baseline_experiment_a")
    args = parser.parse_args()

    train_p = PROJECT_ROOT / "data" / "mimic_iv_ed" / "splits" / "train.parquet"
    val_p = PROJECT_ROOT / "data" / "mimic_iv_ed" / "splits" / "val.parquet"
    out_dir = PROJECT_ROOT / args.output_dir

    res = run_baseline_a(
        train_path=train_p,
        val_path=val_p,
        output_dir=out_dir,
        max_train_rows=args.max_train_rows,
        max_val_rows=args.max_val_rows,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        max_length=args.max_length,
    )
    print(json.dumps(res["validation_metrics"], indent=2))
