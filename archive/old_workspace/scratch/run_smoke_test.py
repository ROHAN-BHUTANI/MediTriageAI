"""Local training smoke test to prove complete stack functionality."""
import sys, os, time, shutil
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, XLMRobertaModel, XLMRobertaConfig

from src.model import MediTriageTransformer, JointLoss
from src.dataset import MediTriageDataset, load_split_rows
from src.metrics import MaskedMetrics
from src.checkpoint_manager import save_checkpoint, load_checkpoint

output_dir = REPO_ROOT / "results" / "smoke_test"
if output_dir.exists():
    shutil.rmtree(output_dir)
output_dir.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("RUNNING LOCAL TRAINING SMOKE TEST")
print("=" * 60)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Execution Device: {device}")

# 1. Load tiny deterministic subset
dataset_path = REPO_ROOT / "meditriage" / "data" / "canonical" / "v1.0.0" / "dataset.parquet"
train_rows = load_split_rows(dataset_path, "train", max_rows=32)
val_rows = load_split_rows(dataset_path, "val", max_rows=16)
test_rows = load_split_rows(dataset_path, "test", max_rows=16)

print(f"Loaded rows -> Train: {len(train_rows)}, Val: {len(val_rows)}, Test: {len(test_rows)}")

# 2. Tokenizer & Dataset
tokenizer = AutoTokenizer.from_pretrained("xlm-roberta-base")
train_ds = MediTriageDataset(train_rows, tokenizer, max_length=64)
val_ds = MediTriageDataset(val_rows, tokenizer, max_length=64)
test_ds = MediTriageDataset(test_rows, tokenizer, max_length=64)

train_loader = DataLoader(train_ds, batch_size=8, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=8, shuffle=False)
test_loader = DataLoader(test_ds, batch_size=8, shuffle=False)

# 3. Model & Loss & Optimizer
config = XLMRobertaConfig.from_pretrained("xlm-roberta-base")
encoder = XLMRobertaModel(config)
model = MediTriageTransformer(encoder).to(device)

loss_fn = JointLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=0.01)

# 4. Training loop (1 epoch)
model.train()
epoch_loss = 0.0
for step, batch in enumerate(train_loader):
    input_ids = batch["input_ids"].to(device)
    attention_mask = batch["attention_mask"].to(device)
    spec_labels = batch["labels_specialist"].to(device)
    sev_labels = batch["labels_severity"].to(device)

    optimizer.zero_grad()
    spec_logits, sev_logits = model(input_ids, attention_mask)
    
    losses = loss_fn(spec_logits, sev_logits, spec_labels, sev_labels)
    loss = losses["joint_loss"]
    
    assert not torch.isnan(loss), f"Loss is NaN at step {step}"
    loss.backward()
    optimizer.step()
    
    epoch_loss += loss.item()
    print(f"  Step {step+1}/{len(train_loader)} | Joint Loss: {loss.item():.4f} (Spec: {losses['specialist_loss'].item():.4f}, Sev: {losses['severity_loss'].item():.4f})")

avg_loss = epoch_loss / len(train_loader)
print(f"Epoch 1 complete | Average Joint Loss: {avg_loss:.4f}")

# 5. Checkpoint Saving & Loading
ckpt_path = output_dir / "checkpoint.pt"
save_checkpoint(
    path=ckpt_path,
    model_short_name="xlm_roberta",
    backbone_name="xlm-roberta-base",
    config={"learning_rate": 1e-5, "batch_size": 8},
    state_dict=model.state_dict(),
    extra_states={"optimizer_state_dict": optimizer.state_dict(), "epoch": 1, "val_loss": avg_loss},
    dataset_manifest_hash="f64ed360b246416cf3b117a27f9c09843f1ad53430a3fd2575358587c1902513",
)
print(f"Checkpoint saved: {ckpt_path.name} ({ckpt_path.stat().st_size:,} bytes)")

loaded_ckpt = load_checkpoint(ckpt_path)
model.load_state_dict(loaded_ckpt["state_dict"])
print(f"Checkpoint loaded successfully | Version: {loaded_ckpt.get('version')}, Epoch: {loaded_ckpt.get('epoch')}, Dataset Hash: {loaded_ckpt.get('dataset_manifest_hash')[:16]}...")

# 6. Evaluation on Test Loader
model.eval()
from src.model import SPECIALIST_CLASSES, SEVERITY_LABELS
metric_tracker = MaskedMetrics(ignore_index=-1)

with torch.no_grad():
    for batch in test_loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        spec_labels = batch["labels_specialist"].to(device)
        sev_labels = batch["labels_severity"].to(device)

        spec_logits, sev_logits = model(input_ids, attention_mask)
        metric_tracker.update(spec_logits, sev_logits, spec_labels, sev_labels)

metrics = metric_tracker.compute(SPECIALIST_CLASSES, SEVERITY_LABELS)
print("\nEvaluation Metrics on Test Subset:")
print(f"  Specialist Macro-F1: {metrics.get('specialist', {}).get('macro_f1', 0.0):.4f}")
print(f"  Severity Macro-F1:   {metrics.get('severity', {}).get('macro_f1', 0.0):.4f}")

print("\n" + "=" * 60)
print("SMOKE TEST STATUS: SUCCESS")
print("=" * 60)
