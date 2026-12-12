"""Step 5G: Exact GradScaler + Two-Batch Accumulation Forensic Diagnostic."""
import sys
import torch
from pathlib import Path
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config_manager import TrainingConfig
from src.dataset import MediTriageDataset, load_split_rows
from src.model import MediTriageTransformer, JointLoss
from models.emergent_path_triage.hooks import apply_loss_hook

device_type = "cuda" if torch.cuda.is_available() else "cpu"
device = torch.device(device_type)

print("=" * 70)
print("MEDITRIAGEAI STEP 5G FORENSIC DIAGNOSTIC")
print("=" * 70)
print(f"TORCH VERSION : {torch.__version__}")
print(f"CUDA AVAILABLE: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA VERSION  : {torch.version.cuda}")
    print(f"GPU DEVICE    : {torch.cuda.get_device_name(0)}")
else:
    print("DEVICE        : CPU (Running CPU equivalent of autocast/scaler checks)")
print("=" * 70)

# 1. Load config and data
config = TrainingConfig.from_yaml("configs/production_xlm_roberta.yaml")
dataset_path = Path("meditriage/data/canonical/v1.0.0/dataset.parquet")

train_rows = load_split_rows(dataset_path, "train", max_rows=128)
tokenizer = AutoTokenizer.from_pretrained(config.encoder_model)
train_ds = MediTriageDataset(train_rows, tokenizer, max_length=128)

loader = DataLoader(
    train_ds,
    batch_size=config.batch_size,
    shuffle=False,
    num_workers=0,
    pin_memory=False,
)

def build_model_and_opt():
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)
    encoder = AutoModel.from_pretrained(config.encoder_model)
    model = MediTriageTransformer(encoder).to(device)
    
    encoder_params = []
    head_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "encoder" in name:
            encoder_params.append(param)
        else:
            head_params.append(param)
            
    optimizer = torch.optim.AdamW(
        [
            {"params": encoder_params, "lr": config.encoder_lr, "initial_lr": config.encoder_lr},
            {"params": head_params, "lr": config.learning_rate, "initial_lr": config.learning_rate},
        ],
        weight_decay=config.weight_decay,
    )
    return model, optimizer

print("\n--- SECTION 3: EXACT TWO-BATCH LOOP WITH GRADSCALER (FP16) ---")
from torch.amp import GradScaler, autocast

model, optimizer = build_model_and_opt()
use_scaler = torch.cuda.is_available()
scaler = GradScaler(device=device_type, enabled=use_scaler)

print(f"SCALER ENABLED      : {use_scaler}")
print(f"SCALER INITIAL SCALE: {scaler.get_scale() if use_scaler else 'N/A'}")

batches = list(loader)[:2]

for step, batch in enumerate(batches):
    input_ids = batch["input_ids"].to(device)
    attention_mask = batch["attention_mask"].to(device)
    labels_spec = batch["labels_specialist"].to(device)
    labels_sev = batch["labels_severity"].to(device)

    with autocast(device_type=device_type, enabled=torch.cuda.is_available()):
        spec_logits, sev_logits = model(input_ids, attention_mask)
        loss_fn = JointLoss()
        loss_dict = apply_loss_hook(
            model,
            spec_logits,
            sev_logits,
            labels_spec,
            labels_sev,
            loss_fn,
        )
        raw_loss = loss_dict["joint_loss"]
        loss = raw_loss / config.gradient_accumulation

    print(f"\n[Step {step}] Batch size: {len(input_ids)}")
    print(f"  raw_loss: {raw_loss.item():.6f}, divided_loss: {loss.item():.6f}")
    print(f"  finite(spec_logits): {torch.isfinite(spec_logits).all().item()}")
    print(f"  finite(sev_logits) : {torch.isfinite(sev_logits).all().item()}")
    print(f"  finite(raw_loss)   : {torch.isfinite(raw_loss).item()}")
    print(f"  finite(loss)       : {torch.isfinite(loss).item()}")
    if use_scaler:
        print(f"  scaler.get_scale() : {scaler.get_scale()}")

    scaled_loss = scaler.scale(loss)
    print(f"  scaled_loss: {scaled_loss.item():.6f}, finite: {torch.isfinite(scaled_loss).item()}")

    scaled_loss.backward()

    # Pre-unscale inspection
    params_with_grad = [p for p in model.parameters() if p.grad is not None]
    nan_grads_pre = sum(1 for p in params_with_grad if torch.isnan(p.grad).any())
    inf_grads_pre = sum(1 for p in params_with_grad if torch.isinf(p.grad).any())
    max_abs_pre = max(p.grad.abs().max().item() for p in params_with_grad)
    finite_grads = [p.grad[torch.isfinite(p.grad)] for p in params_with_grad]
    max_finite_pre = max(g.abs().max().item() for g in finite_grads if g.numel() > 0)
    exceeds_65504 = any((p.grad.abs() > 65504).any().item() for p in params_with_grad)
    exceeds_65536 = any((p.grad.abs() > 65536).any().item() for p in params_with_grad)

    print(f"  PRE-UNSCALE : total params with grad: {len(params_with_grad)}")
    print(f"  PRE-UNSCALE : NaN grad tensors: {nan_grads_pre}, Inf grad tensors: {inf_grads_pre}")
    print(f"  PRE-UNSCALE : max abs grad: {max_abs_pre:.6e}, max finite grad: {max_finite_pre:.6e}")
    print(f"  PRE-UNSCALE : exceeds 65504: {exceeds_65504}, exceeds 65536: {exceeds_65536}")

    if use_scaler:
        scaler.unscale_(optimizer)

    nan_grads_post = sum(1 for p in params_with_grad if torch.isnan(p.grad).any())
    inf_grads_post = sum(1 for p in params_with_grad if torch.isinf(p.grad).any())
    max_abs_post = max(p.grad.abs().max().item() for p in params_with_grad)
    total_norm = torch.norm(torch.stack([torch.norm(p.grad.detach(), 2) for p in params_with_grad]), 2).item()

    print(f"  POST-UNSCALE: NaN grad tensors: {nan_grads_post}, Inf grad tensors: {inf_grads_post}")
    print(f"  POST-UNSCALE: max abs grad: {max_abs_post:.6e}, total norm: {total_norm:.6f}")
    print(f"  POST-UNSCALE: all gradients finite: {nan_grads_post == 0 and inf_grads_post == 0}")

print("\n--- SECTION 4: EXACT TWO-BATCH LOOP WITHOUT GRADSCALER ---")
model_no_scale, optimizer_no_scale = build_model_and_opt()
for step, batch in enumerate(batches):
    input_ids = batch["input_ids"].to(device)
    attention_mask = batch["attention_mask"].to(device)
    labels_spec = batch["labels_specialist"].to(device)
    labels_sev = batch["labels_severity"].to(device)

    with autocast(device_type=device_type, enabled=torch.cuda.is_available()):
        spec_logits, sev_logits = model_no_scale(input_ids, attention_mask)
        loss_fn = JointLoss()
        loss_dict = apply_loss_hook(
            model_no_scale,
            spec_logits,
            sev_logits,
            labels_spec,
            labels_sev,
            loss_fn,
        )
        loss = loss_dict["joint_loss"] / config.gradient_accumulation

    loss.backward()

    params_with_grad = [p for p in model_no_scale.parameters() if p.grad is not None]
    nan_grads = sum(1 for p in params_with_grad if torch.isnan(p.grad).any())
    inf_grads = sum(1 for p in params_with_grad if torch.isinf(p.grad).any())
    max_abs = max(p.grad.abs().max().item() for p in params_with_grad)
    total_norm = torch.norm(torch.stack([torch.norm(p.grad.detach(), 2) for p in params_with_grad]), 2).item()
    print(f"[Step {step} No Scaler] NaN: {nan_grads}, Inf: {inf_grads}, max abs: {max_abs:.6e}, total norm: {total_norm:.6f}")

print("\n--- SECTION 5: BF16 + GRADSCALER LOOP ---")
model_bf16, optimizer_bf16 = build_model_and_opt()
scaler_bf16 = GradScaler(device=device_type, enabled=use_scaler)
for step, batch in enumerate(batches):
    input_ids = batch["input_ids"].to(device)
    attention_mask = batch["attention_mask"].to(device)
    labels_spec = batch["labels_specialist"].to(device)
    labels_sev = batch["labels_severity"].to(device)

    with autocast(device_type=device_type, dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
        spec_logits, sev_logits = model_bf16(input_ids, attention_mask)
        loss_fn = JointLoss()
        loss_dict = apply_loss_hook(
            model_bf16,
            spec_logits,
            sev_logits,
            labels_spec,
            labels_sev,
            loss_fn,
        )
        loss = loss_dict["joint_loss"] / config.gradient_accumulation

    scaled_loss = scaler_bf16.scale(loss)
    scaled_loss.backward()
    if use_scaler:
        scaler_bf16.unscale_(optimizer_bf16)

    params_with_grad = [p for p in model_bf16.parameters() if p.grad is not None]
    nan_grads = sum(1 for p in params_with_grad if torch.isnan(p.grad).any())
    inf_grads = sum(1 for p in params_with_grad if torch.isinf(p.grad).any())
    max_abs = max(p.grad.abs().max().item() for p in params_with_grad)
    total_norm = torch.norm(torch.stack([torch.norm(p.grad.detach(), 2) for p in params_with_grad]), 2).item()
    print(f"[Step {step} BF16] NaN: {nan_grads}, Inf: {inf_grads}, max abs: {max_abs:.6e}, total norm: {total_norm:.6f}")

print("\n--- SECTION 7: SCHEDULER & LR DIAGNOSTIC ---")
from torch.optim.lr_scheduler import LambdaLR
import math

model_sched, opt_sched = build_model_and_opt()
print(f"Optimizer initial param group LRs: {[g['lr'] for g in opt_sched.param_groups]}")

total_steps = 100
warmup_steps = int(total_steps * config.warmup_ratio)

def lr_lambda(current_step: int):
    if current_step < warmup_steps:
        return float(current_step) / float(max(1, warmup_steps))
    progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

scheduler = LambdaLR(opt_sched, lr_lambda=lr_lambda)
print(f"Scheduler last_epoch: {scheduler.last_epoch}")
print(f"Scheduler get_last_lr(): {scheduler.get_last_lr()}")
print(f"Optimizer param-group LRs after scheduler init: {[g['lr'] for g in opt_sched.param_groups]}")

print("\n" + "=" * 70)
print("FINAL DIAGNOSTIC SUMMARY")
print("=" * 70)
