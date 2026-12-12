import os, sys, json
import torch
import numpy as np
from pathlib import Path

REPO_ROOT = Path('.').resolve()
sys.path.insert(0, str(REPO_ROOT))

from src.config_manager import TrainingConfig
import pandas as pd
from src.dataset import MediTriageDataset
from src.schema import validate_and_translate_schema
from torch.utils.data import DataLoader
from src.sampling import create_stratified_subset




from models.emergent_path_triage import EmergentPathTriageModel, EmergentPathTriageConfig
from meditriage.training.metrics import ClinicalMetricsCalculator
from src.metrics import classification_report, compute_macro_f1, compute_ordinal_confusion
from transformers import AutoTokenizer

print("=== RE-EVALUATING EXISTING CHECKPOINT WITH MASKED EVALUATION ===")

ckpt_path = REPO_ROOT / "results" / "emergent_path_triage" / "checkpoint.pt"
if not ckpt_path.exists():
    print(f"Error: {ckpt_path} does not exist.")
    sys.exit(1)

print(f"Loading checkpoint from: {ckpt_path}")
checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)

# Load tokenizer and subset of val data (1000 rows for fast evaluation without full training)
tokenizer = AutoTokenizer.from_pretrained("xlm-roberta-base")
val_df = pd.read_parquet(r"meditriage/data/processed/dataset.parquet")
val_df = val_df[val_df["split"] == "val"]
val_subset = create_stratified_subset(val_df, 1000, label_col="department", seed=42)


val_subset = validate_and_translate_schema(val_subset)


SPECIALIST_CLASSES = [
    "CARDIO_PULM", "ED", "ENT_OPHTHALMO", "GEN_MED", "GI",
    "L3CUBE_CODE_MIXED", "NEURO", "OBGYN", "ONCOLOGY_HEME",
    "ORTHO", "PEDS", "PSYCH", "RENAL_URO", "SURGERY"
]
SEVERITY_LABELS = ["S1", "S2", "S3", "S4", "S5"]

rows = []
for idx, row in val_subset.iterrows():
    dept_val = str(row["department"]) if pd.notna(row["department"]) else None
    triage_val = str(row["triage_level"]) if pd.notna(row["triage_level"]) else None
    dept_id = SPECIALIST_CLASSES.index(dept_val) if dept_val in SPECIALIST_CLASSES else -1
    triage_id = SEVERITY_LABELS.index(triage_val) if triage_val in SEVERITY_LABELS else -1
    rows.append({
        "id": str(row.get("id", str(idx))),
        "split": "val",
        "dataset_source": str(row.get("dataset_source", "unknown")),
        "language": str(row.get("language", "unknown")),
        "text": str(row["raw_text"]),
        "label_specialist_id": dept_id,
        "label_severity_id": triage_id,
    })

val_dataset = MediTriageDataset(rows, tokenizer=tokenizer, max_length=64)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)



# Reconstruct model
model_config = EmergentPathTriageConfig(latent_dim=64)

class TinyConfig:
    hidden_size: int = 768
    num_hidden_layers: int = 12
    num_attention_heads: int = 12
    intermediate_size: int = 3072
    max_position_embeddings: int = 512

model = EmergentPathTriageModel().build(TinyConfig(), triage_config=model_config)

state_dict = checkpoint.get("model_state_dict", checkpoint.get("state_dict", checkpoint))
if "encoder.embeddings.word_embeddings.weight" in state_dict:
    ckpt_vocab_size = state_dict["encoder.embeddings.word_embeddings.weight"].shape[0]
    model.encoder.resize_token_embeddings(ckpt_vocab_size)

model.load_state_dict(state_dict)


model.eval()

all_spec_logits, all_spec_labels = [], []
all_sev_logits, all_sev_labels = [], []

with torch.no_grad():
    for batch in val_loader:
        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]
        outputs = model(input_ids, attention_mask)
        
        # Unpack outputs (EmergentPathTriage returns specialist(13), severity(5))
        if hasattr(outputs, "specialist_logits"):
            spec_logits = outputs.specialist_logits
            sev_logits = outputs.severity_logits
        else:
            spec_logits, sev_logits = outputs[0], outputs[1]

        
        all_spec_logits.append(spec_logits.numpy())
        all_spec_labels.append(batch["labels_specialist"].numpy())
        all_sev_logits.append(sev_logits.numpy())
        all_sev_labels.append(batch["labels_severity"].numpy())

spec_logits_arr = np.concatenate(all_spec_logits, axis=0)
spec_labels_arr = np.concatenate(all_spec_labels, axis=0)
sev_logits_arr = np.concatenate(all_sev_logits, axis=0)
sev_labels_arr = np.concatenate(all_sev_labels, axis=0)

print("\n--- UNMASKED (BEFORE BUG FIX) METRICS ---")
unmasked_spec = ClinicalMetricsCalculator.compute_all_metrics(spec_logits_arr, spec_labels_arr, prefix="specialist", ignore_index=None)
unmasked_sev = ClinicalMetricsCalculator.compute_all_metrics(sev_logits_arr, sev_labels_arr, prefix="severity", ignore_index=None)
print(f"Unmasked Specialist Accuracy : {unmasked_spec['specialist_accuracy']:.4f}")
print(f"Unmasked Specialist Macro F1: {unmasked_spec['specialist_macro_f1']:.4f}")
print(f"Unmasked Severity Accuracy   : {unmasked_sev['severity_accuracy']:.4f}")
print(f"Unmasked Severity Macro F1  : {unmasked_sev['severity_macro_f1']:.4f}")

print("\n--- MASKED (AFTER BUG FIX) METRICS ---")
masked_spec = ClinicalMetricsCalculator.compute_all_metrics(spec_logits_arr, spec_labels_arr, prefix="specialist", ignore_index=-1)
masked_sev = ClinicalMetricsCalculator.compute_all_metrics(sev_logits_arr, sev_labels_arr, prefix="severity", ignore_index=-1)
print(f"Masked Specialist Accuracy   : {masked_spec['specialist_accuracy']:.4f} (Valid N={np.sum(spec_labels_arr != -1)})")
print(f"Masked Specialist Macro F1  : {masked_spec['specialist_macro_f1']:.4f}")
print(f"Masked Severity Accuracy     : {masked_sev['severity_accuracy']:.4f} (Valid N={np.sum(sev_labels_arr != -1)})")
print(f"Masked Severity Macro F1    : {masked_sev['severity_macro_f1']:.4f}")
