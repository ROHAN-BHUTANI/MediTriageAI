import torch
from pathlib import Path
import json
import pandas as pd
import sys
import numpy as np
from collections import Counter

REPO_ROOT = Path("c:/Users/bhuta/Desktop/MediTriageAI_Data_Engine")
sys.path.insert(0, str(REPO_ROOT))
from src.model import SPECIALIST_CLASSES, SEVERITY_LABELS

def investigate():
    print("="*50)
    print("STEP 1: CHECKPOINT INSPECTION")
    ckpt_path = REPO_ROOT / "results/emergent_path_triage/checkpoint.pt"
    if not ckpt_path.exists():
        print(f"ERROR: Checkpoint not found at {ckpt_path}")
        return
        
    try:
        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    except Exception as e:
        print(f"Error loading checkpoint: {e}")
        return

    # Print keys
    print(f"Checkpoint keys: {list(checkpoint.keys())}")
    
    epoch = checkpoint.get("epoch", "N/A")
    step = checkpoint.get("global_step", "N/A")
    best_metrics = checkpoint.get("best_metrics", "N/A")
    config = checkpoint.get("config", "N/A")
    has_optimizer = "optimizer_state_dict" in checkpoint
    
    print(f"Epoch: {epoch}")
    print(f"Global Step: {step}")
    print(f"Best metrics: {best_metrics}")
    print(f"Has optimizer state: {has_optimizer}")
    if isinstance(config, dict):
        print("Config variables:")
        for k, v in config.items():
            print(f"  {k}: {v}")

    print("\n" + "="*50)
    print("STEP 2: LABEL CONSISTENCY")
    print(f"Codebase Specialist Classes ({len(SPECIALIST_CLASSES)}): {SPECIALIST_CLASSES}")
    print(f"Codebase Severity Labels ({len(SEVERITY_LABELS)}): {SEVERITY_LABELS}")
    
    print("\n" + "="*50)
    print("STEP 3 & 4: PREDICTIONS INSPECTION")
    # check analysis folder
    pred_path = REPO_ROOT / "results/emergent_path_triage/predictions.csv"
    if not pred_path.exists():
        pred_path = REPO_ROOT / "results/emergent_path_triage/analysis/predictions.csv"
        
    if pred_path.exists():
        df = pd.read_csv(pred_path)
        print(f"Loaded {len(df)} predictions from {pred_path.name}")
        
        # Distributions
        spec_pred_dist = df['predicted_department'].value_counts()
        print("\nSpecialist Prediction Distribution:")
        print(spec_pred_dist.head())
        
        spec_true_dist = df['ground_truth_department'].value_counts()
        print("\nSpecialist True Distribution:")
        print(spec_true_dist.head())
        
        # Entropy
        if 'department_entropy' in df.columns:
            print(f"\nSpecialist Entropy: mean={df['department_entropy'].mean():.4f}, min={df['department_entropy'].min():.4f}, max={df['department_entropy'].max():.4f}")
            print(f"\nSpecialist Confidence: mean={df['department_confidence'].mean():.4f}")
            
    else:
        print("Predictions file not found!")

    print("\n" + "="*50)
    print("STEP 5: TRAINING HISTORY")
    hist_path = REPO_ROOT / "results/emergent_path_triage/training_history.json"
    if hist_path.exists():
        with open(hist_path) as f:
            hist = json.load(f)
        print("Training History keys:", hist.keys() if isinstance(hist, dict) else type(hist))
        if isinstance(hist, list) and len(hist) > 0:
            print("First epoch metrics:", hist[0])
            print("Last epoch metrics:", hist[-1])
    else:
        print("No training_history.json found.")
        
    metrics_path = REPO_ROOT / "results/emergent_path_triage/metrics.json"
    if metrics_path.exists():
        print("metrics.json exists. Evaluated at:", json.load(open(metrics_path)).get("evaluated_at"))

    print("\n" + "="*50)
    print("STEP 6: CHECKPOINT ARCHITECTURE")
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    
    print("Checking classifier weights:")
    for k in list(state_dict.keys()):
        if "classifier" in k or "head" in k or "specialist" in k or "severity" in k:
            print(f"  {k}: {state_dict[k].shape}")
            # print stats
            tensor = state_dict[k].float()
            print(f"    mean={tensor.mean().item():.4f}, std={tensor.std().item():.4f}, min={tensor.min().item():.4f}, max={tensor.max().item():.4f}")
            if "weight" in k and tensor.std().item() < 1e-6:
                print("    WARNING: Weights are almost perfectly uniform (uninitialized/zeroed?)")
            
if __name__ == "__main__":
    investigate()
