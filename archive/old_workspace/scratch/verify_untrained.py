import torch
from pathlib import Path
import math

ckpt_path = Path("c:/Users/bhuta/Desktop/MediTriageAI_Data_Engine/results/emergent_path_triage/checkpoint.pt")
checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)

print("=== Checkpoint Keys ===")
for k in checkpoint.keys():
    if k not in ["state_dict", "model_state_dict"]:
        print(f"{k}: {checkpoint[k]}")
    else:
        print(f"{k}: <tensors>")

print("\n=== Classifier Head Weights Analysis ===")
state_dict = checkpoint["model_state_dict"]
classifier_keys = [k for k in state_dict.keys() if 'classifier' in k and 'weight' in k]

for k in classifier_keys:
    tensor = state_dict[k].float()
    mean = tensor.mean().item()
    std = tensor.std().item()
    min_val = tensor.min().item()
    max_val = tensor.max().item()
    l2_norm = torch.norm(tensor).item()
    
    # Expected Kaiming Uniform std for linear layers: sqrt(1 / fan_in)
    fan_in = tensor.shape[1] if tensor.dim() == 2 else tensor.shape[0]
    expected_std = math.sqrt(1.0 / fan_in)
    
    print(f"\n{k} (Shape: {list(tensor.shape)})")
    print(f"  Mean: {mean:.6f}")
    print(f"  Std:  {std:.6f} (Expected Kaiming: ~{expected_std:.6f})")
    print(f"  Min:  {min_val:.6f}")
    print(f"  Max:  {max_val:.6f}")
    print(f"  L2 Norm: {l2_norm:.6f}")
    
    if abs(std - expected_std) < (expected_std * 0.2):
        print("  -> STATISTICAL MATCH: Weights closely match PyTorch default initialization (untrained).")
    elif std < 1e-4:
        print("  -> STATISTICAL MATCH: Weights are zeroed or collapsed.")
    else:
        print("  -> STATISTICAL DEVIATION: Weights appear to have drifted from default initialization.")

print("\n=== Comparing with other checkpoints ===")
result_dir = Path("c:/Users/bhuta/Desktop/MediTriageAI_Data_Engine/results/emergent_path_triage")
checkpoints = list(result_dir.glob("*.pt"))
print(f"Found checkpoints: {[c.name for c in checkpoints]}")
