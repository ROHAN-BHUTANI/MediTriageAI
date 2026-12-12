"""Inspect checkpoint metadata WITHOUT loading model weights to GPU."""
import sys, json, hashlib
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import torch

ckpt_path = REPO / "results" / "emergent_path_triage" / "checkpoint.pt"

print(f"Loading checkpoint metadata from: {ckpt_path}")
print(f"File size: {ckpt_path.stat().st_size:,} bytes")

# Load on CPU only
ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

print(f"\nCheckpoint type: {type(ckpt)}")
if isinstance(ckpt, dict):
    print(f"\nTop-level keys: {sorted(ckpt.keys())}")
    
    # Print non-tensor metadata
    for k, v in sorted(ckpt.items()):
        if k in ("state_dict", "model_state_dict", "optimizer_state_dict", 
                 "scheduler_state_dict", "scaler_state_dict", "rng_states"):
            if isinstance(v, dict):
                print(f"\n{k}: dict with {len(v)} keys")
                # Print first 5 key names
                sample_keys = list(v.keys())[:5]
                for sk in sample_keys:
                    val = v[sk]
                    if hasattr(val, 'shape'):
                        print(f"  {sk}: tensor shape={val.shape}, dtype={val.dtype}")
                    else:
                        print(f"  {sk}: {type(val).__name__}")
                if len(v) > 5:
                    print(f"  ... and {len(v) - 5} more keys")
            else:
                print(f"\n{k}: {type(v).__name__}")
        elif k == "config":
            print(f"\n{k}: {type(v)}")
            if hasattr(v, '__dict__'):
                for ck, cv in vars(v).items():
                    print(f"  {ck}: {cv}")
            elif isinstance(v, dict):
                for ck, cv in v.items():
                    print(f"  {ck}: {cv}")
            else:
                print(f"  {v}")
        else:
            print(f"\n{k}: {v}")
else:
    print("Checkpoint is not a dict — it's a raw state_dict")

print("\n=== Done ===")
