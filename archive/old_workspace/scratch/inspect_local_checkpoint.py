import torch, json
from pathlib import Path

ckpt_path = Path("results/emergent_path_triage/checkpoint.pt")
print(f"Loading {ckpt_path}...")
state = torch.load(ckpt_path, map_location="cpu")
print("Top-level keys in checkpoint:", list(state.keys()))

for k in state.keys():
    if k != "model_state_dict" and k != "optimizer_state_dict":
        v = state[k]
        if isinstance(v, dict):
            print(f"\nSub-keys in '{k}': {list(v.keys())}")
        else:
            print(f"  {k}: {type(v)} -> {v}")

if "config" in state:
    cfg = state["config"]
    print("\nConfig attributes:")
    for attr in dir(cfg):
        if not attr.startswith("_"):
            try:
                print(f"  {attr}: {getattr(cfg, attr)}")
            except Exception:
                pass
