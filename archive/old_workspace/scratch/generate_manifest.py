"""Generate the post-training reproducibility manifest with SHA256 hashes."""
import sys, json, hashlib, platform, subprocess
from pathlib import Path
from datetime import datetime, timezone

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

def sha256_file(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(8192 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()

# File hashes
files_to_hash = {
    "dataset.parquet": REPO / "meditriage" / "data" / "processed" / "dataset.parquet",
    "checkpoint.pt": REPO / "results" / "emergent_path_triage" / "checkpoint.pt",
    "best_model.pt": REPO / "results" / "emergent_path_triage" / "best_model.pt",
    "checkpoint_latest.pt": REPO / "results" / "emergent_path_triage" / "checkpoint_latest.pt",
    "epoch_metrics.json": REPO / "results" / "emergent_path_triage" / "epoch_metrics.json",
    "epoch_metrics.csv": REPO / "results" / "emergent_path_triage" / "epoch_metrics.csv",
    "history.csv": REPO / "results" / "emergent_path_triage" / "history.csv",
    "summary.md": REPO / "results" / "emergent_path_triage" / "summary.md",
    "training.log": REPO / "results" / "emergent_path_triage" / "training.log",
    "metrics.json": REPO / "results" / "emergent_path_triage" / "metrics.json",
    "dashboard_results.json": REPO / "dashboard_web" / "data" / "results.json",
}

print("Computing file hashes...")
file_hashes = {}
for name, path in files_to_hash.items():
    print(f"  {name}: ", end="", flush=True)
    h = sha256_file(path)
    if h:
        print(f"{h[:16]}...")
        file_hashes[name] = {
            "sha256": h,
            "size_bytes": path.stat().st_size,
            "last_modified": datetime.fromtimestamp(
                path.stat().st_mtime, tz=timezone.utc
            ).isoformat(),
            "present": True,
        }
    else:
        print("NOT FOUND (DGX-only)")
        file_hashes[name] = {"sha256": None, "present": False}

# Git info
def git_cmd(args):
    try:
        return subprocess.check_output(["git"] + args, cwd=str(REPO), text=True).strip()
    except Exception:
        return "unknown"

git_head = git_cmd(["rev-parse", "HEAD"])
git_origin = git_cmd(["rev-parse", "origin/training-pipeline"])
git_branch = git_cmd(["rev-parse", "--abbrev-ref", "HEAD"])
git_dirty = git_cmd(["status", "--porcelain"])

# Environment info
import torch
try:
    import transformers
    transformers_version = transformers.__version__
except ImportError:
    transformers_version = "not installed"

manifest = {
    "manifest_version": "1.0",
    "generated_at": datetime.now(timezone.utc).isoformat(),
    "generated_on": "Windows local workspace",
    "git": {
        "head": git_head,
        "origin_training_pipeline": git_origin,
        "branch": git_branch,
        "working_tree_clean": len(git_dirty) == 0,
        "dirty_files": git_dirty.split("\n") if git_dirty else [],
    },
    "environment": {
        "python_version": platform.python_version(),
        "pytorch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda if torch.cuda.is_available() else None,
        "gpu_model": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "transformers_version": transformers_version,
        "os": platform.platform(),
    },
    "file_hashes": file_hashes,
    "training_run": {
        "experiment_id": "E-PATH-CO-REASON",
        "model": "EmergentPathTriageModel",
        "backbone": "xlm-roberta-base",
        "epochs": 10,
        "batch_size": 32,
        "max_rows": None,
        "seed": 1337,
        "reported_batches_per_epoch": 255015,
        "reported_global_steps": 2550150,
        "reported_final_train_loss": 0.1010,
        "reported_best_eval_metric": 0.8511,
        "training_machine": "DGX",
        "note": "Production training was performed on DGX workspace. Production checkpoints (best_model.pt, checkpoint_latest.pt) and epoch metrics are on DGX only.",
    },
    "dataset": {
        "path": "meditriage/data/processed/dataset.parquet",
        "raw_rows": 10230264,
        "validated_rows": 10208274,
        "dropped_rows": 21990,
        "train_validated": 8165661,
        "val_validated": 1021847,
        "test_validated": 1020766,
        "specialist_classes": 13,
        "severity_classes": 5,
        "severity_labeled_rows": 112598,
        "languages": ["en", "hi-en"],
        "dataset_sources": [
            "neiss", "meddialog_en", "pmc_patients",
            "chatdoctor_healthcaremagic", "fedmml_ed_triage",
            "nhamcs_ed", "l3cube_code_mixed", "medqa_usmle",
            "chatdoctor_icliniq", "mtsamples", "symptom2disease",
        ],
    },
    "bugs_fixed": {
        "val_loss_propagation": {
            "commit": "48e477fa624f954e65d3a77dee49ceb49a5b5b37",
            "file": "meditriage/training/trainer.py",
            "description": "eval_loss was discarded when compute_all_metrics() overwrote the metrics dict",
            "affects_weights": False,
        },
        "dashboard_dataset_stats": {
            "commit": "pending",
            "file": "scripts/export_dashboard_data.py",
            "description": "dataset_statistics() used legacy CSV path instead of production parquet",
            "affects_weights": False,
        },
    },
    "limitations": [
        "Production checkpoint SHA256 verification requires DGX access",
        "Per-epoch history cross-check requires DGX artifacts",
        "Independent test evaluation requires DGX GPU + production checkpoint",
        "Local metrics.json contains stale 800-row smoke test results",
        "Val loss for historical run cannot be reconstructed without rerunning validation",
    ],
}

output_path = REPO / "results" / "emergent_path_triage" / "post_training_manifest.json"
with open(output_path, "w", encoding="utf-8") as f:
    json.dump(manifest, f, indent=2, default=str)

print(f"\nManifest written to: {output_path}")
print(f"Git HEAD: {git_head}")
print(f"Git origin: {git_origin}")
print(f"Match: {git_head == git_origin}")
