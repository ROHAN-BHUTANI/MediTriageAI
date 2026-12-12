import pandas as pd
from pathlib import Path
from src.dataset import load_split_rows
from scripts.train import _build_split_loader
from transformers import AutoTokenizer

print("=== STEP 1: load_split_rows ===")
dataset_path = Path("meditriage/data/processed/dataset.parquet")

try:
    rows = load_split_rows(dataset_path, "test")
    print(f"Returned rows: {len(rows)}")

    # Calculate distributions from dict rows
    depts = [r.get("department") for r in rows if r.get("department") is not None]
    triages = [r.get("triage_level") for r in rows if r.get("triage_level") is not None]

    print("\nDepartment distribution:")
    dept_counts = pd.Series(depts).value_counts()
    print(dept_counts if not dept_counts.empty else "None")

    print("\nSeverity distribution:")
    triage_counts = pd.Series(triages).value_counts()
    print(triage_counts if not triage_counts.empty else "None")

    print("\n=== STEP 2: _build_split_loader ===")
    tokenizer = AutoTokenizer.from_pretrained("roberta-base")
    loader = _build_split_loader(rows, tokenizer, 64, 32, is_train=False, max_rows=None)

    print(f"Dataset length: {len(loader.dataset)}")
    print(f"Sampler length: {len(loader.sampler)}")
    print(f"Batch count: {len(loader)}")

except Exception as e:
    print(f"Error: {e}")
