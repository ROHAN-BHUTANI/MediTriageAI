import pandas as pd
import torch
import json
import time
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.dataset import load_split_rows, MediTriageDataset

from scripts.evaluate import run_evaluation

# Mock Tokenizer to be ultra fast
class MockTokenizer:
    def __call__(self, text, *args, **kwargs):
        # Return dummy tensors
        return {
            "input_ids": torch.zeros((1, 64), dtype=torch.long),
            "attention_mask": torch.zeros((1, 64), dtype=torch.long)
        }

# Mock Model to be ultra fast
class MockModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.dummy_param = torch.nn.Parameter(torch.zeros(1))
        self.display_name = "Mock Model"
        self.short_name = "mock_model"
        
    def forward(self, input_ids, attention_mask):
        b_size = input_ids.size(0)
        # 13 departments, 5 severities
        spec_logits = torch.zeros((b_size, 13))
        sev_logits = torch.zeros((b_size, 5))
        return spec_logits, sev_logits

class MockConfig:
    model_short_name = "mock_model"
    model_display_name = "Mock Model"
    is_novel_contribution = False

print("=== STEP 1: load_split_rows ===")
t0 = time.time()
dataset_path = Path("meditriage/data/processed/dataset.parquet")
rows = load_split_rows(dataset_path, "test")
print(f"Returned rows: {len(rows)}")

depts = [r.get("label_specialist_id") for r in rows if r.get("label_specialist_id", -1) != -1]
triages = [r.get("label_severity_id") for r in rows if r.get("label_severity_id", -1) != -1]
print(f"Department valid distribution count: {len(depts)}")
print(f"Severity valid distribution count: {len(triages)}")
print(f"Time: {time.time() - t0:.2f}s")

print("\n=== STEP 2: _build_split_loader ===")
t1 = time.time()
tokenizer = MockTokenizer()
# Manually build to avoid real tokenizer overhead if _build_split_loader tries to re-load
dataset = MediTriageDataset(rows, tokenizer, max_length=64)
loader = torch.utils.data.DataLoader(dataset, batch_size=256, num_workers=0)
print(f"Dataset length: {len(loader.dataset)}")
print(f"Batch count: {len(loader)}")
print(f"Time: {time.time() - t1:.2f}s")

print("\n=== STEP 3: evaluate ===")
t2 = time.time()
model = MockModel()
metrics = run_evaluation(model, tokenizer, loader, MockConfig())
print(f"evaluate() returned metrics: n_test_rows = {metrics.get('n_test_rows')}")
print(f"Time: {time.time() - t2:.2f}s")

print("\n=== FINAL REPORT ===")
print(f"1. load_split_rows() row count: {len(rows)}")
print(f"2. DataLoader row count: {len(loader.dataset)}")
print(f"3. evaluate() returned test rows: {metrics.get('n_test_rows')}")
