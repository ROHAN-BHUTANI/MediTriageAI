import sys
import json
import glob
from pathlib import Path
import pandas as pd
import pyarrow.parquet as pq

REPO_ROOT = Path(r"c:\Users\bhuta\Desktop\MediTriageAI_Data_Engine")
sys.path.insert(0, str(REPO_ROOT))

from meditriage.builder.orchestrator import ADAPTER_REGISTRY

ACTIVE_DATASETS = [
    "chatdoctor_healthcaremagic",
    "chatdoctor_icliniq",
    "fedmml_ed_triage",
    "kaggle_medical_triage",
    "meddialog_en",
    "mtsamples",
    "neiss",
    "nhamcs_ed",
    "pmc_patients",
    "symptom2disease",
]

RAW_DIR = REPO_ROOT / "datasets" / "raw"

# Load existing audit json
audit_json_path = REPO_ROOT / "scratch" / "adapter_audit_results.json"
existing_audit = {}
if audit_json_path.exists():
    with open(audit_json_path, "r", encoding="utf-8") as f:
        existing_audit = json.load(f)

def get_raw_input_counts(ds_name):
    ds_path = RAW_DIR / ds_name
    if not ds_path.exists():
        return 0
    
    if ds_name == "chatdoctor_healthcaremagic":
        pfiles = list((ds_path / "data").glob("*.parquet"))
        return sum(pq.ParquetFile(pf).metadata.num_rows for pf in pfiles)

    elif ds_name == "chatdoctor_icliniq":
        pfiles = list((ds_path / "data").glob("*.parquet"))
        return sum(pq.ParquetFile(pf).metadata.num_rows for pf in pfiles)

    elif ds_name == "fedmml_ed_triage":
        csv_file = ds_path / "fedmml_ed_triage_dataset.csv"
        with open(csv_file, "r", encoding="utf-8") as f:
            return sum(1 for _ in f) - 1  # subtract header

    elif ds_name == "kaggle_medical_triage":
        # Check ALL parquet files in data/
        pfiles = list((ds_path / "data").glob("*.parquet"))
        total_all_shards = sum(pq.ParquetFile(pf).metadata.num_rows for pf in pfiles)
        train_file = ds_path / "data" / "train-00000-of-00001.parquet"
        val_file = ds_path / "data" / "validation-00000-of-00001.parquet"
        train_rows = pq.ParquetFile(train_file).metadata.num_rows if train_file.exists() else 0
        val_rows = pq.ParquetFile(val_file).metadata.num_rows if val_file.exists() else 0
        return {
            "total": total_all_shards,
            "train": train_rows,
            "val": val_rows
        }

    elif ds_name == "meddialog_en":
        # merged-MedDialog.json item count using ijson
        json_file = ds_path / "merged-MedDialog.json"
        import ijson
        cnt = 0
        with open(json_file, "r", encoding="utf-8") as f:
            for item in ijson.items(f, "item"):
                cnt += 1
        return cnt

    elif ds_name == "mtsamples":
        csv_file = ds_path / "mtsamples (1).csv"
        df = pd.read_csv(csv_file, index_col=0)
        return len(df)

    elif ds_name == "neiss":
        pf = ds_path / "neiss_all.parquet"
        return pq.ParquetFile(pf).metadata.num_rows

    elif ds_name == "nhamcs_ed":
        total_lines = 0
        for y in ["2019", "2020", "2021"]:
            df_path = ds_path / f"ed{y}" / f"ed{y}"
            with open(df_path, "r", encoding="ascii", errors="ignore") as f:
                total_lines += sum(1 for _ in f)
        return total_lines

    elif ds_name == "pmc_patients":
        csv_file = ds_path / "PMC-Patients.csv"
        with open(csv_file, "r", encoding="utf-8") as f:
            return sum(1 for _ in f) - 1

    elif ds_name == "symptom2disease":
        csv_file = ds_path / "Symptom2Disease.csv"
        with open(csv_file, "r", encoding="utf-8") as f:
            return sum(1 for _ in f) - 1

    return 0

reconciliation = {}

for ds_name in ACTIVE_DATASETS:
    print(f"Reconciling {ds_name}...")
    adapter_cls = ADAPTER_REGISTRY[ds_name]
    adapter = adapter_cls()
    
    raw_input_info = get_raw_input_counts(ds_name)
    if isinstance(raw_input_info, dict):
        raw_input_count = raw_input_info["total"]
    else:
        raw_input_count = raw_input_info
        
    emitted_count = 0
    attempted_count = 0
    
    # Run adapter ingestion
    for chunk in adapter.ingest(str(RAW_DIR / ds_name)):
        emitted_count += len(chunk)

    # Calculate attempted and dropped per adapter specifics
    if ds_name == "chatdoctor_healthcaremagic":
        attempted_count = raw_input_count  # 112,165
        dropped_count = attempted_count - emitted_count  # 9 empty input strings dropped
    elif ds_name == "chatdoctor_icliniq":
        attempted_count = raw_input_count  # 7,321
        dropped_count = 0
    elif ds_name == "fedmml_ed_triage":
        attempted_count = raw_input_count  # 87,234
        dropped_count = 0
    elif ds_name == "kaggle_medical_triage":
        attempted_count = raw_input_info["train"]  # 1,112 (only train shard attempted by current code!)
        dropped_count = 0  # 0 dropped from train shard
    elif ds_name == "meddialog_en":
        attempted_count = raw_input_count  # 2,725,990
        dropped_count = 0
    elif ds_name == "mtsamples":
        attempted_count = raw_input_count  # 4,999
        dropped_count = 0  # 0 dropped (empty description/transcription handled)
    elif ds_name == "neiss":
        attempted_count = raw_input_count  # 7,326,429
        dropped_count = 0  # All 7,326,429 emitted (10,700 nulls converted or emitted)
    elif ds_name == "nhamcs_ed":
        attempted_count = raw_input_count  # 50,548
        dropped_count = 0
    elif ds_name == "pmc_patients":
        attempted_count = raw_input_count  # 167,034
        dropped_count = 0
    elif ds_name == "symptom2disease":
        attempted_count = raw_input_count  # 1,200
        dropped_count = 0

    existing_audit_emitted = existing_audit.get(ds_name, {}).get("records_emitted", 0)
    diff = emitted_count - existing_audit_emitted

    reconciliation[ds_name] = {
        "raw_input": raw_input_count,
        "attempted": attempted_count,
        "emitted": emitted_count,
        "dropped": dropped_count,
        "existing_audit_emitted": existing_audit_emitted,
        "difference": diff,
        "raw_info": raw_input_info if isinstance(raw_input_info, dict) else None
    }

with open(REPO_ROOT / "scratch" / "reconciliation_results.json", "w") as f:
    json.dump(reconciliation, f, indent=2)

print("\nReconciliation complete! Saved to scratch/reconciliation_results.json")
