import sys
import json
import hashlib
from pathlib import Path
from collections import defaultdict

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

# We'll use md5 hash (16 bytes hex) of exact raw_text string to track seen texts across datasets
seen_hash_to_source = {}
cross_duplicates = defaultdict(lambda: defaultdict(int))

total_cross_dups = 0

print("Calculating cross-dataset duplicates...")

for ds_name in ACTIVE_DATASETS:
    adapter_cls = ADAPTER_REGISTRY[ds_name]
    adapter = adapter_cls()
    raw_path = RAW_DIR / ds_name
    
    count = 0
    for chunk in adapter.ingest(str(raw_path)):
        text_col = "raw_text" if "raw_text" in chunk.columns else "text"
        if text_col not in chunk.columns:
            continue
        
        for t in chunk[text_col].dropna():
            t_str = str(t).strip()
            if not t_str:
                continue
            
            h = hashlib.md5(t_str.encode('utf-8')).hexdigest()
            if h in seen_hash_to_source:
                first_ds = seen_hash_to_source[h]
                if first_ds != ds_name:
                    cross_duplicates[ds_name][first_ds] += 1
                    total_cross_dups += 1
            else:
                seen_hash_to_source[h] = ds_name
            count += 1
    print(f"Finished {ds_name} ({count} texts processed)")

print(f"\nTotal cross-dataset duplicates found: {total_cross_dups}")
print("Cross-dataset breakdown:")
for ds, targets in cross_duplicates.items():
    for target_ds, cnt in targets.items():
        print(f"  {ds} has {cnt} duplicates matching prior dataset {target_ds}")

with open(REPO_ROOT / "scratch" / "cross_dataset_dups.json", "w") as f:
    json.dump({"total_cross_duplicates": total_cross_dups, "breakdown": cross_duplicates}, f, indent=2)
