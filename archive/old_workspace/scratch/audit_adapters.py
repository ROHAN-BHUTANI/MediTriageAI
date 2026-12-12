import os
import sys
import json
import glob
import time
import hashlib
from pathlib import Path
import pandas as pd
import pyarrow.parquet as pq

# Add repo root to path
REPO_ROOT = Path(r"c:\Users\bhuta\Desktop\MediTriageAI_Data_Engine")
sys.path.insert(0, str(REPO_ROOT))

from meditriage.builder.orchestrator import ADAPTER_REGISTRY
from meditriage.builder.config import Config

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

def inspect_raw_files(dataset_name):
    ds_dir = RAW_DIR / dataset_name
    if not ds_dir.exists():
        return {"exists": False, "files": [], "all_paths": []}
    
    all_paths = [p for p in ds_dir.rglob("*") if p.is_file()]
    rel_paths = [str(p.relative_to(ds_dir)) for p in all_paths]
    
    return {
        "exists": True,
        "total_files": len(all_paths),
        "file_list": rel_paths,
        "all_paths": [str(p) for p in all_paths]
    }

def audit_dataset(dataset_name):
    print(f"\n=======================================================")
    print(f"AUDITING DATASET ADAPTER: {dataset_name}")
    print(f"=======================================================")
    
    res = {
        "dataset": dataset_name,
        "init_status": "FAIL",
        "version": None,
        "raw_info": inspect_raw_files(dataset_name),
        "records_attempted": 0,
        "records_emitted": 0,
        "empty_records": 0,
        "malformed_records": 0,
        "exceptions": [],
        "columns_emitted": [],
        "null_counts": {},
        "department_counts": {},
        "triage_counts": {},
        "language_counts": {},
        "intra_duplicates": 0,
        "sample_records": [],
        "suspicious_behaviors": [],
        "raw_vs_adapter": {},
    }
    
    # 1. Adapter Initialization
    try:
        adapter_cls = ADAPTER_REGISTRY.get(dataset_name)
        if adapter_cls is None:
            res["exceptions"].append(f"Adapter class not found in ADAPTER_REGISTRY for {dataset_name}")
            return res
        adapter = adapter_cls()
        res["init_status"] = "PASS"
        res["version"] = adapter.version
    except Exception as e:
        res["exceptions"].append(f"Adapter initialization error: {str(e)}")
        return res

    raw_path = RAW_DIR / dataset_name
    
    # Check specific raw vs adapter file selection per dataset
    file_analysis = {}
    if dataset_name == "chatdoctor_healthcaremagic":
        data_dir = raw_path / "data"
        pfiles = list(data_dir.glob("*.parquet")) if data_dir.exists() else []
        file_analysis["expected"] = "data/*.parquet"
        file_analysis["actual_all_files"] = res["raw_info"]["file_list"]
        file_analysis["adapter_selected"] = [str(p.relative_to(raw_path)) for p in pfiles]
        # Check raw rows
        total_raw_rows = 0
        for pf in pfiles:
            try:
                total_raw_rows += pq.ParquetFile(pf).metadata.num_rows
            except Exception:
                pass
        res["records_attempted"] = total_raw_rows

    elif dataset_name == "chatdoctor_icliniq":
        data_dir = raw_path / "data"
        pfiles = list(data_dir.glob("*.parquet")) if data_dir.exists() else []
        file_analysis["expected"] = "data/*.parquet"
        file_analysis["actual_all_files"] = res["raw_info"]["file_list"]
        file_analysis["adapter_selected"] = [str(p.relative_to(raw_path)) for p in pfiles]
        total_raw_rows = 0
        for pf in pfiles:
            try:
                total_raw_rows += pq.ParquetFile(pf).metadata.num_rows
            except Exception:
                pass
        res["records_attempted"] = total_raw_rows

    elif dataset_name == "fedmml_ed_triage":
        csv_file = raw_path / "fedmml_ed_triage_dataset.csv"
        file_analysis["expected"] = "fedmml_ed_triage_dataset.csv"
        file_analysis["actual_all_files"] = res["raw_info"]["file_list"]
        file_analysis["adapter_selected"] = [str(csv_file.relative_to(raw_path))] if csv_file.exists() else []
        if csv_file.exists():
            try:
                with open(csv_file, 'r', encoding='utf-8') as f:
                    res["records_attempted"] = sum(1 for _ in f) - 1
            except Exception:
                pass

    elif dataset_name == "kaggle_medical_triage":
        file_analysis["expected"] = "medical_data.json OR triage.csv OR *.parquet"
        file_analysis["actual_all_files"] = res["raw_info"]["file_list"]
        file_analysis["adapter_selected"] = []
        json_path = raw_path / "medical_data.json"
        csv_path = raw_path / "triage.csv"
        parquet_files = list(raw_path.rglob("*.parquet"))
        if json_path.exists():
            file_analysis["adapter_selected"].append(str(json_path.relative_to(raw_path)))
        elif csv_path.exists():
            file_analysis["adapter_selected"].append(str(csv_path.relative_to(raw_path)))
        elif parquet_files:
            file_analysis["adapter_selected"].append(str(parquet_files[0].relative_to(raw_path)))
            if len(parquet_files) > 1:
                res["suspicious_behaviors"].append(f"Adapter found {len(parquet_files)} parquet files but only reads parquet_files[0]!")

    elif dataset_name == "meddialog_en":
        file_analysis["expected"] = "wangrongsheng/MedDialog-1.1M json OR jsonl OR parquet"
        file_analysis["actual_all_files"] = res["raw_info"]["file_list"]
        # Look at adapter logic
        json_files = sorted(raw_path.rglob("*.json"), key=lambda f: f.stat().st_size, reverse=True)
        json_files = [f for f in json_files if f.name not in ("SOURCE_URL.txt", "metadata.json", "dataset_info.json") and ".cache" not in str(f)]
        file_analysis["adapter_selected"] = [str(f.relative_to(raw_path)) for f in json_files]

    elif dataset_name == "mtsamples":
        file_analysis["expected"] = "mtsamples (1).csv OR mtsamples.csv OR train.jsonl"
        file_analysis["actual_all_files"] = res["raw_info"]["file_list"]
        csv1 = raw_path / "mtsamples (1).csv"
        csv2 = raw_path / "mtsamples.csv"
        jl = raw_path / "train.jsonl"
        selected = csv1 if csv1.exists() else (csv2 if csv2.exists() else (jl if jl.exists() else None))
        file_analysis["adapter_selected"] = [str(selected.relative_to(raw_path))] if selected else []

    elif dataset_name == "neiss":
        file_analysis["expected"] = "neiss_all.parquet"
        file_analysis["actual_all_files"] = res["raw_info"]["file_list"]
        pq_path = raw_path / "neiss_all.parquet"
        file_analysis["adapter_selected"] = [str(pq_path.relative_to(raw_path))] if pq_path.exists() else []
        if pq_path.exists():
            try:
                res["records_attempted"] = pq.ParquetFile(pq_path).metadata.num_rows
            except Exception:
                pass

    elif dataset_name == "nhamcs_ed":
        file_analysis["expected"] = "ed2019/ed2019, ed2020/ed2020, ed2021/ed2021"
        file_analysis["actual_all_files"] = res["raw_info"]["file_list"]
        sel = []
        for y in ["2019", "2020", "2021"]:
            df_path = raw_path / f"ed{y}" / f"ed{y}"
            if df_path.exists():
                sel.append(str(df_path.relative_to(raw_path)))
        file_analysis["adapter_selected"] = sel

    elif dataset_name == "pmc_patients":
        file_analysis["expected"] = "PMC-Patients.csv"
        file_analysis["actual_all_files"] = res["raw_info"]["file_list"]
        csv_p = raw_path / "PMC-Patients.csv"
        file_analysis["adapter_selected"] = [str(csv_p.relative_to(raw_path))] if csv_p.exists() else []
        if csv_p.exists():
            try:
                with open(csv_p, 'r', encoding='utf-8') as f:
                    res["records_attempted"] = sum(1 for _ in f) - 1
            except Exception:
                pass

    elif dataset_name == "symptom2disease":
        file_analysis["expected"] = "Symptom2Disease.csv"
        file_analysis["actual_all_files"] = res["raw_info"]["file_list"]
        csv_s = raw_path / "Symptom2Disease.csv"
        file_analysis["adapter_selected"] = [str(csv_s.relative_to(raw_path))] if csv_s.exists() else []
        if csv_s.exists():
            try:
                with open(csv_s, 'r', encoding='utf-8') as f:
                    res["records_attempted"] = sum(1 for _ in f) - 1
            except Exception:
                pass

    res["raw_vs_adapter"] = file_analysis

    # 2. Streaming Ingestion Audit
    seen_texts = set()
    total_emitted = 0
    null_counts = {}
    dept_counts = {}
    triage_counts = {}
    lang_counts = {}
    samples = []
    
    start_t = time.time()
    try:
        chunk_gen = adapter.ingest(str(raw_path))
        for chunk in chunk_gen:
            if not isinstance(chunk, pd.DataFrame):
                res["malformed_records"] += 1
                continue
            
            if len(chunk) == 0:
                res["empty_records"] += 1
                continue

            # Record columns emitted
            if not res["columns_emitted"]:
                res["columns_emitted"] = list(chunk.columns)

            # Audit chunk
            total_emitted += len(chunk)
            
            # Check required fields
            for col in chunk.columns:
                null_c = chunk[col].isnull().sum()
                null_counts[col] = null_counts.get(col, 0) + int(null_c)
            
            # Department distribution
            if "department" in chunk.columns:
                for val, cnt in chunk["department"].fillna("NULL").value_counts().items():
                    dept_counts[str(val)] = dept_counts.get(str(val), 0) + int(cnt)

            # Triage level distribution
            if "triage_level" in chunk.columns:
                for val, cnt in chunk["triage_level"].fillna("NULL").value_counts().items():
                    triage_counts[str(val)] = triage_counts.get(str(val), 0) + int(cnt)

            # Language distribution
            if "language" in chunk.columns:
                for val, cnt in chunk["language"].fillna("NULL").value_counts().items():
                    lang_counts[str(val)] = lang_counts.get(str(val), 0) + int(cnt)

            # Intra-dataset duplicates
            text_col = "raw_text" if "raw_text" in chunk.columns else ("text" if "text" in chunk.columns else None)
            if text_col:
                for t in chunk[text_col].dropna():
                    t_str = str(t)
                    if t_str in seen_texts:
                        res["intra_duplicates"] += 1
                    else:
                        seen_texts.add(t_str)
            
            # Samples (Max 3)
            if len(samples) < 3:
                for _, row in chunk.head(3 - len(samples)).iterrows():
                    sample_dict = {}
                    for k, v in row.to_dict().items():
                        if isinstance(v, str) and len(v) > 150:
                            sample_dict[k] = v[:150] + "... [TRUNCATED]"
                        else:
                            sample_dict[k] = str(v) if pd.notna(v) else None
                    samples.append(sample_dict)

    except Exception as e:
        import traceback
        res["exceptions"].append(f"Ingest streaming error: {str(e)}\n{traceback.format_exc()}")

    res["records_emitted"] = total_emitted
    res["null_counts"] = null_counts
    res["department_counts"] = dept_counts
    res["triage_counts"] = triage_counts
    res["language_counts"] = lang_counts
    res["sample_records"] = samples
    
    print(f"Done in {time.time() - start_t:.2f}s! Emitted: {total_emitted}, Dups: {res['intra_duplicates']}")
    return res

if __name__ == "__main__":
    results = {}
    for ds in ACTIVE_DATASETS:
        results[ds] = audit_dataset(ds)
        
    out_file = REPO_ROOT / "scratch" / "adapter_audit_results.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nAudit complete. Results saved to {out_file}")
