import pandas as pd
from pathlib import Path
from collections import Counter

repo_root = Path(r"c:\Users\bhuta\Desktop\MediTriageAI_Data_Engine")
canonical_path = repo_root / "data" / "canonical" / "dataset.parquet"
processed_path = repo_root / "data" / "processed" / "dataset.parquet"

print("=" * 70)
print("AUDITING CURRENT MEDITRIAGEAI DATASETS")
print("=" * 70)

if canonical_path.exists():
    df_can = pd.read_parquet(canonical_path)
    print(f"\n--- CANONICAL DATASET ({canonical_path.relative_to(repo_root)}) ---")
    print(f"Total rows: {len(df_can):,}")
    print(f"Columns: {list(df_can.columns)}")
    print("\nDepartment distribution:")
    print(df_can["department"].value_counts(dropna=False))
    print("\nSeverity (S1-S5) distribution:")
    print(df_can["severity"].value_counts(dropna=False))
    if "language" in df_can.columns:
        print("\nLanguage distribution:")
        print(df_can["language"].value_counts(dropna=False))
    if "source" in df_can.columns:
        print("\nSource dataset distribution:")
        print(df_can["source"].value_counts(dropna=False))
    print("\nSample 2 rows:")
    print(df_can.head(2).to_dict(orient="records"))

if processed_path.exists():
    df_proc = pd.read_parquet(processed_path)
    print(f"\n--- OLD PROCESSED DATASET ({processed_path.relative_to(repo_root)}) ---")
    print(f"Total rows: {len(df_proc):,}")
    print(f"Columns: {list(df_proc.columns)}")
    if "department" in df_proc.columns:
        print("\nDepartment distribution:")
        print(df_proc["department"].value_counts(dropna=False))
    if "severity" in df_proc.columns:
        print("\nSeverity distribution:")
        print(df_proc["severity"].value_counts(dropna=False))
    if "language" in df_proc.columns:
        print("\nLanguage distribution:")
        print(df_proc["language"].value_counts(dropna=False))
