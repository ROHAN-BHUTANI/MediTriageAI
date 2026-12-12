import pandas as pd
from pathlib import Path

repo_root = Path(r"c:\Users\bhuta\Desktop\MediTriageAI_Data_Engine")
canonical_v1 = repo_root / "meditriage" / "data" / "canonical" / "v1.0.0" / "dataset.parquet"

df = pd.read_parquet(canonical_v1)
print("=" * 70)
print(f"EXISTING CANONICAL DATASET (v1.0.0): {canonical_v1}")
print("=" * 70)
print(f"Total Rows: {len(df):,}")
print(f"Columns: {list(df.columns)}")

print("\n--- DEPARTMENT DISTRIBUTION ---")
print(df["department"].value_counts(dropna=False))

print("\n--- TRIAGE LEVEL (SEVERITY) DISTRIBUTION ---")
print(df["triage_level"].value_counts(dropna=False))

print("\n--- SOURCE DATASET DISTRIBUTION ---")
print(df["source_dataset"].value_counts(dropna=False))

if "language" in df.columns:
    print("\n--- LANGUAGE DISTRIBUTION ---")
    print(df["language"].value_counts(dropna=False))

print("\n--- TRIAGE LEVEL BY SOURCE DATASET ---")
print(pd.crosstab(df["source_dataset"], df["triage_level"], margins=True))

print("\n--- DEPARTMENT BY SOURCE DATASET ---")
print(pd.crosstab(df["source_dataset"], df["department"], margins=True))
