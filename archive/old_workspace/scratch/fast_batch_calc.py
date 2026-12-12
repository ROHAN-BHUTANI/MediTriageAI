import sys
from pathlib import Path
REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
import pandas as pd

parquet_path = Path("meditriage/data/processed/dataset.parquet")
df = pd.read_parquet(parquet_path)

train_raw = len(df[df["split"] == "train"])
val_raw = len(df[df["split"] == "val"])
test_raw = len(df[df["split"] == "test"])

print(f"RAW SPLITS: train={train_raw:,}, val={val_raw:,}, test={test_raw:,}, total={len(df):,}")

# Filter NaNs in raw_text or missing labels
from src.schema import validate_and_translate_schema
df_val = validate_and_translate_schema(df)

train_validated = len(df_val[df_val["split"] == "train"])
val_validated = len(df_val[df_val["split"] == "val"])
test_validated = len(df_val[df_val["split"] == "test"])

print(f"VALIDATED SPLITS: train={train_validated:,}, val={val_validated:,}, test={test_validated:,}, total={len(df_val):,}")

# Math breakdown for batch size 32
batch_size = 32
exact_batches_float = train_validated / batch_size
floor_batches = train_validated // batch_size
ceil_batches = (train_validated + batch_size - 1) // batch_size

print(f"\nBATCH CALCULATION (batch_size={batch_size}):")
print(f"  train_validated / 32 = {exact_batches_float:.4f}")
print(f"  Floor batches (len // 32): {floor_batches:,} -> samples = {floor_batches * 32:,}")
print(f"  Ceil batches ((len + 31) // 32): {ceil_batches:,} -> samples = {ceil_batches * 32:,}")

print(f"\nREPORTED METRICS:")
print(f"  Reported batches/epoch: 255,015")
print(f"  Reported samples/epoch (255,015 * 32): 8,160,480")
print(f"  Difference from train_validated (8,165,661 - 8,160,480): {train_validated - 8160480:,} rows")
print(f"  Difference from Ceil batches (255,177 - 255,015): {ceil_batches - 255015} batches")

# Let's check if there's any other filtering like empty string check or NaN raw_text count in train split
train_df = df_val[df_val["split"] == "train"]
empty_text = (train_df["raw_text"].astype(str).str.strip() == "").sum()
print(f"\nEmpty text rows in train split: {empty_text}")

# Let's check if 8,160,480 / 32 = 255,015
print(f"255,015 * 32 = {255015 * 32:,}")
