import sys
from pathlib import Path
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
import pandas as pd
from src.dataset import load_split_rows

dataset_path = REPO / "meditriage" / "data" / "processed" / "dataset.parquet"
print("Loading train rows via load_split_rows...")
rows = load_split_rows(dataset_path, "train")
print(f"Loaded rows count: {len(rows):,}")
batch_size = 32
num_batches = len(rows) // batch_size
num_batches_ceil = (len(rows) + batch_size - 1) // batch_size
print(f"Floor batches (len // 32): {num_batches:,} -> total samples = {num_batches * 32:,}")
print(f"Ceil batches ((len + 31) // 32): {num_batches_ceil:,}")
print(f"Difference from reported 255,015: {num_batches - 255015}")

# Now let's check df directly
df = pd.read_parquet(dataset_path)
train_df = df[df['split'] == 'train']
print(f"\nRaw train split count: {len(train_df):,}")
from src.schema import validate_and_translate_schema
train_val_df = validate_and_translate_schema(train_df)
print(f"Validated train split count: {len(train_val_df):,}")
