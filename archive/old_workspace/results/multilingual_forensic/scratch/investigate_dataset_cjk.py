"""Fast single-pass CJK and dataset parquet metadata investigation - READ ONLY."""
import os
import sys
import json
import re
import pyarrow.parquet as pq
import pandas as pd

sys.stdout.reconfigure(encoding='utf-8')

ds_path = 'meditriage/data/processed/dataset.parquet'
if not os.path.exists(ds_path):
    print("Dataset not found!")
    sys.exit(1)

# 1. Parquet File Metadata
print("=" * 60)
print("PARQUET FILE METADATA")
print("=" * 60)
parquet_file = pq.ParquetFile(ds_path)
meta = parquet_file.metadata
schema = parquet_file.schema_arrow

print(f"Num rows: {meta.num_rows:,}")
print(f"Num columns: {meta.num_columns}")
print(f"Num row groups: {meta.num_row_groups}")
print(f"Created by: {meta.created_by}")
print(f"Format version: {meta.format_version}")
print(f"Serialized size: {meta.serialized_size:,} bytes")
print("\nSchema:")
for i, name in enumerate(schema.names):
    field = schema.field(i)
    print(f"  {name}: {field.type}")

custom_metadata = schema.metadata or {}
print("\nCustom Arrow Metadata:")
for k, v in custom_metadata.items():
    print(f"  {k}: {v[:200] if len(v) > 200 else v}")

# 2. Fast single pass scan for CJK
print("\n" + "=" * 60)
print("FAST SINGLE-PASS CJK & DATASET SCAN")
print("=" * 60)

# Read only needed columns
df = pd.read_parquet(ds_path, columns=['id', 'split', 'dataset_source', 'language', 'department', 'triage_level', 'raw_text'])
print(f"Loaded {len(df):,} rows.")

cjk_regex = re.compile(r'[\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff]')
latin_regex = re.compile(r'[a-zA-Z]')

cjk_flags = []
pure_cjk_flags = []

print("Scanning raw_text for CJK...")
for t in df['raw_text']:
    if isinstance(t, str) and cjk_regex.search(t):
        cjk_flags.append(True)
        pure_cjk_flags.append(not bool(latin_regex.search(t)))
    else:
        cjk_flags.append(False)
        pure_cjk_flags.append(False)

df['has_cjk'] = cjk_flags
df['pure_cjk'] = pure_cjk_flags

total_cjk = df['has_cjk'].sum()
total_pure_cjk = df['pure_cjk'].sum()

print(f"\nTotal CJK rows in dataset: {total_cjk:,} ({total_cjk/len(df)*100:.4f}%)")
print(f"Total pure CJK rows (no English letters): {total_pure_cjk:,} ({total_pure_cjk/total_cjk*100:.2f}% of CJK)")
print(f"Total mixed CJK+Latin rows: {total_cjk - total_pure_cjk:,} ({(total_cjk - total_pure_cjk)/total_cjk*100:.2f}% of CJK)")

# CJK by source
print("\nCJK Count by Source:")
cjk_by_src = {}
for src, group in df.groupby('dataset_source'):
    cjk_count = int(group['has_cjk'].sum())
    total_count = len(group)
    pct = round(cjk_count / total_count * 100, 4) if total_count > 0 else 0
    cjk_by_src[src] = {'total': total_count, 'cjk_count': cjk_count, 'cjk_pct': pct}
    print(f"  {src:30s}: {cjk_count:>8,} / {total_count:>8,} ({pct:>6.2f}%)")

# CJK by split
print("\nCJK Distribution Across Splits:")
cjk_split_dist = {}
for s, group in df.groupby('split'):
    cjk_count = int(group['has_cjk'].sum())
    total_count = len(group)
    pct = round(cjk_count / total_count * 100, 4) if total_count > 0 else 0
    cjk_split_dist[s] = {'total': total_count, 'cjk_count': cjk_count, 'cjk_pct': pct}
    print(f"  {s:10s}: {cjk_count:>8,} / {total_count:>8,} ({pct:>6.2f}%)")

# Detailed meddialog_en stats
df_med = df[df['dataset_source'] == 'meddialog_en']
med_cjk_count = int(df_med['has_cjk'].sum())
med_total = len(df_med)
med_pure_cjk = int(df_med['pure_cjk'].sum())

print(f"\nmeddialog_en Specific Analysis:")
print(f"  Total rows: {med_total:,}")
print(f"  CJK rows: {med_cjk_count:,} ({med_cjk_count/med_total*100:.2f}%)")
print(f"  Clean English rows: {med_total - med_cjk_count:,} ({(med_total - med_cjk_count)/med_total*100:.2f}%)")
print(f"  Pure CJK rows: {med_pure_cjk:,} ({med_pure_cjk/med_cjk_count*100:.2f}% of CJK)")
print(f"  Language column for CJK rows: {df_med[df_med['has_cjk']]['language'].value_counts().to_dict()}")

# Sample CJK records
print("\nSample meddialog_en CJK records:")
samples = df_med[df_med['has_cjk']].sample(n=min(5, med_cjk_count), random_state=42)
for idx, (_, row) in enumerate(samples.iterrows()):
    clean_txt = str(row['raw_text']).replace('\n', ' ')[:160]
    print(f"  [{idx+1}] ID: {row['id']} | Dept: {row['department']} | Split: {row['split']}")
    print(f"      Text: {clean_txt}")

# Save JSON
out_json = {
    'total_rows': len(df),
    'cjk_total': int(total_cjk),
    'cjk_pct': round(float(total_cjk / len(df) * 100), 4),
    'cjk_pure_total': int(total_pure_cjk),
    'cjk_mixed_total': int(total_cjk - total_pure_cjk),
    'cjk_by_source': cjk_by_src,
    'cjk_split_distribution': cjk_split_dist,
    'meddialog_en_total': med_total,
    'meddialog_en_cjk_count': med_cjk_count,
    'meddialog_en_cjk_pct': round(float(med_cjk_count / med_total * 100), 4),
    'meddialog_en_pure_cjk': med_pure_cjk,
    'meddialog_en_clean_english': med_total - med_cjk_count,
    'can_meddialog_en_be_considered_clean_english': False
}

with open('results/multilingual_forensic/cjk_contamination_data.json', 'w', encoding='utf-8') as f:
    json.dump(out_json, f, indent=2)

print("\nSaved output to results/multilingual_forensic/cjk_contamination_data.json")
