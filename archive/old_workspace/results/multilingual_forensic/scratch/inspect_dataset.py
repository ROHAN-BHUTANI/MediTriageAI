"""Forensic dataset language analysis - READ ONLY."""
import pandas as pd
import re
import json
import os

print("Loading dataset (READ ONLY)...")
df = pd.read_parquet('meditriage/data/processed/dataset.parquet')
print(f"Total rows: {len(df):,}")
print(f"Columns: {list(df.columns)}")
print(f"Dtypes:\n{df.dtypes}")

# 1. Language distribution
print("\n=== 1. LANGUAGE DISTRIBUTION ===")
print(df['language'].value_counts().to_string())

# 2. dataset_source × language
print("\n=== 2. DATASET_SOURCE × LANGUAGE ===")
cross = pd.crosstab(df['dataset_source'], df['language'])
print(cross.to_string())

# 3. split × language
print("\n=== 3. SPLIT × LANGUAGE ===")
split_cross = pd.crosstab(df['split'], df['language'])
print(split_cross.to_string())

# 4. language × department
print("\n=== 4. LANGUAGE × DEPARTMENT ===")
lang_dept = pd.crosstab(df['language'], df['department'])
print(lang_dept.to_string())

# 5. language × severity supervision
print("\n=== 5. TRIAGE_LEVEL DISTRIBUTION ===")
print(df['triage_level'].value_counts().to_string())

# 6. Unicode/script detection on sample
print("\n=== 6. UNICODE/SCRIPT DETECTION ===")

def detect_script(text):
    if not isinstance(text, str) or len(text) == 0:
        return 'empty'
    has_devanagari = bool(re.search(r'[\u0900-\u097F]', text))
    has_latin = bool(re.search(r'[a-zA-Z]', text))
    has_arabic = bool(re.search(r'[\u0600-\u06FF]', text))
    has_cjk = bool(re.search(r'[\u4E00-\u9FFF]', text))
    
    scripts = []
    if has_devanagari:
        scripts.append('devanagari')
    if has_latin:
        scripts.append('latin')
    if has_arabic:
        scripts.append('arabic')
    if has_cjk:
        scripts.append('cjk')
    
    if not scripts:
        return 'other/numeric'
    if len(scripts) > 1:
        return '+'.join(scripts)
    return scripts[0]

# Sample for script detection (full scan too slow for 10M rows)
# Do full scan of language column, sample-based script detection
sample_size = min(100000, len(df))
sample = df.sample(n=sample_size, random_state=42)
sample['detected_script'] = sample['raw_text'].apply(detect_script)

print(f"\nScript distribution (sample of {sample_size:,}):")
print(sample['detected_script'].value_counts().to_string())

print(f"\nScript × declared language (sample):")
script_lang = pd.crosstab(sample['detected_script'], sample['language'])
print(script_lang.to_string())

# 7. Devanagari prevalence
devanagari_count = (sample['detected_script'].str.contains('devanagari')).sum()
print(f"\n=== 7. DEVANAGARI PREVALENCE ===")
print(f"Devanagari in sample: {devanagari_count}/{sample_size} = {devanagari_count/sample_size*100:.4f}%")
print(f"Estimated in full dataset: ~{int(devanagari_count/sample_size * len(df)):,}")

# 8. Latin-script Hindi/Hinglish prevalence
# Detect by checking language label
hinglish_labels = df[df['language'].isin(['hi-Latn', 'hi-en', 'en-hi', 'hinglish'])]
print(f"\n=== 8. LABELED HINDI/HINGLISH (LATIN) ===")
print(f"Rows with hi-Latn/hi-en/en-hi/hinglish label: {len(hinglish_labels):,}")

# Also check l3cube source specifically
l3cube = df[df['dataset_source'] == 'l3cube_code_mixed']
print(f"l3cube_code_mixed rows: {len(l3cube):,}")
if len(l3cube) > 0:
    print(f"  language values: {l3cube['language'].value_counts().to_dict()}")

# 9. English-only prevalence
en_only = df[df['language'] == 'en']
print(f"\n=== 9. ENGLISH-ONLY PREVALENCE ===")
print(f"Rows labeled 'en': {len(en_only):,} / {len(df):,} = {len(en_only)/len(df)*100:.2f}%")

# 10. Code-switched prevalence
code_switched_labels = df[df['language'].isin(['hi-en', 'en-hi', 'code-mixed', 'code_mixed'])]
print(f"\n=== 10. CODE-SWITCHED PREVALENCE ===")
print(f"Rows with code-switch labels: {len(code_switched_labels):,}")

# Sample texts from each language
print("\n=== SAMPLE TEXTS BY LANGUAGE ===")
for lang in df['language'].unique():
    lang_df = df[df['language'] == lang]
    sample_row = lang_df.sample(n=min(3, len(lang_df)), random_state=42)
    print(f"\n--- Language: {lang} ({len(lang_df):,} rows) ---")
    for _, row in sample_row.iterrows():
        text = str(row['raw_text'])[:200]
        print(f"  [{row['dataset_source']}] {text}")

# Save results
os.makedirs('results/multilingual_forensic', exist_ok=True)

results = {
    'total_rows': len(df),
    'columns': list(df.columns),
    'language_distribution': df['language'].value_counts().to_dict(),
    'source_distribution': df['dataset_source'].value_counts().to_dict(),
    'split_distribution': df['split'].value_counts().to_dict(),
    'triage_distribution': df['triage_level'].value_counts().to_dict(),
    'department_distribution': df['department'].value_counts().to_dict(),
    'script_detection_sample': sample['detected_script'].value_counts().to_dict(),
    'devanagari_estimated_count': int(devanagari_count/sample_size * len(df)),
    'labeled_hinglish_count': len(hinglish_labels),
    'english_only_count': len(en_only),
    'code_switched_count': len(code_switched_labels),
    'l3cube_language_distribution': l3cube['language'].value_counts().to_dict() if len(l3cube) > 0 else {},
}

with open('results/multilingual_forensic/dataset_language_forensic.json', 'w') as f:
    json.dump(results, f, indent=2, default=str)

print("\nForensic results saved to results/multilingual_forensic/dataset_language_forensic.json")
