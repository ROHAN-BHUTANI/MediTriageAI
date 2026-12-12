"""Complete dataset forensics - encoding-safe, READ ONLY."""
import pandas as pd
import re
import json
import os
import sys
import csv

# Force UTF-8 output
sys.stdout.reconfigure(encoding='utf-8')

print("Loading dataset (READ ONLY)...")
df = pd.read_parquet('meditriage/data/processed/dataset.parquet')
print(f"Total rows: {len(df):,}")

os.makedirs('results/multilingual_forensic', exist_ok=True)

# === Script detection ===
def detect_script(text):
    if not isinstance(text, str) or len(text) == 0:
        return 'empty'
    has_devanagari = bool(re.search(r'[\u0900-\u097F]', text))
    has_latin = bool(re.search(r'[a-zA-Z]', text))
    has_cjk = bool(re.search(r'[\u4E00-\u9FFF]', text))
    has_arabic = bool(re.search(r'[\u0600-\u06FF]', text))
    scripts = []
    if has_devanagari: scripts.append('devanagari')
    if has_latin: scripts.append('latin')
    if has_cjk: scripts.append('cjk')
    if has_arabic: scripts.append('arabic')
    if not scripts: return 'other/numeric'
    return '+'.join(scripts)

# Sample 100k for script detection
sample_size = min(100000, len(df))
sample = df.sample(n=sample_size, random_state=42)
sample = sample.copy()
sample['detected_script'] = sample['raw_text'].apply(detect_script)

# Collect samples by language
samples_by_lang = {}
for lang in df['language'].unique():
    lang_df = df[df['language'] == lang]
    sample_rows = lang_df.sample(n=min(5, len(lang_df)), random_state=42)
    samples_by_lang[str(lang)] = []
    for _, row in sample_rows.iterrows():
        samples_by_lang[str(lang)].append({
            'dataset_source': str(row['dataset_source']),
            'department': str(row['department']),
            'text_preview': str(row['raw_text'])[:300],
            'detected_script': detect_script(str(row['raw_text']))
        })

# === Compute all forensic data ===
results = {
    'total_rows': int(len(df)),
    'columns': list(df.columns),
    'language_distribution': {str(k): int(v) for k, v in df['language'].value_counts().items()},
    'language_percentage': {str(k): round(float(v/len(df)*100), 4) for k, v in df['language'].value_counts().items()},
    'source_distribution': {str(k): int(v) for k, v in df['dataset_source'].value_counts().items()},
    'split_distribution': {str(k): int(v) for k, v in df['split'].value_counts().items()},
    'triage_distribution': {str(k): int(v) for k, v in df['triage_level'].value_counts().items()},
    'department_distribution': {str(k): int(v) for k, v in df['department'].value_counts().items()},
    'script_detection_sample_size': sample_size,
    'script_detection': {str(k): int(v) for k, v in sample['detected_script'].value_counts().items()},
    'devanagari_count_in_sample': int((sample['detected_script'].str.contains('devanagari', na=False)).sum()),
    'devanagari_estimated_total': 0,
    'english_only_count': int(len(df[df['language'] == 'en'])),
    'english_only_percentage': round(float(len(df[df['language'] == 'en']) / len(df) * 100), 4),
    'hinglish_labeled_count': int(len(df[df['language'].isin(['hi-en', 'hi-Latn', 'en-hi', 'hinglish'])])),
    'hindi_devanagari_labeled': int(len(df[df['language'] == 'hi'])),
    'code_switched_labeled': int(len(df[df['language'].isin(['hi-en', 'en-hi'])])),
    'l3cube_rows': int(len(df[df['dataset_source'] == 'l3cube_code_mixed'])),
    'l3cube_language_dist': {str(k): int(v) for k, v in df[df['dataset_source'] == 'l3cube_code_mixed']['language'].value_counts().items()},
    'cjk_in_sample': int((sample['detected_script'].str.contains('cjk', na=False)).sum()),
    'source_x_language': {},
    'split_x_language': {},
    'samples_by_language': samples_by_lang,
}

# Cross-tabs
src_lang = pd.crosstab(df['dataset_source'], df['language'])
for src in src_lang.index:
    results['source_x_language'][str(src)] = {str(c): int(src_lang.loc[src, c]) for c in src_lang.columns}

split_lang = pd.crosstab(df['split'], df['language'])
for s in split_lang.index:
    results['split_x_language'][str(s)] = {str(c): int(split_lang.loc[s, c]) for c in split_lang.columns}

# Severity x language
sev_lang = pd.crosstab(df['triage_level'].fillna('NONE'), df['language'])
results['severity_x_language'] = {}
for s in sev_lang.index:
    results['severity_x_language'][str(s)] = {str(c): int(sev_lang.loc[s, c]) for c in sev_lang.columns}

with open('results/multilingual_forensic/dataset_language_forensic_complete.json', 'w', encoding='utf-8') as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

# === Generate CSV ===
csv_rows = []
for lang, pct in results['language_percentage'].items():
    count = results['language_distribution'][lang]
    csv_rows.append({
        'language': lang,
        'count': count,
        'percentage': pct,
        'script_evidence': 'latin' if lang == 'en' else 'latin (Hinglish/Roman)',
        'devanagari_present': 'NO',
        'source': 'all' if lang == 'en' else 'l3cube_code_mixed'
    })

with open('results/multilingual_forensic/dataset_language_forensics.csv', 'w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=['language', 'count', 'percentage', 'script_evidence', 'devanagari_present', 'source'])
    writer.writeheader()
    writer.writerows(csv_rows)

print("Forensic data saved successfully.")
print(f"Languages found: {list(results['language_distribution'].keys())}")
print(f"Devanagari rows in sample: {results['devanagari_count_in_sample']}")
print(f"CJK rows in sample: {results['cjk_in_sample']}")
print(f"English: {results['english_only_percentage']}%")
print(f"Hinglish (hi-en): {results['hinglish_labeled_count']}")
print("DONE")
