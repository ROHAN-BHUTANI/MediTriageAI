"""Forensic label audit - Phase 1/3."""
import pandas as pd
import sys
sys.path.insert(0, '.')

from src.model import SPECIALIST_CLASSES, SEVERITY_LABELS

print('SPECIALIST_CLASSES:', SPECIALIST_CLASSES)
print('SEVERITY_LABELS:', SEVERITY_LABELS)
print()

pq = pd.read_parquet(r'meditriage\data\processed\dataset.parquet')
print(f'Total rows in parquet: {len(pq)}')
print()

# Department distribution (raw)
print('=== DEPARTMENT VALUES (top 30) ===')
dept_counts = pq['department'].value_counts(dropna=False)
for val, cnt in dept_counts.head(30).items():
    print(f'  {repr(val)}: {cnt}')
print()

# How many match SPECIALIST_CLASSES?
valid_dept = pq['department'].isin(SPECIALIST_CLASSES)
print(f'Rows with valid department: {valid_dept.sum()} ({100*valid_dept.sum()/len(pq):.2f}%)')
dept_na = pq['department'].isna().sum()
print(f'Rows with None/NaN department: {dept_na}')
print()

# Triage level distribution (raw)
print('=== TRIAGE_LEVEL VALUES (top 30) ===')
triage_counts = pq['triage_level'].value_counts(dropna=False)
for val, cnt in triage_counts.head(30).items():
    print(f'  {repr(val)}: {cnt}')
print()

# How many match SEVERITY_LABELS?
valid_triage = pq['triage_level'].isin(SEVERITY_LABELS)
print(f'Rows with valid triage_level (raw): {valid_triage.sum()} ({100*valid_triage.sum()/len(pq):.2f}%)')
triage_na = pq['triage_level'].isna().sum()
print(f'Rows with None/NaN triage_level: {triage_na}')
print()

# After simulating schema validation
valid_either = valid_dept | valid_triage
print(f'Rows with valid dept OR triage (before triage normalization): {valid_either.sum()} ({100*valid_either.sum()/len(pq):.2f}%)')
print(f'Rows DROPPED by schema (estimated): {len(pq) - valid_either.sum()}')
print()

# Now simulate the actual schema normalization of triage
triage_str = pq['triage_level'].astype(str).str.strip().str.upper()
triage_num = triage_str.str.replace(r'^S', '', regex=True)
triage_num = pd.to_numeric(triage_num, errors='coerce')
valid_triage_normalized = triage_num.notna() & triage_num.between(1, 5)
print(f'Rows with valid triage after normalization: {valid_triage_normalized.sum()} ({100*valid_triage_normalized.sum()/len(pq):.2f}%)')

valid_either_norm = valid_dept | valid_triage_normalized
print(f'Rows surviving schema (dept OR triage): {valid_either_norm.sum()} ({100*valid_either_norm.sum()/len(pq):.2f}%)')
print(f'Rows DROPPED: {len(pq) - valid_either_norm.sum()}')
print()

# Per-split breakdown after filter
pq_filtered = pq[valid_either_norm].copy()
print('=== PER-SPLIT BREAKDOWN (after schema filter) ===')
print(pq_filtered['split'].value_counts().sort_index())
print()

# Check label_specialist_id distribution after mapping
print('=== LABEL MAPPING AUDIT ===')
dept_mapped = pq_filtered['department'].apply(
    lambda x: SPECIALIST_CLASSES.index(x) if pd.notna(x) and x in SPECIALIST_CLASSES else -1
)
print('label_specialist_id distribution:')
print(dept_mapped.value_counts().sort_index())
print(f'  -1 (unmapped): {(dept_mapped == -1).sum()} ({100*(dept_mapped == -1).sum()/len(pq_filtered):.2f}%)')
print()

# For triage, simulate the full normalization
pq_filtered_triage = pq_filtered['triage_level'].copy()
t_str = pq_filtered_triage.astype(str).str.strip().str.upper()
t_num = t_str.str.replace(r'^S', '', regex=True)
t_num_val = pd.to_numeric(t_num, errors='coerce')
valid_t_mask = t_num_val.notna() & t_num_val.between(1, 5)
normalized = 'S' + t_num_val[valid_t_mask].astype(int).astype(str)
pq_filtered_triage.loc[valid_t_mask] = normalized

sev_mapped = pq_filtered_triage.apply(
    lambda x: SEVERITY_LABELS.index(x) if pd.notna(x) and x in SEVERITY_LABELS else -1
)
print('label_severity_id distribution:')
print(sev_mapped.value_counts().sort_index())
print(f'  -1 (unmapped): {(sev_mapped == -1).sum()} ({100*(sev_mapped == -1).sum()/len(pq_filtered):.2f}%)')
