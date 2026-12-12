import pandas as pd
import numpy as np
import json
from pathlib import Path
from collections import Counter
import sys

sys.stdout.reconfigure(encoding='utf-8')

repo_root = Path(r"c:\Users\bhuta\Desktop\MediTriageAI_Data_Engine")
data_dir = repo_root / "data" / "mimic_iv_ed"

master_path = data_dir / "master" / "master.parquet"
clean_path  = data_dir / "clean" / "clean.parquet"
train_path  = data_dir / "splits" / "train.parquet"
val_path    = data_dir / "splits" / "val.parquet"
test_path   = data_dir / "splits" / "test.parquet"

print("Loading datasets...")
df_master = pd.read_parquet(master_path)
df_clean  = pd.read_parquet(clean_path)
df_train  = pd.read_parquet(train_path)
df_val    = pd.read_parquet(val_path)
df_test   = pd.read_parquet(test_path)

print(f"Master: {len(df_master):,} rows")
print(f"Clean:  {len(df_clean):,} rows")
print(f"Train:  {len(df_train):,} rows")
print(f"Val:    {len(df_val):,} rows")
print(f"Test:   {len(df_test):,} rows")

# 1. Investigate the 6-row discrepancy:
# In the preliminary Phase 0 check:
# Total triage rows: 425,087
# Total with acuity: 418,100
# Total empty CC: in Phase 0 audit we checked CC in all 425k rows (22 missing total).
# In 425k rows, 22 had empty CC.
# Of those 22 empty CC rows, how many had missing acuity vs valid acuity?
# Let's check:
empty_cc_all = df_master[df_master["chiefcomplaint"].str.strip().str.len() == 0]
print(f"\nTotal empty CC rows in Master: {len(empty_cc_all)}")
print("Acuity distribution of empty CC rows in Master:")
print(empty_cc_all["triage_level"].value_counts(dropna=False))

# If 6 of the 22 empty CC rows had missing acuity (NaN), then only 16 empty CC rows had valid acuity!
# 418,100 (valid acuity) - 16 (empty CC with valid acuity) = 418,084!
# Whereas 418,100 - 22 (subtracting ALL empty CC regardless of whether acuity was already missing) = 418,078!
print(f"\nDiscrepancy Proof:")
print(f"  Valid acuity rows: {df_master['triage_level'].notna().sum():,}")
print(f"  Empty CC rows WITH valid acuity: {(df_master['triage_level'].notna() & (df_master['chiefcomplaint'].str.strip().str.len() == 0)).sum():,}")
print(f"  Empty CC rows WITH missing acuity: {(df_master['triage_level'].isna() & (df_master['chiefcomplaint'].str.strip().str.len() == 0)).sum():,}")
print(f"  Clean rows = 418,100 - 16 = {418100 - 16:,}")

# Let's inspect the 6 overlapping rows (missing acuity AND empty CC):
overlap_6 = df_master[df_master['triage_level'].isna() & (df_master['chiefcomplaint'].str.strip().str.len() == 0)]
print("\nThe 6 rows with BOTH missing acuity AND empty CC:")
for r in overlap_6.to_dict(orient="records"):
    print(f"  stay_id={r['stay_id']}, subject_id={r['subject_id']}, acuity={r['triage_level']}, CC={repr(r['chiefcomplaint'])}")

# 2. Master -> Clean Accounting
print("\n" + "="*50)
print("MASTER -> CLEAN ACCOUNTING")
print("="*50)
missing_acuity_count = df_master["triage_level"].isna().sum()
empty_cc_with_valid_acuity = (df_master["triage_level"].notna() & (df_master["chiefcomplaint"].str.strip().str.len() == 0)).sum()
total_excluded = missing_acuity_count + empty_cc_with_valid_acuity
print(f"Master Stays:                      {len(df_master):8,d}")
print(f"Exclusion 1 (Missing/Null Acuity): {missing_acuity_count:8,d}")
print(f"Exclusion 2 (Empty ChiefComplaint):{empty_cc_with_valid_acuity:8,d}")
print(f"Total Excluded:                    {total_excluded:8,d}")
print(f"Resulting Clean Stays:             {len(df_clean):8,d}")
print(f"Verification: {len(df_master)} - {total_excluded} = {len(df_master) - total_excluded} (Match: {len(df_master) - total_excluded == len(df_clean)})")

# 3. Class Accounting
print("\n" + "="*50)
print("CLASS ACCOUNTING")
print("="*50)
master_classes = df_master["triage_level"].value_counts(dropna=False)
clean_classes = df_clean["triage_level"].value_counts(dropna=False)
print("Class | Master Count | Clean Count | Removed Count | Removed %")
for cls in ["S1", "S2", "S3", "S4", "S5"]:
    m_n = master_classes.get(cls, 0)
    c_n = clean_classes.get(cls, 0)
    rem_n = m_n - c_n
    rem_pct = 100 * rem_n / m_n if m_n > 0 else 0
    print(f"{cls:5s} | {m_n:12,d} | {c_n:11,d} | {rem_n:13,d} | {rem_pct:8.4f}%")

# Let's inspect the 16 empty CC rows that had valid acuity to see their classes:
empty_cc_valid = df_master[df_master["triage_level"].notna() & (df_master["chiefcomplaint"].str.strip().str.len() == 0)]
print("\nClasses of the 16 removed empty CC rows:")
print(empty_cc_valid["triage_level"].value_counts())

# 4. Patient Accounting
print("\n" + "="*50)
print("PATIENT ACCOUNTING")
print("="*50)
master_patients = set(df_master["subject_id"])
clean_patients  = set(df_clean["subject_id"])
removed_patients_entirely = master_patients - clean_patients
partially_retained_patients = set()

# Check patients with some stays removed and some retained
for p in clean_patients:
    master_stays = df_master[df_master["subject_id"] == p]
    clean_stays  = df_clean[df_clean["subject_id"] == p]
    if len(master_stays) > len(clean_stays):
        partially_retained_patients.add(p)

print(f"Unique Patients in Master:            {len(master_patients):8,d}")
print(f"Unique Patients in Clean:             {len(clean_patients):8,d}")
print(f"Patients removed entirely:            {len(removed_patients_entirely):8,d}")
print(f"Patients partially retained:          {len(partially_retained_patients):8,d}")

# Stays per patient distribution in Clean
clean_stays_per_patient = df_clean["subject_id"].value_counts()
print(f"Stays per patient in Clean:")
print(f"  Mean:   {clean_stays_per_patient.mean():.2f}")
print(f"  Median: {clean_stays_per_patient.median():.2f}")
print(f"  P75:    {clean_stays_per_patient.quantile(0.75):.2f}")
print(f"  P95:    {clean_stays_per_patient.quantile(0.95):.2f}")
print(f"  P99:    {clean_stays_per_patient.quantile(0.99):.2f}")
print(f"  Max:    {clean_stays_per_patient.max():d}")
print(f"  Patients with 1 stay:  {(clean_stays_per_patient == 1).sum():8,d} ({100*(clean_stays_per_patient == 1).sum()/len(clean_patients):.2f}%)")
print(f"  Patients with 2-4:     {((clean_stays_per_patient >= 2) & (clean_stays_per_patient <= 4)).sum():8,d} ({100*((clean_stays_per_patient >= 2) & (clean_stays_per_patient <= 4)).sum()/len(clean_patients):.2f}%)")
print(f"  Patients with >=5:     {(clean_stays_per_patient >= 5).sum():8,d} ({100*(clean_stays_per_patient >= 5).sum()/len(clean_patients):.2f}%)")

# 5. Chief Complaint Quality
print("\n" + "="*50)
print("CHIEF COMPLAINT QUALITY IN CLEAN")
print("="*50)
cc_series = df_clean["chiefcomplaint"].str.strip()
char_lens = cc_series.str.len()
word_lens = cc_series.str.split().str.len()

print(f"Character Length: min={char_lens.min()}, p01={char_lens.quantile(0.01):.0f}, p05={char_lens.quantile(0.05):.0f}, p25={char_lens.quantile(0.25):.0f}, median={char_lens.median():.0f}, mean={char_lens.mean():.1f}, p75={char_lens.quantile(0.75):.0f}, p95={char_lens.quantile(0.95):.0f}, p99={char_lens.quantile(0.99):.0f}, max={char_lens.max()}")
print(f"Word Length:      min={word_lens.min()}, p01={word_lens.quantile(0.01):.0f}, p05={word_lens.quantile(0.05):.0f}, p25={word_lens.quantile(0.25):.0f}, median={word_lens.median():.0f}, mean={word_lens.mean():.1f}, p75={word_lens.quantile(0.75):.0f}, p95={word_lens.quantile(0.95):.0f}, p99={word_lens.quantile(0.99):.0f}, max={word_lens.max()}")

short_cc = df_clean[char_lens <= 3]
print(f"\nComplaints with <= 3 characters: {len(short_cc)} ({100*len(short_cc)/len(df_clean):.4f}%)")
print("Sample short complaints:", short_cc["chiefcomplaint"].value_counts().head(10).to_dict())

unique_cc_count = cc_series.nunique()
print(f"Unique distinct chief complaint strings: {unique_cc_count:,} (out of {len(df_clean):,} stays)")
print("Top 10 most common chief complaints:")
for k, v in cc_series.value_counts().head(10).items():
    print(f"  {repr(k):30s}: {v:6,d} ({100*v/len(df_clean):.2f}%)")

# 6. Target Quality
print("\n" + "="*50)
print("TARGET QUALITY")
print("="*50)
print("Clean target counts:")
print(df_clean["triage_level"].value_counts(dropna=False))
print(f"Any missing in Clean: {df_clean['triage_level'].isna().sum()}")
print(f"Mapping consistency (mimic_esi vs triage_level):")
crosstab_target = pd.crosstab(df_clean["mimic_esi"], df_clean["triage_level"])
print(crosstab_target)

# 7. Patient Leakage
print("\n" + "="*50)
print("PATIENT & STAY LEAKAGE VERIFICATION")
print("="*50)
tr_p = set(df_train["subject_id"])
va_p = set(df_val["subject_id"])
te_p = set(df_test["subject_id"])
print(f"Train & Val Subject Overlap:  {len(tr_p & va_p)}")
print(f"Train & Test Subject Overlap: {len(tr_p & te_p)}")
print(f"Val & Test Subject Overlap:   {len(va_p & te_p)}")

tr_s = set(df_train["stay_id"])
va_s = set(df_val["stay_id"])
te_s = set(df_test["stay_id"])
print(f"Train & Val Stay Overlap:     {len(tr_s & va_s)}")
print(f"Train & Test Stay Overlap:    {len(tr_s & te_s)}")
print(f"Val & Test Stay Overlap:      {len(va_s & te_s)}")

# 8. Feature Leakage (Columns)
print("\n" + "="*50)
print("PARQUET SCHEMA & FEATURE LEAKAGE AUDIT")
print("="*50)
print("Columns in train.parquet:", list(df_train.columns))

# 9. Missingness
print("\n" + "="*50)
print("MISSINGNESS IN CLEAN & TRAIN")
print("="*50)
for col in ["temperature", "heartrate", "resprate", "o2sat", "sbp", "dbp", "pain", "arrival_transport", "gender", "race", "age"]:
    miss_c = df_clean[col].isna().sum()
    miss_tr = df_train[col].isna().sum()
    print(f"{col:18s} | Clean Missing: {miss_c:6,d} ({100*miss_c/len(df_clean):5.2f}%) | Train Missing: {miss_tr:6,d} ({100*miss_tr/len(df_train):5.2f}%)")
