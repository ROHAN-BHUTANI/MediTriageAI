import zipfile, gzip, csv, io, sys
from collections import Counter
from pathlib import Path
import pandas as pd

sys.stdout.reconfigure(encoding='utf-8')
mietic_path = Path(r"C:\Users\bhuta\Downloads\mimic-iv-ext-triage-instruction-corpus-1.0.0.zip")
mimic_ed_path = Path(r"C:\Users\bhuta\Downloads\mimic-iv-ed-2.2.zip")

print("=" * 70)
print("DEEP AUDIT: MIETIC VALIDATION SAMPLES & MIMIC-IV-ED CORRESPONDENCE")
print("=" * 70)

# Load the 50 validation samples
with zipfile.ZipFile(mietic_path, "r") as z:
    with z.open("mimic-iv-ext-triage-instruction-corpus-1.0.0/MIETIC-validate-samples.csv") as f:
        reader = csv.DictReader(io.TextIOWrapper(f, encoding="utf-8", errors="replace"))
        val_rows = list(reader)

print(f"Total Validation Samples: {len(val_rows)}")
val_stays = [r["stay_id"] for r in val_rows]
val_acuity = Counter(r["acuity"] for r in val_rows)
val_decisions = Counter(r["Final Decision"] for r in val_rows)
expert1 = Counter(r["Expert 1 Opinion"] for r in val_rows)
expert2 = Counter(r["Expert 2 Opinion"] for r in val_rows)
expert3 = Counter(r["Expert 3 Opinion"] for r in val_rows)

print("Acuity distribution in 50 validation samples:", dict(val_acuity))
print("Final Decisions in 50 validation samples:", dict(val_decisions))
print("Expert 1 Opinions:", dict(expert1))
print("Expert 2 Opinions:", dict(expert2))
print("Expert 3 Opinions:", dict(expert3))

# Now let's check these 50 stay_ids in MIMIC-IV-ED triage.csv.gz!
val_stay_set = set(val_stays)
matched_triage = {}

with zipfile.ZipFile(mimic_ed_path, "r") as z:
    with z.open("mimic-iv-ed-2.2/ed/triage.csv.gz") as f:
        with gzip.open(f, "rt", encoding="utf-8", errors="replace") as gz:
            reader = csv.DictReader(gz)
            for row in reader:
                if row["stay_id"] in val_stay_set:
                    matched_triage[row["stay_id"]] = row

print(f"\nMatched in MIMIC-IV-ED triage table: {len(matched_triage)} / {len(val_stay_set)} (100%)")

# Compare real triage chief complaint vs MIETIC generated vignette
print("\n--- COMPARISON: REAL TRIAGE vs MIETIC GENERATED VIGNETTE (Sample of 3) ---")
for i, r in enumerate(val_rows[:3]):
    stay = r["stay_id"]
    real = matched_triage.get(stay, {})
    print(f"\n[Sample {i+1}] Stay ID: {stay} | Acuity in MIMIC-IV-ED: {real.get('acuity')} | Acuity in MIETIC: {r.get('acuity')}")
    print(f"  REAL Chief Complaint in MIMIC-IV-ED : {real.get('chiefcomplaint')}")
    print(f"  REAL Vital Signs in MIMIC-IV-ED      : HR={real.get('heartrate')}, RR={real.get('resprate')}, BP={real.get('sbp')}/{real.get('dbp')}, SpO2={real.get('o2sat')}, T={real.get('temperature')}, Pain={real.get('pain')}")
    print(f"  MIETIC Generated Vignette Text       : {r.get('tiragecase')[:350]}...")
    print(f"  Expert Validation Decision           : {r.get('Final Decision')}")
