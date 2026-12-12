import zipfile, gzip, csv
from collections import Counter
from pathlib import Path
import pandas as pd
import numpy as np

mimic_ed_path = Path(r"C:\Users\bhuta\Downloads\mimic-iv-ed-2.2.zip")

vitals = {
    'temperature': [],
    'heartrate': [],
    'resprate': [],
    'o2sat': [],
    'sbp': [],
    'dbp': [],
}

with zipfile.ZipFile(mimic_ed_path, "r") as z:
    with z.open("mimic-iv-ed-2.2/ed/triage.csv.gz") as f:
        with gzip.open(f, "rt", encoding="utf-8", errors="replace") as gz:
            reader = csv.DictReader(gz)
            for row in reader:
                for k in vitals:
                    val = row[k].strip()
                    if val and val != "" and val != "nan":
                        try:
                            vitals[k].append(float(val))
                        except ValueError:
                            pass

print("=" * 70)
print("AUDIT OF VITAL SIGN DISTRIBUTIONS IN MIMIC-IV-ED")
print("=" * 70)

for k, vals in vitals.items():
    s = pd.Series(vals)
    print(f"\n--- {k.upper()} (N={len(s):,}) ---")
    print(f"  Min:    {s.min():.2f}")
    print(f"  P01:    {s.quantile(0.01):.2f}")
    print(f"  P05:    {s.quantile(0.05):.2f}")
    print(f"  P25:    {s.quantile(0.25):.2f}")
    print(f"  Median: {s.median():.2f}")
    print(f"  Mean:   {s.mean():.2f}")
    print(f"  P75:    {s.quantile(0.75):.2f}")
    print(f"  P95:    {s.quantile(0.95):.2f}")
    print(f"  P99:    {s.quantile(0.99):.2f}")
    print(f"  Max:    {s.max():.2f}")
    
    # Check suspicious extremes
    if k == 'temperature':
        outliers = s[(s < 85.0) | (s > 110.0)]
        print(f"  Extreme outliers (<85 or >110 deg F): {len(outliers):,} ({100*len(outliers)/len(s):.4f}%)")
    elif k == 'heartrate':
        outliers = s[(s < 20.0) | (s > 260.0)]
        print(f"  Extreme outliers (<20 or >260 bpm): {len(outliers):,} ({100*len(outliers)/len(s):.4f}%)")
    elif k == 'resprate':
        outliers = s[(s < 4.0) | (s > 70.0)]
        print(f"  Extreme outliers (<4 or >70 breaths/min): {len(outliers):,} ({100*len(outliers)/len(s):.4f}%)")
    elif k == 'o2sat':
        outliers = s[(s < 50.0) | (s > 100.0)]
        print(f"  Extreme outliers (<50% or >100%): {len(outliers):,} ({100*len(outliers)/len(s):.4f}%)")
    elif k == 'sbp':
        outliers = s[(s < 40.0) | (s > 300.0)]
        print(f"  Extreme outliers (<40 or >300 mmHg): {len(outliers):,} ({100*len(outliers)/len(s):.4f}%)")
    elif k == 'dbp':
        outliers = s[(s < 20.0) | (s > 200.0)]
        print(f"  Extreme outliers (<20 or >200 mmHg): {len(outliers):,} ({100*len(outliers)/len(s):.4f}%)")
