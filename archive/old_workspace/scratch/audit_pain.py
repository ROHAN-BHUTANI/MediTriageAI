import zipfile, gzip, csv
from collections import Counter
from pathlib import Path

mimic_ed_path = Path(r"C:\Users\bhuta\Downloads\mimic-iv-ed-2.2.zip")
pain_values = Counter()

with zipfile.ZipFile(mimic_ed_path, "r") as z:
    with z.open("mimic-iv-ed-2.2/ed/triage.csv.gz") as f:
        with gzip.open(f, "rt", encoding="utf-8", errors="replace") as gz:
            reader = csv.DictReader(gz)
            for row in reader:
                p = row["pain"].strip()
                pain_values[p] += 1

print(f"Total unique pain values: {len(pain_values)}")
print("\nTop 30 most common pain values:")
for k, v in pain_values.most_common(30):
    print(f"  {repr(k):25s}: {v:8,d}")

print("\nNon-numeric pain values:")
non_numeric = {k: v for k, v in pain_values.items() if not k.replace('.', '', 1).isdigit() and k != ''}
for k, v in Counter(non_numeric).most_common(20):
    print(f"  {repr(k):25s}: {v:8,d}")
