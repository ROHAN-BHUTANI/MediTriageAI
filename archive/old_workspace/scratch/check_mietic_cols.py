import zipfile, csv, io, sys
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')
mietic_path = Path(r"C:\Users\bhuta\Downloads\mimic-iv-ext-triage-instruction-corpus-1.0.0.zip")

with zipfile.ZipFile(mietic_path, "r") as z:
    with z.open("mimic-iv-ext-triage-instruction-corpus-1.0.0/MIETIC.csv") as f:
        reader = csv.reader(io.TextIOWrapper(f, encoding="utf-8", errors="replace"))
        header = next(reader)
        print("Header in MIETIC.csv:", header)
        row1 = next(reader)
        print("Row 1 length:", len(row1))
        for col, val in zip(header, row1):
            print(f"  {col}: {val[:100]}...")
