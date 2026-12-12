import zipfile, csv, io, sys
from collections import Counter
from pathlib import Path
import pandas as pd

sys.stdout.reconfigure(encoding='utf-8')
mietic_path = Path(r"C:\Users\bhuta\Downloads\mimic-iv-ext-triage-instruction-corpus-1.0.0.zip")

print("=" * 70)
print("DEEP DIVE: MIETIC PROVENANCE & DISTRIBUTIONS")
print("=" * 70)

with zipfile.ZipFile(mietic_path, "r") as z:
    # 1. Full README
    readme = z.read("mimic-iv-ext-triage-instruction-corpus-1.0.0/README.md").decode("utf-8", errors="replace")
    print("\n--- FULL README.md ---")
    print(readme)
    
    # 2. MIETIC.csv distribution
    print("\n--- MIETIC.csv DETAILED STATS ---")
    with z.open("mimic-iv-ext-triage-instruction-corpus-1.0.0/MIETIC.csv") as f:
        reader = csv.DictReader(io.TextIOWrapper(f, encoding="utf-8", errors="replace"))
        target_counts = Counter()
        cat_counts = Counter()
        cat_target = Counter()
        n = 0
        input_lengths = []
        output_lengths = []
        for row in reader:
            n += 1
            t = row["Target"].strip()
            c = row["Category"].strip()
            target_counts[t] += 1
            cat_counts[c] += 1
            cat_target[(c, t)] += 1
            input_lengths.append(len(row["Input"]))
            output_lengths.append(len(row["Output"]))
            
    print(f"Total Rows: {n:,}")
    print("\nTarget (ESI) Counts in MIETIC.csv:")
    for k in sorted(target_counts.keys()):
        cnt = target_counts[k]
        print(f"  {k:15s}: {cnt:6,d} ({100*cnt/n:6.2f}%)")
    
    print("\nCategory Counts in MIETIC.csv:")
    for k, cnt in cat_counts.most_common():
        print(f"  {k:20s}: {cnt:6,d} ({100*cnt/n:6.2f}%)")
        
    print("\nCategory x Target breakdown:")
    for (c, t), cnt in sorted(cat_target.items()):
        print(f"  Category: {c:20s} | Target: {t:10s} | Count: {cnt:6,d}")
        
    s_in = pd.Series(input_lengths)
    s_out = pd.Series(output_lengths)
    print(f"\nInput character length: mean={s_in.mean():.1f}, median={s_in.median():.1f}, min={s_in.min()}, max={s_in.max()}")
    print(f"Output character length: mean={s_out.mean():.1f}, median={s_out.median():.1f}, min={s_out.min()}, max={s_out.max()}")
    
    # 3. MIETIC-validate-samples.csv inspection
    print("\n--- MIETIC-validate-samples.csv FULL INSPECTION ---")
    with z.open("mimic-iv-ext-triage-instruction-corpus-1.0.0/MIETIC-validate-samples.csv") as f:
        reader = csv.DictReader(io.TextIOWrapper(f, encoding="utf-8", errors="replace"))
        val_rows = list(reader)
    print(f"Total validation rows: {len(val_rows)}")
    val_esi = Counter(r["ESI"] for r in val_rows)
    val_decision = Counter(r["Final Decision"] for r in val_rows)
    print("Validation sample ESI distribution:", dict(val_esi))
    print("Validation sample Final Decisions:", dict(val_decision))
    print("Validation Columns:", list(val_rows[0].keys()))
    
    # Check if stay_id is present in validation samples!
    print("\nFirst 3 validation samples stay_id / subject_id / ESI:")
    for r in val_rows[:3]:
        print(f"  stay_id: {r.get('stay_id')}, subject_id: {r.get('subject_id')}, ESI: {r.get('ESI')}, Decision: {r.get('Final Decision')}, text_len: {len(r.get('tiragecase', ''))}")
