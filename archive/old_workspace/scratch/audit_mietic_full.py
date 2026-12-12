import zipfile, csv, io, sys
from pathlib import Path
from collections import Counter
import pandas as pd

sys.stdout.reconfigure(encoding='utf-8')
mietic_path = Path(r"C:\Users\bhuta\Downloads\mimic-iv-ext-triage-instruction-corpus-1.0.0.zip")

print("=" * 70)
print("COMPREHENSIVE AUDIT OF MIETIC.csv & VALIDATION SAMPLES")
print("=" * 70)

with zipfile.ZipFile(mietic_path, "r") as z:
    with z.open("mimic-iv-ext-triage-instruction-corpus-1.0.0/MIETIC.csv") as f:
        reader = csv.DictReader(io.TextIOWrapper(f, encoding="utf-8", errors="replace"))
        instructions = Counter()
        output_ends = Counter()
        input_lens = []
        output_lens = []
        rows = list(reader)

    print(f"Total Rows in MIETIC.csv: {len(rows):,}")
    
    for r in rows:
        inst = r["instruction"].strip()
        # Find type of instruction
        first_line = inst.split("\n")[0].strip()
        instructions[first_line] += 1
        input_lens.append(len(r["input"]))
        output_lens.append(len(r["output"]))

    print("\n--- INSTRUCTION TYPES IN MIETIC.csv ---")
    for k, v in instructions.most_common(20):
        print(f"  [{v:5d}]: {k[:100]}")
        
    s_in = pd.Series(input_lens)
    s_out = pd.Series(output_lens)
    print(f"\nInput length (chars):  mean={s_in.mean():.1f}, median={s_in.median():.1f}, p25={s_in.quantile(0.25):.1f}, p75={s_in.quantile(0.75):.1f}, min={s_in.min()}, max={s_in.max()}")
    print(f"Output length (chars): mean={s_out.mean():.1f}, median={s_out.median():.1f}, p25={s_out.quantile(0.25):.1f}, p75={s_out.quantile(0.75):.1f}, min={s_out.min()}, max={s_out.max()}")

    # Inspect sample rows for different instructions
    print("\n--- SAMPLE ROWS BY INSTRUCTION TYPE ---")
    seen_types = set()
    for r in rows:
        first_line = r["instruction"].strip().split("\n")[0].strip()
        if first_line not in seen_types and len(seen_types) < 5:
            seen_types.add(first_line)
            print("\n" + "="*50)
            print(f"INSTRUCTION:\n{r['instruction'][:300]}...")
            print(f"\nINPUT:\n{r['input'][:400]}...")
            print(f"\nOUTPUT:\n{r['output'][:400]}...")

    # Now let's inspect MIETIC-validate-samples.csv
    print("\n" + "=" * 70)
    print("INSPECTING MIETIC-validate-samples.csv")
    print("=" * 70)
    with z.open("mimic-iv-ext-triage-instruction-corpus-1.0.0/MIETIC-validate-samples.csv") as f:
        reader = csv.DictReader(io.TextIOWrapper(f, encoding="utf-8", errors="replace"))
        val_rows = list(reader)
        
    print(f"Total Validation Samples: {len(val_rows)}")
    print("Columns in validation samples:", list(val_rows[0].keys()))
    
    val_esi_counts = Counter(r["ESI"] for r in val_rows)
    print("\nESI distribution in 50 validation samples:")
    for k, v in sorted(val_esi_counts.items()):
        print(f"  ESI {k}: {v:2d} ({100*v/len(val_rows):.1f}%)")
        
    # Check if stay_id or subject_id are present in the validation samples!
    print("\nFirst 3 validation samples:")
    for i, r in enumerate(val_rows[:3]):
        print(f"\nSample {i}:")
        print(f"  stay_id: {r.get('stay_id')}")
        print(f"  subject_id: {r.get('subject_id')}")
        print(f"  hadm_id: {r.get('hadm_id')}")
        print(f"  ESI: {r.get('ESI')}")
        print(f"  Expert 1: {r.get('Expert 1 Opinion')}")
        print(f"  Expert 2: {r.get('Expert 2 Opinion')}")
        print(f"  Expert 3: {r.get('Expert 3 Opinion')}")
        print(f"  Final Decision: {r.get('Final Decision')}")
        print(f"  Triage case text:\n{r.get('tiragecase')[:300]}...")
