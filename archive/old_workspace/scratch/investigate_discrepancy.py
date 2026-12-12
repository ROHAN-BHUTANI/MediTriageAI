import json
from pathlib import Path

REPO_ROOT = Path(r"c:\Users\bhuta\Desktop\MediTriageAI_Data_Engine")
with open(REPO_ROOT / "scratch" / "reconciliation_results.json") as f:
    data = json.load(f)

emitted_map = {k: v["emitted"] for k, v in data.items()}

total_emitted = sum(emitted_map.values())
print(f"Sum of emitted per dataset in JSON audit: {total_emitted}")
print(f"Reported figure in narrative prompt: 10,471,061")
print(f"Difference: {total_emitted - 10471061}")

# Check if 10471061 came from a run where NEISS or meddialog or another dataset had different counts or null filtering
# In calc_cross_dups.py output:
# neiss processed: 7,315,729 (7326429 - 10700 nulls = 7315729)
neiss_filtered = 7315729
sum_with_filtered_neiss = (total_emitted - 7326429) + neiss_filtered
print(f"Sum if NEISS text nulls (10,700) are excluded: {sum_with_filtered_neiss}")
print(f"Difference between 10473323 and 10471061: {sum_with_filtered_neiss - 10471061}")

# What is 2262?
# Check if 2262 is (mtsamples 4999 - 2628 dups) = 2371...
# Check if 2262 is (fedmml_ed_triage 3057 dups - 795)?
# What if 10471061 is an imprecise/approximate figure ("approximately 10.47M") mentioned in executive documentation?
