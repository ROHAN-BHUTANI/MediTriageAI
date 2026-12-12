import json
from pathlib import Path
import pandas as pd

REPO_ROOT = Path(r"c:\Users\bhuta\Desktop\MediTriageAI_Data_Engine")
results_path = REPO_ROOT / "scratch" / "adapter_audit_results.json"

with open(results_path, "r", encoding="utf-8") as f:
    audit_res = json.load(f)

# Let's inspect the results to see if there are any specific issues or bugs:
# Key findings from audit_adapters.py:
# 1. kaggle_medical_triage:
#    - Files present: train-00000-of-00001.parquet and validation-00000-of-00001.parquet
#    - Adapter behavior: `parquet_files = list(raw_dir.rglob("*.parquet"))` and `df = pd.read_parquet(parquet_files[0])`.
#    - BUG/ISSUE: It ONLY reads `parquet_files[0]` (train split) and silently ignores `validation-00000-of-00001.parquet` (validation split)!
# 2. meddialog_en:
#    - raw text samples contain Chinese characters (e.g. 强直性脊柱炎...)!
#    - Adapter sets "language": "en" hardcoded, even though the raw text in merged-MedDialog.json has Chinese text!
# 3. neiss:
#    - raw_text has 10,700 nulls! In adapter line 40:
#      `valid_mask = (chunk_df["Narrative_1"] != "") & (chunk_df["Narrative_1"].str.lower() != "nan")`
#      Wait! `astype(str)` turns `None`/`NaN` into `"nan"`, which is filtered out, but wait, null_counts of raw_text recorded 10,700? Wait, let's check why!
# 4. Department label mapping across datasets:
#    - kaggle_medical_triage emits raw specialty strings ("Cardiology", "Emergency Medicine", "Neurology", etc.) instead of the standard department codes ("CARDIO_PULM", "ED", "NEURO", etc.)!
# 5. Schema consistency across adapters:
#    - 4 adapters (chatdoctor_icliniq, mtsamples, symptom2disease) emit tracking_id / seed_id / text etc.
#    - 6 adapters (chatdoctor_healthcaremagic, fedmml_ed_triage, kaggle_medical_triage, meddialog_en, neiss, nhamcs_ed, pmc_patients) emit a minimal subset of columns.
#    - Stage 1 of Orchestrator injects `id` = `{source}::{idx:08d}`.
#    - Stage 3 of Orchestrator fills missing schema columns (`dataset_source`, `raw_text`, `triage_level`, `department`, `language`).

print("Audit findings summary ready.")
