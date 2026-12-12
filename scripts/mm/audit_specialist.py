"""Specialist-label audit on MC-MED: who has an observed label, and how labelled and unlabelled visits differ (aggregates only)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_mcmed import ESI2U, S2C  # noqa: E402
from mm_lib import DATA, ROOT  # noqa: E402

d = pd.read_csv(ROOT / "data/mc_med/visits.csv", usecols=["Triage_acuity", "ED_dispo", "Admit_service", "Age", "Triage_HR", "Triage_SpO2", "Triage_SBP", "CC"])
d = d[d.Triage_acuity.isin(ESI2U)].reset_index(drop=True)
z = np.load(DATA / "data.npz")
assert len(d) == len(z["urg"])
lab = z["spec"] >= 0
sp = z["split"]
out = {"n_visits": int(len(d)), "n_labelled": int(lab.sum()), "share_labelled": float(lab.mean()),
       "labelled_by_split": {int(k): int((lab & (sp == k)).sum()) for k in (0, 1, 2)},
       "admit_service_present_but_unmapped": int((d.Admit_service.notna() & ~lab).sum()),
       "ed_dispo_of_labelled": d.ED_dispo[lab].value_counts().to_dict(),
       "ed_dispo_of_unlabelled": d.ED_dispo[~lab].value_counts().to_dict(),
       "labelled_share_by_urgency": {u: float(lab[z["urg"] == i].mean()) for i, u in enumerate(["Low", "Medium", "High", "Critical"])},
       "urgency_mix_labelled": {u: float((z["urg"][lab] == i).mean()) for i, u in enumerate(["Low", "Medium", "High", "Critical"])},
       "urgency_mix_unlabelled": {u: float((z["urg"][~lab] == i).mean()) for i, u in enumerate(["Low", "Medium", "High", "Critical"])},
       "age_mean_labelled": float(d.Age[lab].mean()), "age_mean_unlabelled": float(d.Age[~lab].mean()),
       "hr_mean_labelled": float(d.Triage_HR[lab].mean()), "hr_mean_unlabelled": float(d.Triage_HR[~lab].mean()),
       "spo2_mean_labelled": float(d.Triage_SpO2[lab].mean()), "spo2_mean_unlabelled": float(d.Triage_SpO2[~lab].mean()),
       "test_class_counts": np.bincount(z["spec"][(sp == 2) & lab], minlength=13).tolist(),
       "all_class_counts": np.bincount(z["spec"][lab], minlength=13).tolist()}
(ROOT / "results/mm/specialist_audit.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
