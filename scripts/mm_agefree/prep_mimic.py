"""Build the MIMIC-IV-ED external cohort (train + val partitions ONLY; the sealed test partition is never opened).
No MIMIC statistic is fitted: vitals use MC-MED training median/sd at evaluation time; embeddings use the frozen MC-MED encoder function."""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mm"))
from build_mcmed import embed  # noqa: E402
from mm_lib import ROOT  # noqa: E402

OUT = ROOT / "results" / "mm_agefree"
COLS = ["subject_id", "stay_id", "mimic_esi", "chiefcomplaint", "temperature", "heartrate", "resprate", "o2sat", "sbp", "dbp",
        "arrival_transport", "gender"]  # age, pain, race, intime, split label deliberately not loaded
ESI2U = {1: 3, 2: 2, 3: 1, 4: 0, 5: 0}
EMS = {"AMBULANCE", "HELICOPTER"}


def main():
    if (OUT / "mimic_cohort.npz").exists():
        sys.exit("refusing to overwrite")
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    parts = []
    for s in ("train", "val"):
        p = ROOT / "data" / "mimic_iv_ed" / "splits" / f"{s}.parquet"
        d = pd.read_parquet(p, columns=COLS)
        d["partition"] = s
        parts.append(d)
    d = pd.concat(parts, ignore_index=True)
    ex = {"rows_loaded": int(len(d)), "patients_loaded": int(d.subject_id.nunique())}
    ok_esi = d.mimic_esi.isin(list(ESI2U))
    cc = d.chiefcomplaint.fillna("").astype(str).str.lower().str.strip()
    ex["excluded_missing_or_invalid_esi"] = int((~ok_esi).sum())
    ex["empty_chief_complaint_kept_as_empty_text"] = int((cc == "").sum())
    ex["duplicate_stay_ids"] = int(d.stay_id.duplicated().sum())
    d, cc = d[ok_esi].reset_index(drop=True), cc[ok_esi].reset_index(drop=True)
    ex["eligible_stays"] = int(len(d))
    ex["eligible_patients"] = int(d.subject_id.nunique())
    ex["patients_with_multiple_stays"] = int((d.groupby("subject_id").size() > 1).sum())
    V = d[["temperature", "heartrate", "resprate", "o2sat", "sbp", "dbp"]].to_numpy(np.float32).copy()
    V[:, 0] = (V[:, 0] - 32.0) * 5.0 / 9.0  # F -> C
    ex["vital_missing_share"] = dict(zip(["temperature", "heartrate", "resprate", "o2sat", "sbp", "dbp"], np.isnan(V).mean(0).round(4).tolist()))
    uniq, inv = np.unique(cc.to_numpy(), return_inverse=True)
    ex["unique_normalised_complaints"] = int(len(uniq))
    E = embed(uniq.tolist())
    ems = d.arrival_transport.isin(EMS).to_numpy(np.float32)
    other = np.stack([(d.gender == "M").to_numpy(np.float32), ems, np.zeros(len(d), np.float32), np.zeros(len(d), np.float32), 1 - ems], 1)
    ex["arrival_counts"] = d.arrival_transport.value_counts().to_dict()
    ex["urgency_counts"] = {k: int(v) for k, v in zip(["Low", "Medium", "High", "Critical"], np.bincount(d.mimic_esi.map(ESI2U).to_numpy(), minlength=4))}
    np.savez_compressed(OUT / "mimic_cohort.npz", vit=V, other=other, urg=d.mimic_esi.map(ESI2U).to_numpy(), cc_id=inv, emb=E,
                        subject=d.subject_id.to_numpy(), partition=(d.partition == "val").to_numpy())
    (OUT / "mimic_exclusion_report.json").write_text(json.dumps(ex, indent=1))
    print(json.dumps(ex, indent=1))


if __name__ == "__main__":
    main()
