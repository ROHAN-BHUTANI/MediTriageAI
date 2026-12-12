"""Build the MC-MED multimodal multi-task dataset (local only; credentialed PhysioNet data never leaves the machine).

Tasks (original MediTriageAI objectives, adapted to what MC-MED actually supports):
  urgency   : Triage_acuity (ESI)  -> 4 levels  {0 Low (ESI 4-5), 1 Medium (3), 2 High (2), 3 Critical (1)}
  specialist: Admit_service (only for admitted visits) -> the 13 original specialist classes; others masked (-1)
No label is derived from another label. Outputs: data/mm_mcmed/{data.npz,meta.json}
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "mm_mcmed"
SEED = 20261201
SPEC = ["CARDIO_PULM", "ED", "ENT_OPHTHALMO", "GEN_MED", "GI", "NEURO", "OBGYN", "ONCOLOGY_HEME", "ORTHO", "PEDS",
        "PSYCH", "RENAL_URO", "SURGERY"]
MAP = {
    "CARDIO_PULM": ["Cardiology", "Cardiovascular Medicine", "Cardiology Transplant", "Cardiology Arrhythmia",
                    "Cardiology Interventional", "Pulmonary", "Pulmonary Hypertension", "Pulmonary Transplant",
                    "Cystic Fibrosis Adult", "Cardiovascular ICU", "Cath-Angio"],
    "ED": ["Emergency Medicine", "Emergency", "Critical Care", "Emergency Critical Care"],
    "ENT_OPHTHALMO": ["ENT", "Ophthalmology"],
    "GEN_MED": ["Medicine", "General Medicine (University)", "General Medicine (PAMF)", "General Medicine (T)"],
    "GI": ["Gastroenterology", "GI/Liver", "Hepatology", "Liver Transplant"],
    "NEURO": ["Neurology", "Neurology/Stroke Svc", "Neurocritical Care"],
    "OBGYN": ["Gynecology", "Obstetrics"],
    "ONCOLOGY_HEME": ["Oncology", "Hematology", "Hematology/Oncology", "Bone Marrow Transplant", "Gyn-Oncology"],
    "ORTHO": ["Orthopaedic Surgery"],
    "PSYCH": ["Psychiatry", "Geriatric Psychiatry"],
    "RENAL_URO": ["Urology", "Nephrology", "Kidney & Kidney/Pancreas"],
    "SURGERY": ["General Surgery", "Trauma", "Vascular Surgery", "Cardiac Surgery", "Thoracic Surgery",
                "Plastic Surgery", "Transplant Surgery", "Hand Surgery", "Neurosurgery", "Spinal Surgery",
                "ICU Trauma/GenSurg"],
}
S2C = {s: SPEC.index(c) for c, ss in MAP.items() for s in ss}
ESI2U = {"1-Resuscitation": 3, "2-Emergent": 2, "3-Urgent": 1, "4-Semi-Urgent": 0, "5-Non-Urgent": 0}
VIT = ["Triage_Temp", "Triage_HR", "Triage_RR", "Triage_SpO2", "Triage_SBP", "Triage_DBP"]
ARR = ["EMS", "Walk-in", "Private Car", "Other"]


def embed(strings, batch=256):
    p = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    tok, m = AutoTokenizer.from_pretrained(p), AutoModel.from_pretrained(p).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(strings), batch):
            b = tok(strings[i:i + batch], padding=True, truncation=True, max_length=32, return_tensors="pt")
            h = m(**b).last_hidden_state
            mk = b["attention_mask"].unsqueeze(-1).float()
            e = (h * mk).sum(1) / mk.sum(1).clamp_min(1)
            out.append(torch.nn.functional.normalize(e, dim=1).numpy())
    return np.concatenate(out).astype(np.float32)


def main():
    if (OUT / "data.npz").exists():
        sys.exit("refusing to overwrite")
    OUT.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(ROOT / "data" / "mc_med" / "visits.csv",
                    usecols=["MRN", "CSN", "Age", "Gender", "Means_of_arrival", "Triage_acuity", "CC", "Admit_service"] + VIT)
    n0 = len(d)
    d = d[d.Triage_acuity.isin(ESI2U)].reset_index(drop=True)
    d["urg"] = d.Triage_acuity.map(ESI2U)
    d["spec"] = d.Admit_service.map(S2C).fillna(-1).astype(int)
    d["cc"] = d.CC.fillna("").astype(str).str.lower().str.strip()
    # structured block: vitals (raw), missing mask, age, gender, arrival one-hot
    V = d[VIT].to_numpy(np.float32)
    M = np.isnan(V).astype(np.float32)
    arr = d.Means_of_arrival.where(d.Means_of_arrival.isin(ARR), "Other")
    A = np.stack([(arr == a).to_numpy(np.float32) for a in ARR], 1)
    age = d.Age.to_numpy(np.float32)[:, None]
    male = (d.Gender == "M").to_numpy(np.float32)[:, None]
    # patient-grouped split
    rs = np.random.default_rng(SEED)
    pids = rs.permutation(d.MRN.unique())
    k1, k2 = int(0.70 * len(pids)), int(0.85 * len(pids))
    grp = {p: 0 for p in pids[:k1]} | {p: 1 for p in pids[k1:k2]} | {p: 2 for p in pids[k2:]}
    split = d.MRN.map(grp).to_numpy()
    uniq, inv = np.unique(d.cc.to_numpy(), return_inverse=True)
    E = embed(uniq.tolist())
    np.savez_compressed(OUT / "data.npz", vit=V, miss=M, age=age, male=male, arr=A, urg=d.urg.to_numpy(),
                        spec=d.spec.to_numpy(), split=split, cc_id=inv, emb=E, mrn=d.MRN.to_numpy())
    json.dump({"n_raw": n0, "n_used": len(d), "dropped_missing_esi": n0 - len(d), "spec_classes": SPEC,
               "mapping": MAP, "excluded_services": sorted(set(d.Admit_service.dropna()) - set(S2C)),
               "split_seed": SEED, "split_sizes": {int(k): int((split == k).sum()) for k in (0, 1, 2)},
               "split_patients": {int(k): int(len(set(d.MRN[split == k]))) for k in (0, 1, 2)},
               "urgency_labels": ["Low", "Medium", "High", "Critical"], "unique_cc": int(len(uniq))},
              open(OUT / "meta.json", "w"), indent=1)
    print("ok", len(d), "unique cc", len(uniq))


if __name__ == "__main__":
    main()
