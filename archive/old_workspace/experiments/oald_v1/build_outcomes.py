"""Build outcome arrays aligned to the existing cohorts (local, derived; aggregates printed only).
MC-MED: aligned to data/mm_mcmed/data.npz (same filter+order as scripts/mm/build_mcmed.py; alignment asserted).
MIMIC: aligned to results/mm_agefree/mimic_cohort.npz (train then val parquet rows, none excluded; alignment asserted via subject_id).
Outcomes are NEVER model inputs."""
import zipfile, numpy as np, pandas as pd
from pathlib import Path
ROOT=Path(r"C:/Users/bhuta/Desktop/MediTriageAI_Data_Engine"); OUT=ROOT/"results/oald_v1"
ESI={"1-Resuscitation","2-Emergent","3-Urgent","4-Semi-Urgent","5-Non-Urgent"}
z=np.load(ROOT/"data/mm_mcmed/data.npz")
d=pd.read_csv(ROOT/"data/mc_med/visits.csv",usecols=["MRN","Triage_acuity","ED_dispo","DC_dispo","ED_LOS","Hosp_LOS"])
d=d[d.Triage_acuity.isin(ESI)].reset_index(drop=True)
assert len(d)==len(z["urg"]) and (d.MRN.to_numpy()==z["mrn"]).all(), "MC-MED alignment failed"
ed=d.ED_dispo.fillna("NA")
mc=dict(admit=ed.isin(["Inpatient","Observation","ICU"]).to_numpy(np.int8), admit_strict=ed.isin(["Inpatient","ICU"]).to_numpy(np.int8),
        obs=(ed=="Observation").to_numpy(np.int8), icu=(ed=="ICU").to_numpy(np.int8),
        hosp_death=(d.DC_dispo=="Expired").to_numpy(np.int8), valid=ed.isin(["Discharge","Inpatient","Observation","ICU"]).to_numpy(np.int8))
# MIMIC
mc_c=np.load(ROOT/"results/mm_agefree/mimic_cohort.npz")
p=pd.concat([pd.read_parquet(ROOT/"data/mimic_iv_ed/splits"/f"{s}.parquet",columns=["subject_id","stay_id"]) for s in ("train","val")],ignore_index=True)
assert len(p)==len(mc_c["urg"]) and (p.subject_id.to_numpy()==mc_c["subject"]).all(), "MIMIC alignment failed"
zf=zipfile.ZipFile(r"C:\Users\bhuta\Documents\08 Software\Zips & Archives\mimic-iv-ed-2.2.zip")
e=pd.read_csv(zf.open("mimic-iv-ed-2.2/ed/edstays.csv.gz"),compression="gzip",usecols=["stay_id","disposition"])
m=p.merge(e,on="stay_id",how="left"); assert len(m)==len(p)
disp=m.disposition.fillna("NA")
mi=dict(admit=(disp=="ADMITTED").to_numpy(np.int8), ed_death=(disp=="EXPIRED").to_numpy(np.int8),
        valid=disp.isin(["HOME","ADMITTED"]).to_numpy(np.int8))   # exclude TRANSFER/LWBS/ELOPED/LAMA/OTHER/EXPIRED from admit-vs-discharge evaluation
np.savez_compressed(OUT/"outcomes.npz",**{f"mc_{k}":v for k,v in mc.items()},**{f"mi_{k}":v for k,v in mi.items()})
def rate(a,v,y):
    return {int(k):(round(float(a[(y==k)&(v==1)].mean()),3) if ((y==k)&(v==1)).any() else None) for k in range(4)}
print("MC-MED n",len(d),"valid",int(mc["valid"].sum()),"admit rate",round(float(mc["admit"][mc["valid"]==1].mean()),3),"strict",round(float(mc["admit_strict"][mc["valid"]==1].mean()),3),"icu",round(float(mc["icu"].mean()),4),"hosp_death",round(float(mc["hosp_death"].mean()),4))
print("MC-MED admit rate by urgency class (Low..Crit)",rate(mc["admit"],mc["valid"],z["urg"]))
print("MC-MED icu rate by class",{k:round(float(mc["icu"][z["urg"]==k].mean()),3) for k in range(4)})
print("MIMIC n",len(p),"valid(HOME/ADMITTED)",int(mi["valid"].sum()),"admit rate",round(float(mi["admit"][mi["valid"]==1].mean()),3),"ED deaths",int(mi["ed_death"].sum()))
print("MIMIC admit rate by urgency class",rate(mi["admit"],mi["valid"],mc_c["urg"]))
print("MIMIC dispositions share",disp.value_counts(normalize=True).round(4).to_dict())
