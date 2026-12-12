"""Re-do the label-free prior-shift (EM, Saerens) comparator with the correct source prior. Models were trained with sqrt-inverse-frequency
class weights, so their effective training prior is proportional to pi_k * w_k = sqrt(pi_k), not the empirical pi_k (the first diagnostic
used the empirical prior and collapsed). Saved predictions only."""
import json, numpy as np
from pathlib import Path
from sklearn.metrics import f1_score
ROOT=Path(r"C:/Users/bhuta/Desktop/MediTriageAI_Data_Engine"); AF=ROOT/"results/mm_agefree"
z=np.load(ROOT/"data/mm_mcmed/data.npz"); te=z["split"]==2; ymc=z["urg"][te]; ymi=np.load(AF/"mimic_cohort.npz")["urg"]
pi=np.bincount(z["urg"][z["split"]==0],minlength=4)/(z["split"]==0).sum(); eff=np.sqrt(pi); eff/=eff.sum()
def em(P,src,it=200):
    t=src.copy()
    for _ in range(it):
        Q=P*(t/src); Q/=Q.sum(1,keepdims=True); t=Q.mean(0)
    return Q,t
out={}
for a in ["text_mt","struct_mt","concat_mt","gated_plain_mt","gated_ind_mt","gated_aug_noind_mt","concat_ind_aug_mt","proposed_mt"]:
    r={}
    for d,y,f in (("mcmed",ymc,lambda s:AF/f"runs/{a}_s{s}_mcmed_test_probs.npz"),("mimic",ymi,lambda s:AF/f"mimic_probs/{a}_s{s}.npz")):
        v=[];t=[];ut=[];cr=[]
        for s in (0,1,2):
            P=np.load(f(s))["urg"]; Q,tp=em(P,eff); p=Q.argmax(1)
            v.append(f1_score(y,p,labels=[0,1,2,3],average="macro")); t.append(tp.tolist())
            ut.append(((y>=2)&(p<2)).sum()/(y>=2).sum()); cr.append(((p==3)&(y==3)).sum()/(y==3).sum())
        r[d]={"em_macro_f1":float(np.mean(v)),"em_est_prior":np.mean(t,0).tolist(),"true_prior":(np.bincount(y)/len(y)).tolist(),"em_under_triage":float(np.mean(ut)),"em_crit_recall":float(np.mean(cr))}
    out[a]=r; print(a,round(r["mcmed"]["em_macro_f1"],3),round(r["mimic"]["em_macro_f1"],3),[round(x,3) for x in r["mimic"]["em_est_prior"]],flush=True)
json.dump(out,open(Path(__file__).resolve().parent/"diag_em_fix_output.json","w"),indent=1)
