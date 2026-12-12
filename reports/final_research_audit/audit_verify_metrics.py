"""Independent audit (read-only): recompute every metric from SAVED PREDICTIONS with sklearn, re-implement the patient bootstrap,
run paired architecture comparisons, prevalence-reweighting and complaint-seen/unseen diagnostics. No training. Aggregates only."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, roc_auc_score, f1_score

ROOT = Path(r"C:/Users/bhuta/Desktop/MediTriageAI_Data_Engine")
OUT = Path(__file__).resolve().parent
AF = ROOT / "results/mm_agefree"
ARCHS = ["text_mt","struct_mt","concat_mt","gated_plain_mt","gated_ind_mt","gated_aug_noind_mt","concat_ind_aug_mt","proposed_mt"]
SEEDS = (0,1,2); L = [0,1,2,3]
S = json.load(open(AF/"summary_agefree.json"))
z = np.load(ROOT/"data/mm_mcmed/data.npz"); te = z["split"]==2
ymc, mrn = z["urg"][te], z["mrn"][te]
mc = np.load(AF/"mimic_cohort.npz"); ymi, subj = mc["urg"], mc["subject"]
def sk(P,y):
    pred=P.argmax(1); cm=confusion_matrix(y,pred,labels=L)
    p,r,f,s=precision_recall_fscore_support(y,pred,labels=L,zero_division=0)
    return dict(macro_f1=f1_score(y,pred,labels=L,average="macro",zero_division=0),
        weighted_f1=f1_score(y,pred,labels=L,average="weighted",zero_division=0),
        crit_recall=r[3],crit_precision=p[3],under_triage=cm[2:,:2].sum()/cm[2:].sum(),
        auroc_highcrit=roc_auc_score(y>=2,P[:,2]+P[:,3]),accuracy=np.trace(cm)/cm.sum(),
        cm=cm,p=p,r=r,f=f,n_pred_crit=int(cm[:,3].sum()))
def load(tag,a,s):
    if tag=="orig": return np.load(ROOT/f"results/mm/runs/{a}_s{s}_test_probs.npz")["urg"]
    if tag=="af_mc": return np.load(AF/f"runs/{a}_s{s}_mcmed_test_probs.npz")["urg"]
    return np.load(AF/f"mimic_probs/{a}_s{s}.npz")["urg"]
Y={"orig":ymc,"af_mc":ymc,"af_mi":ymi}
res={"A2":{}, "maxdiff":{}, "zero_crit_pred":[]}
mx=dict(macro_f1=0,crit_recall=0,crit_precision=0,under_triage=0,auroc_highcrit=0,confusion=0,per_class=0,agg_mean=0,agg_sd=0)
K={"orig":"orig_mcmed","af_mc":"af_mcmed","af_mi":"af_mimic"}
M={}  # (tag,a,s)-> metrics
for a in ARCHS:
    for tag in ("orig","af_mc","af_mi"):
        vals=[]
        for s in SEEDS:
            P=load(tag,a,s); m=sk(P,Y[tag]); M[(tag,a,s)]=m; vals.append(m)
            if m["n_pred_crit"]==0: res["zero_crit_pred"].append([tag,a,s])
            rep=[r for r in S["archs"][a]["per_seed"][K[tag]] if r["seed"]==s][0]
            for k in ("macro_f1","crit_recall","crit_precision","under_triage","auroc_highcrit"):
                mx[k]=max(mx[k],abs(m[k]-rep[k]))
            mx["confusion"]=max(mx["confusion"],np.abs(m["cm"]-np.array(rep["confusion"])).max())
            mx["per_class"]=max(mx["per_class"],np.abs(m["f"]-np.array(rep["f1"])).max(),np.abs(m["r"]-np.array(rep["recall"])).max(),np.abs(m["p"]-np.array(rep["precision"])).max())
        for k in ("macro_f1","crit_recall","crit_precision","under_triage","auroc_highcrit"):
            v=np.array([m[k] for m in vals]); rp=S["archs"][a][K[tag]][k]
            mx["agg_mean"]=max(mx["agg_mean"],abs(v.mean()-rp[0])); mx["agg_sd"]=max(mx["agg_sd"],abs(v.std(ddof=1)-rp[1]))
res["maxdiff"]={k:float(v) for k,v in mx.items()}
res["n_checkpoint_dataset_evals_verified"]=len(M)
# trivial baselines
def triv(y,c):
    p=np.full(len(y),c); cm=confusion_matrix(y,p,labels=L); f=f1_score(y,p,labels=L,average="macro",zero_division=0)
    return dict(macro_f1=float(f),under_triage=float(cm[2:,:2].sum()/cm[2:].sum()))
res["baselines"]={n:{c:triv(y,i) for c,i in (("all_Medium",1),("all_High",2))} for n,y in (("mcmed_test",ymc),("mimic",ymi))}
res["prevalence"]={"mcmed_test":(np.bincount(ymc)/len(ymc)).round(4).tolist(),"mimic":(np.bincount(ymi)/len(ymi)).round(4).tolist()}
# ---- bootstrap (own implementation, patient level) ----
B=1000
def prep(cl):
    _,pid=np.unique(cl,return_inverse=True); return pid,pid.max()+1
def mets(y,p,w):
    cm=np.bincount(y*4+p,weights=w,minlength=16).reshape(4,4); tp=np.diag(cm); sup=cm.sum(1); pr=cm.sum(0)
    f1=np.where(sup+pr>0,2*tp/np.maximum(sup+pr,1e-12),0.0)
    return np.array([f1.mean(), tp[3]/max(sup[3],1e-12), tp[3]/pr[3] if pr[3]>0 else np.nan, cm[2:,:2].sum()/cm[2:].sum()])
def boot(y,cl,preds,seed,B=B):
    pid,n=prep(cl); rng=np.random.default_rng(seed)
    out={k:np.zeros((B,4)) for k in preds}; nan_prec=0
    for b in range(B):
        samp=rng.integers(0,n,n); cnt=np.bincount(samp,minlength=n); w=cnt[pid].astype(float)
        for k,p in preds.items(): out[k][b]=mets(y,p,w)
    return out
# literal-duplication equivalence check on one resample
pid,n=prep(subj); rng=np.random.default_rng(5); samp=rng.integers(0,n,n); cnt=np.bincount(samp,minlength=n)
idx=np.repeat(np.arange(len(ymi)),cnt[pid]); pm=load("af_mi","proposed_mt",0).argmax(1)
res["bootstrap_equivalence_maxabs"]=float(np.abs(mets(ymi[idx],pm[idx],None)-mets(ymi,pm,cnt[pid].astype(float))).max())
# patient integrity
res["patients"]={"mcmed_test_visits":int(len(ymc)),"mcmed_test_patients":int(len(set(mrn))),"mimic_stays":int(len(ymi)),"mimic_patients":int(len(set(subj)))}
res["mrn_split_overlap"]={f"{a}{b}":len(set(z["mrn"][z["split"]==a])&set(z["mrn"][z["split"]==b])) for a,b in ((0,1),(0,2),(1,2))}
pm_={k:{a:np.mean([M[(k,a,s)]["macro_f1"] for s in SEEDS]) for a in ARCHS} for k in ("orig","af_mc","af_mi")}
preds_mc={("o",a,s):load("orig",a,s).argmax(1) for a in ARCHS for s in SEEDS}|{("f",a,s):load("af_mc",a,s).argmax(1) for a in ARCHS for s in SEEDS}
preds_mi={("f",a,s):load("af_mi",a,s).argmax(1) for a in ARCHS for s in SEEDS}
bmc=boot(ymc,mrn,preds_mc,424242); bmi=boot(ymi,subj,preds_mi,424243)
names=["macro_f1","crit_recall","crit_precision","under_triage"]
def avg(bd,t,a): return np.nanmean([bd[(t,a,s)] for s in SEEDS],0)
def ci(x): return [float(np.nanmean(x)),float(np.nanpercentile(x,2.5)),float(np.nanpercentile(x,97.5))]
res["boot_ci"]={"mimic":{a:{n:ci(avg(bmi,"f",a)[:,i]) for i,n in enumerate(names)} for a in ARCHS},
                "mcmed_af":{a:{n:ci(avg(bmc,"f",a)[:,i]) for i,n in enumerate(names)} for a in ARCHS}}
res["boot_ci_diff_from_reported_maxabs"]={d:max(abs(res["boot_ci"][d][a][n][j]-S["archs"][a]["boot_ci"][("af_mimic" if d=="mimic" else "af_mcmed")][n][j]) for a in ARCHS for n in names for j in range(3)) for d in ("mimic","mcmed_af")}
res["nan_crit_precision_boot_draws"]=int(sum(np.isnan(v[:,2]).sum() for v in list(bmc.values())+list(bmi.values())))
# paired architecture comparisons (same resampled patients)
PAIRS=[("concat_mt","text_mt","fusion vs text"),("concat_mt","struct_mt","fusion vs vitals"),("gated_plain_mt","concat_mt","gate vs concat (no ind/aug)"),
 ("proposed_mt","concat_ind_aug_mt","gate vs concat (both ind+aug)"),("gated_aug_noind_mt","gated_plain_mt","augmentation (gated)"),
 ("proposed_mt","gated_ind_mt","augmentation (gated+ind)"),("concat_ind_aug_mt","concat_mt","ind+aug (concat)"),("gated_ind_mt","gated_plain_mt","indicators (gated)")]
res["paired"]={}
for dn,bd,y in (("mcmed",bmc,ymc),("mimic",bmi,ymi)):
    res["paired"][dn]={}
    for a,b,lab in PAIRS:
        d=avg(bd,"f",a)-avg(bd,"f",b)
        res["paired"][dn][lab]={n:ci(d[:,i]) for i,n in enumerate(names)}
        res["paired"][dn][lab]["point_macro_f1_diff"]=float(np.mean([M[("af_mc" if dn=="mcmed" else "af_mi",a,s)]["macro_f1"] for s in SEEDS])-np.mean([M[("af_mc" if dn=="mcmed" else "af_mi",b,s)]["macro_f1"] for s in SEEDS]))
        res["paired"][dn][lab]["seed_level_macro_f1"]={"a":[float(M[("af_mc" if dn=="mcmed" else "af_mi",a,s)]["macro_f1"]) for s in SEEDS],"b":[float(M[("af_mc" if dn=="mcmed" else "af_mi",b,s)]["macro_f1"]) for s in SEEDS]}
# encounter-level vs patient-level width (MIMIC, 3 archs)
def enc_boot(y,preds,seed):
    rng=np.random.default_rng(seed); out=np.zeros(200); n=len(y)
    for b in range(200):
        w=np.bincount(rng.integers(0,n,n),minlength=n).astype(float); out[b]=np.mean([mets(y,p,w)[0] for p in preds])
    return out
res["encounter_vs_patient_width_mimic"]={}
for a in ("concat_mt","proposed_mt"):
    e=enc_boot(ymi,[preds_mi[("f",a,s)] for s in SEEDS],9); pcl=avg(bmi,"f",a)[:,0]
    res["encounter_vs_patient_width_mimic"][a]={"encounter_level_halfwidth":float((np.percentile(e,97.5)-np.percentile(e,2.5))/2),"patient_level_halfwidth":float((np.percentile(pcl,97.5)-np.percentile(pcl,2.5))/2)}
# prevalence reweighting: MIMIC reweighted to MC-MED-test class priors
pri_mc=np.bincount(ymc)/len(ymc); pri_mi=np.bincount(ymi)/len(ymi); w=(pri_mc/pri_mi)[ymi]
res["reweighted_mimic_to_mcmed_prevalence"]={}
for a in ARCHS:
    v=np.mean([mets(ymi,load("af_mi",a,s).argmax(1),w) for s in SEEDS],0)
    res["reweighted_mimic_to_mcmed_prevalence"][a]=dict(zip(names,v.tolist()))|{"orig_af_mcmed_macro_f1":float(pm_["af_mc"][a]),"mimic_unweighted_macro_f1":float(pm_["af_mi"][a])}
# AUROC vs macro-F1 relative drop + prevalence-invariant per-class one-vs-rest AUROC high/crit
res["auroc_vs_f1"]={a:{"auroc_mc":float(np.mean([M[("af_mc",a,s)]["auroc_highcrit"] for s in SEEDS])),"auroc_mi":float(np.mean([M[("af_mi",a,s)]["auroc_highcrit"] for s in SEEDS])),
  "f1_mc":float(pm_["af_mc"][a]),"f1_mi":float(pm_["af_mi"][a])} for a in ARCHS}
# AUROC bootstrap CI on mimic for two archs (patient level, 200 draws, scores)
def auroc_boot(P,y,cl,seed,B=200):
    pid,n=prep(cl); rng=np.random.default_rng(seed); s=P[:,2]+P[:,3]; hi=(y>=2); out=[]
    order=np.argsort(s,kind="mergesort")
    for b in range(B):
        w=np.bincount(rng.integers(0,n,n),minlength=n)[pid]
        out.append(roc_auc_score(hi,s,sample_weight=w))
    return ci(np.array(out))
res["auroc_ci"]={a:{"mimic":auroc_boot(load("af_mi",a,0),ymi,subj,3),"mcmed":auroc_boot(load("af_mc",a,0),ymc,mrn,3)} for a in ("text_mt","concat_mt","proposed_mt")}
# seen/unseen complaint strata on MIMIC
cc=pd.concat([pd.read_parquet(ROOT/"data/mimic_iv_ed/splits"/f"{s}.parquet",columns=["chiefcomplaint"]) for s in ("train","val")]).chiefcomplaint.fillna("").astype(str).str.lower().str.strip().to_numpy()
v=pd.read_csv(ROOT/"data/mc_med/visits.csv",usecols=["Triage_acuity","CC"]); v=v[v.Triage_acuity.isin(["1-Resuscitation","2-Emergent","3-Urgent","4-Semi-Urgent","5-Non-Urgent"])]
mcc=v.CC.fillna("").astype(str).str.lower().str.strip().to_numpy(); trset=set(mcc[z["split"]==0])
seen=np.array([c in trset for c in cc]); assert len(cc)==len(ymi)
res["seen_unseen_mimic"]={"share_seen":float(seen.mean()),"prevalence_seen":(np.bincount(ymi[seen],minlength=4)/seen.sum()).round(4).tolist(),"prevalence_unseen":(np.bincount(ymi[~seen],minlength=4)/(~seen).sum()).round(4).tolist()}
for a in ("text_mt","struct_mt","concat_mt","proposed_mt"):
    r={}
    for nm,msk in (("seen",seen),("unseen",~seen)):
        r[nm]=float(np.mean([f1_score(ymi[msk],load("af_mi",a,s).argmax(1)[msk],labels=L,average="macro",zero_division=0) for s in SEEDS]))
    res["seen_unseen_mimic"][a]=r
# MC-MED natural text/vitals missingness & arrival values
vv=pd.read_csv(ROOT/"data/mc_med/visits.csv",usecols=["Means_of_arrival","Triage_Temp","CC"])
res["mcmed_arrival_values"]=vv.Means_of_arrival.value_counts(dropna=False).head(12).to_dict()
res["mcmed_temp_quantiles"]=vv.Triage_Temp.quantile([.01,.5,.99]).round(1).tolist()
res["mcmed_empty_cc_share"]=float(vv.CC.isna().mean())
json.dump(res,open(OUT/"audit_verify_metrics_output.json","w"),indent=1,default=lambda o:o.tolist() if hasattr(o,"tolist") else str(o))
print("done"); print(json.dumps({k:res[k] for k in ("maxdiff","n_checkpoint_dataset_evals_verified","zero_crit_pred","bootstrap_equivalence_maxabs","mrn_split_overlap","boot_ci_diff_from_reported_maxabs","nan_crit_precision_boot_draws","baselines","prevalence")},indent=1,default=str))
