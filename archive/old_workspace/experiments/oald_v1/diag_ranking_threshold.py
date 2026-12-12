"""Stage-1 diagnostic (saved predictions only; no training). Separates ranking quality from decision thresholds for the 24 age-free
checkpoints on MC-MED test and MIMIC train+val (never the sealed MIMIC test). Oracle-threshold numbers use TARGET LABELS and are
diagnostic upper bounds, not methods. Aggregates only."""
import json, itertools
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score, cohen_kappa_score, f1_score, brier_score_loss
ROOT=Path(r"C:/Users/bhuta/Desktop/MediTriageAI_Data_Engine"); AF=ROOT/"results/mm_agefree"
OUT=Path(__file__).resolve().parent
ARCHS=["text_mt","struct_mt","concat_mt","gated_plain_mt","gated_ind_mt","gated_aug_noind_mt","concat_ind_aug_mt","proposed_mt"]
z=np.load(ROOT/"data/mm_mcmed/data.npz"); te=z["split"]==2; ymc=z["urg"][te]; mrn=z["mrn"][te]
mc=np.load(AF/"mimic_cohort.npz"); ymi=mc["urg"]; subj=mc["subject"]
L=[0,1,2,3]; W=np.arange(4)
def cidx(s,y):
    num=den=0.0
    for a in range(4):
        for b in range(a+1,4):
            m=(y==a)|(y==b); na,nb=(y==a).sum(),(y==b).sum()
            if na and nb: auc=roc_auc_score(y[m]==b,s[m]); num+=na*nb*auc; den+=na*nb
    return num/den
def mf1(y,p): return f1_score(y,p,labels=L,average="macro",zero_division=0)
def basic(P,y):
    s=P@W; p=P.argmax(1); hi=y>=2; ut=((y>=2)&(p<2)).sum()/hi.sum()
    return dict(macro_f1=mf1(y,p),qwk=cohen_kappa_score(y,p,weights="quadratic"),ord_mae=float(np.abs(p-y).mean()),
      cindex=cidx(s,y),auroc_hc=roc_auc_score(hi,P[:,2]+P[:,3]),ovr_auroc=[float(roc_auc_score(y==k,P[:,k])) for k in L],
      crit_recall=float(((p==3)&(y==3)).sum()/(y==3).sum()),high_recall=float(((p==2)&(y==2)).sum()/(y==2).sum()),under_triage=float(ut),
      false_escal=float(((y<2)&(p>=2)).sum()/(y<2).sum()),
      brier=float(np.mean(((np.eye(4)[y]-P)**2).sum(1))),
      exp_acuity_spearman=float(__import__("scipy.stats",fromlist=["x"]).spearmanr(s,y)[0]))
NB=60
def fit_cuts(s,y,nb=NB):
    qs=np.unique(np.quantile(s,np.linspace(0,1,nb+1)[1:-1])); b=np.searchsorted(qs,s,side="right"); K=len(qs)+1
    C=np.zeros((K,4)); np.add.at(C,(b,y),1); cum=np.vstack([np.zeros(4),np.cumsum(C,0)])  # cum[j]=counts of bins<j
    best,bc=-1,None
    for i,j,k in itertools.combinations(range(1,K),3):
        cm=np.stack([cum[i],cum[j]-cum[i],cum[k]-cum[j],cum[K]-cum[k]])  # rows=pred class, cols=true
        tp=np.diag(cm); f=2*tp/np.maximum(cm.sum(0)+cm.sum(1),1e-9); v=f.mean()
        if v>best: best,bc=v,(qs[i-1],qs[j-1],qs[k-1])
    return bc
def apply(s,cuts): return np.searchsorted(np.array(cuts),s,side="right")
def em_prior(P,pi_src,it=100):
    pi=pi_src.copy()
    for _ in range(it):
        Q=P*(pi/pi_src); Q/=Q.sum(1,keepdims=True); pi=Q.mean(0)
    return Q,pi
def crossfit(P,y,cl):
    s=P@W; u=np.unique(cl); rng=np.random.default_rng(1); h=rng.random(len(u))<.5; half=np.isin(cl,u[h]); out=np.zeros(len(y),int)
    for fit,ev in ((half,~half),(~half,half)):
        out[ev]=apply(s[ev],fit_cuts(s[fit],y[fit]))
    return out
pi_src=np.bincount(z["urg"][z["split"]==0],minlength=4)/ (z["split"]==0).sum()
res={}
for a in ARCHS:
    r={"mcmed":[],"mimic":[]}
    for sd in (0,1,2):
        Pm=np.load(AF/f"runs/{a}_s{sd}_mcmed_test_probs.npz")["urg"]; Pi=np.load(AF/f"mimic_probs/{a}_s{sd}.npz")["urg"]
        for name,P,y,cl in (("mcmed",Pm,ymc,mrn),("mimic",Pi,ymi,subj)):
            b=basic(P,y); s=P@W
            Q,_=em_prior(P,pi_src); b["em_prior_macro_f1"]=mf1(y,Q.argmax(1))
            cuts_prev=np.quantile(s,np.cumsum(np.bincount(y,minlength=4)/len(y))[:3]); b["prevalence_quantile_macro_f1"]=mf1(y,apply(s,cuts_prev))
            pc=crossfit(P,y,cl); b["oracle_cut_crossfit_macro_f1"]=mf1(y,pc)
            b["oracle_cut_crit_recall"]=float(((pc==3)&(y==3)).sum()/(y==3).sum()); b["oracle_cut_under_triage"]=float(((y>=2)&(pc<2)).sum()/(y>=2).sum())
            r[name].append(b)
    res[a]={k:{m:(np.mean([x[m] for x in v],0).tolist()) for m in v[0]} for k,v in r.items()}
    print(a,{k:round(res[a][k]["macro_f1"],3) for k in res[a]},"oracle-cut MIMIC",round(res[a]["mimic"]["oracle_cut_crossfit_macro_f1"],3),flush=True)
json.dump(res,open(OUT/"diag_ranking_threshold_output.json","w"),indent=1)
