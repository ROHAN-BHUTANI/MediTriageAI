"""OALD v1 evaluation per RESEARCH_PROTOCOL_OALD.md (frozen). Reads results/oald_v1/preds/*.npz (local). Uses MIMIC train+val ONLY; the MIMIC test
partition is never loaded. Target-dev supplies few-shot calibration samples + an unlabeled pool; target-confirm is evaluation-only.
Aggregates are written to experiments/oald_v1/eval_output.json (no row-level data)."""
import json, sys, time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, log_softmax, softmax
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = Path(r"C:/Users/bhuta/Desktop/MediTriageAI_Data_Engine"); OUT = ROOT / "results/oald_v1"; HERE = Path(__file__).resolve().parent
SEEDS = list(range(10))
NS = [100, 300, 1000, 3000, 10000]; DRAWS = 10; NBLK = 1000; NBOOT = 200; SIG2 = 4.0
c = np.load(ROOT / "results/mm_agefree/mimic_cohort.npz"); o = np.load(OUT / "outcomes.npz"); z = np.load(ROOT / "data/mm_mcmed/data.npz")
y = c["urg"]; subj = c["subject"]; adm = o["mi_admit"].astype(int); av = o["mi_valid"].astype(bool)
u = np.unique(subj); rng = np.random.default_rng(20261210); devp = rng.random(len(u)) < 0.5
dev = np.isin(subj, u[devp]); conf = ~dev
blk_of = {p: i % NBLK for i, p in enumerate(rng.permutation(u))}; blk = np.array([blk_of[p] for p in subj])  # patient -> block (cluster bootstrap)
devix = np.where(dev)[0]; confix = np.where(conf)[0]; yc = y[confix]; blkc = blk[confix]
W4 = np.arange(4.)
# source info
ytr = z["urg"][z["split"] == 0]; yva = z["urg"][z["split"] == 1]; piv = np.bincount(yva, minlength=4) / len(yva)

def cm_of(yt, yp): return np.bincount(yt * 4 + yp, minlength=16).reshape(4, 4).astype(np.float64)   # [true,pred]
def cm_blocks(yp): return np.bincount(blkc * 16 + yc * 4 + yp, minlength=NBLK * 16).reshape(NBLK, 16).astype(np.float32)
def mets_cm(cm):
    tp = np.diag(cm); rec = tp / np.maximum(cm.sum(1), 1); prec = tp / np.maximum(cm.sum(0), 1); f1 = 2 * tp / np.maximum(cm.sum(0) + cm.sum(1), 1)
    n = cm.sum(); i = np.arange(4); Wq = (i[:, None] - i[None]) ** 2 / 9.; E = np.outer(cm.sum(1), cm.sum(0)) / n
    qwk = 1 - (Wq * cm).sum() / max((Wq * E).sum(), 1e-9); mae = (np.abs(i[:, None] - i[None]) * cm).sum() / n
    hi = cm[2:].sum(); lo = cm[:2].sum()
    return dict(macro_f1=f1.mean(), bal_acc=rec.mean(), qwk=qwk, ord_mae=mae, crit_recall=rec[3], high_recall=rec[2],
                under_triage=cm[2:, :2].sum() / hi, false_escal=cm[:2, 2:].sum() / lo)
def mf1_vec(cmb):  # cmb [...,16] -> macro-F1 [...]
    cm = cmb.reshape(cmb.shape[:-1] + (4, 4)); tp = np.einsum("...ii->...i", cm)
    return (2 * tp / np.maximum(cm.sum(-1) + cm.sum(-2), 1)).mean(-1)
def brier_ece(P, yt):
    B = float(((np.eye(4)[yt] - P) ** 2).sum(1).mean()); cf = P.max(1); ok = (P.argmax(1) == yt); b = np.minimum((cf * 10).astype(int), 9)
    cnt = np.bincount(b, minlength=10); e = 0.0
    for k in range(10):
        if cnt[k]: e += cnt[k] / len(yt) * abs(ok[b == k].mean() - cf[b == k].mean())
    return B, float(e)

# ---- ordinal channel
def ord_probs_np(s, tau, kappa=1.0):
    cc = expit((s[:, None] - tau[None]) / kappa); cc = np.hstack([np.ones((len(s), 1)), cc, np.zeros((len(s), 1))])
    return np.clip(cc[:, :-1] - cc[:, 1:], 1e-6, 1)
def tau_from(tau0, d1, g):  # shift first threshold; scale increments
    inc = np.diff(tau0) * np.exp(g); return np.concatenate([[tau0[0] + d1], tau0[0] + d1 + np.cumsum(inc)])
def fit_O1(s, yy, tau0):
    def f(th):
        P = ord_probs_np(s, tau_from(tau0, th[0], th[1:3]), np.exp(th[3]))
        return -np.log(P[np.arange(len(yy)), yy]).sum() + 0.5 * (th ** 2).sum() / SIG2
    r = minimize(f, np.zeros(4), method="L-BFGS-B"); th = r.x; return tau_from(tau0, th[0], th[1:3]), float(np.exp(th[3]))
def fit_O3(s, yy, tau0):
    def f(th):
        P = ord_probs_np(s, tau0 + th[0], np.exp(th[1])); return -np.log(P[np.arange(len(yy)), yy]).sum() + 0.5 * (th ** 2).sum() / SIG2
    th = minimize(f, np.zeros(2), method="L-BFGS-B").x; return tau0 + th[0], float(np.exp(th[1]))
def fit_C1(L, yy):
    def f(th):
        lp = log_softmax(L / np.exp(th[0]) + np.concatenate([[0], th[1:]]), 1); return -lp[np.arange(len(yy)), yy].sum() + 0.5 * (th ** 2).sum() / SIG2
    th = minimize(f, np.zeros(4), method="L-BFGS-B").x; return np.exp(th[0]), np.concatenate([[0], th[1:]])
def quant_cuts(s_pool, yy):
    pi = (np.bincount(yy, minlength=4) + 1.0); pi /= pi.sum(); return np.quantile(s_pool, np.cumsum(pi)[:3])
def bbse_w(pred_val, y_val, pred_pool):
    C = np.zeros((4, 4)); np.add.at(C, (pred_val, y_val), 1); C /= np.maximum(C.sum(0, keepdims=True), 1)
    mu = np.bincount(pred_pool, minlength=4) / len(pred_pool); q = np.clip(np.linalg.solve(C + 1e-6 * np.eye(4), mu), 1e-3, None); q /= q.sum(); return q / piv
def r2(P, Ppool): return (P / np.maximum(Ppool.mean(0), 1e-6)).argmax(1)

def cindex(s, yy):
    num = den = 0.0
    for a in range(4):
        for b in range(a + 1, 4):
            m = (yy == a) | (yy == b); na, nb = (yy == a).sum(), (yy == b).sum(); num += na * nb * roc_auc_score(yy[m] == b, s[m]); den += na * nb
    return num / den


import itertools
def fit_cuts_mf1(s,yy,nb=20):
    """macro-F1-optimised 3 cutpoints on the calibration sample ONLY (quantile bins of the sample's own scores)."""
    qs=np.unique(np.quantile(s,np.linspace(0,1,nb+1)[1:-1])); b=np.searchsorted(qs,s,side="right"); K=len(qs)+1
    C=np.zeros((K,4)); np.add.at(C,(b,yy),1); cum=np.vstack([np.zeros(4),np.cumsum(C,0)]); best,bc=-1,None
    for i,j,k in itertools.combinations(range(1,K),3):
        cm=np.stack([cum[i],cum[j]-cum[i],cum[k]-cum[j],cum[K]-cum[k]]); tp=np.diag(cm); v=(2*tp/np.maximum(cm.sum(0)+cm.sum(1),1e-9)).mean()
        if v>best: best,bc=v,(qs[i-1],qs[j-1],qs[k-1])
    return np.array(bc)
def cuts_sample_prev(s_n,yy):  # prevalence-matched cutpoints using ONLY the n calibration scores (no unlabeled pool)
    pi=np.bincount(yy,minlength=4)+1.0; pi/=pi.sum(); return np.quantile(s_n,np.cumsum(pi)[:3])
CMS={}; METR={}
def rec(m,n,cmb): CMS.setdefault((m,n),[]).append(cmb); METR.setdefault((m,n),[]).append(mets_cm(cmb.sum(0).reshape(4,4).astype(float)))
t0=time.time()
for sd in SEEDS:
    for kind in ("ce_uw","ord_out"):
        d=np.load(OUT/"preds"/f"{kind}_s{sd}.npz"); isce=kind=="ce_uw"
        if isce: Lm=d["mimic"]; s_all=softmax(Lm,1)@W4; Pm=softmax(Lm,1)
        else: s_all=d["mimic"]; tau0=d["tau"]; Pm=ord_probs_np(s_all,tau0)
        s_c=s_all[confix]; rec(f"{kind}|fixed_source",0,cm_blocks(Pm[confix].argmax(1)))
        for n in NS:
            for dr in range(DRAWS):
                g=np.random.default_rng(1000*dr+n); g.permutation(np.unique(subj[devix]))
                cand=g.permutation(devix); _,first=np.unique(subj[cand],return_index=True); sel=cand[np.sort(first)]; sel=sel[g.permutation(len(sel))[:n]]
                ys=y[sel]; ss=s_all[sel]
                if isce: T,b=fit_C1(Lm[sel],ys); rec(f"{kind}|tempbias",n,cm_blocks(softmax(Lm[confix]/T+b,1).argmax(1)))
                else: tt,kk=fit_O1(ss,ys,tau0); rec(f"{kind}|OALD_O1",n,cm_blocks(ord_probs_np(s_c,tt,kk).argmax(1)))
                rec(f"{kind}|prev_cuts_sampleonly",n,cm_blocks(np.searchsorted(cuts_sample_prev(ss,ys),s_c,side="right")))
                rec(f"{kind}|prev_cuts_pool",n,cm_blocks(np.searchsorted(quant_cuts(s_all[devix],ys),s_c,side="right")))
                rec(f"{kind}|mf1_cuts_sampleonly",n,cm_blocks(np.searchsorted(fit_cuts_mf1(ss,ys),s_c,side="right")))
    print("seed",sd,f"{time.time()-t0:.0f}s",flush=True)
def agg(l): return {k:[float(np.mean([m[k] for m in l])),float(np.std([m[k] for m in l]))] for k in l[0]}
res={"fewshot":{},"config":dict(note="EXPLORATORY, outside frozen protocol; target-confirm evaluation only",ns=NS,draws=DRAWS,seeds=SEEDS)}
for (m,n),l in sorted(METR.items()): res["fewshot"].setdefault(m,{})[str(n)]=agg(l)
rngb=np.random.default_rng(7); Wb=rngb.multinomial(NBLK,np.ones(NBLK)/NBLK,size=NBOOT).astype(np.float32)
def paired(a,b,n):
    A=np.stack(CMS[(a,n)]); B=np.stack(CMS[(b,n)]); f=lambda X: mf1_vec(np.einsum("bk,rkj->rbj",Wb,X)).mean(0)
    dl=f(A)-f(B); return dict(diff=float((mf1_vec(A.sum(1))-mf1_vec(B.sum(1))).mean()),lo=float(np.percentile(dl,2.5)),hi=float(np.percentile(dl,97.5)))
res["paired"]={}
for n in NS:
    res["paired"][str(n)]={"OALD_vs_prevcuts_sampleonly(ord_out)":paired("ord_out|OALD_O1","ord_out|prev_cuts_sampleonly",n),
      "OALD_vs_mf1cuts_sampleonly(ord_out)":paired("ord_out|OALD_O1","ord_out|mf1_cuts_sampleonly",n),
      "prevcuts_sampleonly_vs_pool(ord_out)":paired("ord_out|prev_cuts_sampleonly","ord_out|prev_cuts_pool",n),
      "mf1cuts_vs_prevcuts_sampleonly(ord_out)":paired("ord_out|mf1_cuts_sampleonly","ord_out|prev_cuts_sampleonly",n),
      "ce_uw tempbias_vs_prevcuts_sampleonly":paired("ce_uw|tempbias","ce_uw|prev_cuts_sampleonly",n),
      "ce_uw mf1cuts_vs_prevcuts_sampleonly":paired("ce_uw|mf1_cuts_sampleonly","ce_uw|prev_cuts_sampleonly",n)}
json.dump(res,open(HERE/"eval_phase3_exploratory_output.json","w"),indent=1); print("done")
