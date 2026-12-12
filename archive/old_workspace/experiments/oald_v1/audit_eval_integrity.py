"""Phase-2 audit: re-derives the split/draws from oald_eval.py logic and asserts disjointness; no model data used."""
import numpy as np
c=np.load("results/mm_agefree/mimic_cohort.npz"); subj=c["subject"]
u=np.unique(subj); rng=np.random.default_rng(20261210); devp=rng.random(len(u))<.5
dev=np.isin(subj,u[devp]); conf=~dev; devix=np.where(dev)[0]
pd_,pc=set(subj[dev]),set(subj[conf]); print("patients dev/conf",len(pd_),len(pc),"overlap",len(pd_&pc))
bad=0
for n in [100,1000,10000]:
    for dr in range(10):
        g=np.random.default_rng(1000*dr+n); g.permutation(np.unique(subj[devix]))
        cand=g.permutation(devix); _,first=np.unique(subj[cand],return_index=True); sel=cand[np.sort(first)]; sel=sel[g.permutation(len(sel))[:n]]
        assert len(sel)==n and len(set(subj[sel]))==n and not (set(subj[sel])&pc) ; 
print("calibration samples: one stay per patient, all from dev, 0 overlap with confirm: OK")
