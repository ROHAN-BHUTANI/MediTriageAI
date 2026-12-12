"""Independent audit (read-only): (1) hash + mtime of all 48 checkpoints vs manifest; (2) re-run inference of every age-free checkpoint on MC-MED test and MIMIC cohort
and every ORIGINAL checkpoint on MC-MED test; compare with saved probabilities. No training, no writes except the JSON output next to this file."""
import hashlib, json, sys, os, datetime
from pathlib import Path
import numpy as np, torch
ROOT = Path(r"C:/Users/bhuta/Desktop/MediTriageAI_Data_Engine"); OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/"scripts/mm")); sys.path.insert(0, str(ROOT/"scripts/mm_agefree"))
torch.set_num_threads(4)
import mm_lib, af_lib
OrigNet = mm_lib.Net  # eval_mimic import below monkeypatches mm_lib.Net
from mm_lib import Data, build_inputs, softmax
from run_mm import CONFIGS
from af_lib import DataAF, NetAF
from eval_mimic import MimicData
ARCHS=["text_mt","struct_mt","concat_mt","gated_plain_mt","gated_ind_mt","gated_aug_noind_mt","concat_ind_aug_mt","proposed_mt"]
res={"hashes":{}, "mtime":{}, "reinfer_maxabs":{"orig_mcmed":0,"af_mcmed":0,"af_mimic":0}, "argmax_disagree":{"orig_mcmed":0,"af_mcmed":0,"af_mimic":0}}
man=open(ROOT/"reports/transfer_mimic/agefree_v1/03_TRAINING_AND_CHECKPOINT_MANIFEST.md").read()
ok=0
for d,tag in ((ROOT/"results/mm/checkpoints","orig"),(ROOT/"results/mm_agefree/checkpoints","af")):
    for f in sorted(d.glob("*.pt")):
        h=hashlib.sha256(f.read_bytes()).hexdigest()[:16]; res["hashes"][f"{tag}/{f.name}"]=h
        res["mtime"][f"{tag}/{f.name}"]=datetime.datetime.fromtimestamp(f.stat().st_mtime).isoformat(timespec="seconds")
        if tag=="af": ok+= h in man
res["af_hashes_in_manifest"]=f"{ok}/24"
def infer(net,D,ix_all,bs=50000):
    P=[]
    for i in range(0,len(ix_all),bs):
        ix=ix_all[i:i+bs]; e,x,m=(torch.from_numpy(a) for a in build_inputs(D,ix))
        with torch.no_grad(): P.append(softmax(net(e,x,m)[0].numpy()))
    return np.concatenate(P)
D0=Data(); te0=D0.idx(2)
DA=DataAF(); teA=DA.idx(2); MI=MimicData(DA); mi_ix=np.arange(len(MI.urg))
for a in ARCHS:
    kind,ind,aug,tasks=CONFIGS[a]
    for s in (0,1,2):
        n=OrigNet(kind,ind); n.load_state_dict(torch.load(ROOT/f"results/mm/checkpoints/{a}_s{s}.pt",weights_only=True)); n.eval()
        P=infer(n,D0,te0); R=np.load(ROOT/f"results/mm/runs/{a}_s{s}_test_probs.npz")["urg"]
        res["reinfer_maxabs"]["orig_mcmed"]=max(res["reinfer_maxabs"]["orig_mcmed"],float(np.abs(P-R).max())); res["argmax_disagree"]["orig_mcmed"]+=int((P.argmax(1)!=R.argmax(1)).sum())
        n=NetAF(kind,ind); n.load_state_dict(torch.load(ROOT/f"results/mm_agefree/checkpoints/{a}_s{s}.pt",weights_only=True)); n.eval()
        P=infer(n,DA,teA); R=np.load(ROOT/f"results/mm_agefree/runs/{a}_s{s}_mcmed_test_probs.npz")["urg"]
        res["reinfer_maxabs"]["af_mcmed"]=max(res["reinfer_maxabs"]["af_mcmed"],float(np.abs(P-R).max())); res["argmax_disagree"]["af_mcmed"]+=int((P.argmax(1)!=R.argmax(1)).sum())
        P=infer(n,MI,mi_ix); R=np.load(ROOT/f"results/mm_agefree/mimic_probs/{a}_s{s}.npz")["urg"]
        res["reinfer_maxabs"]["af_mimic"]=max(res["reinfer_maxabs"]["af_mimic"],float(np.abs(P-R).max())); res["argmax_disagree"]["af_mimic"]+=int((P.argmax(1)!=R.argmax(1)).sum())
        print(a,s,flush=True)
json.dump(res,open(OUT/"audit_verify_checkpoints_output.json","w"),indent=1)
print(json.dumps({k:res[k] for k in ("reinfer_maxabs","argmax_disagree","af_hashes_in_manifest")}))
