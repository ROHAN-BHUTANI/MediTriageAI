"""Phase 5C reverse direction: train on MIMIC-IV-ED TRAIN (select on MIMIC VAL); forward-pass MC-MED only. The MIMIC test partition is never opened
(this script reads only results/mm_agefree/mimic_cohort.npz, which was built from the train+val parquets). Recipe identical to oald_v1/oald_train.py
(imported, unmodified): same Enc/augment/losses, Adam 2e-3, batch 1024, <=15 epochs, patience 3, lambda_out 0.5. Only the data roles are swapped."""
import sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(r"C:/Users/bhuta/Desktop/MediTriageAI_Data_Engine/experiments/oald_v1")))
import oald_train as OT
from oald_train import Enc, augment, losses, tens, ROOT
OUT = ROOT / "results/oald_rev_v1"

def load_rev():
    c = np.load(ROOT / "results/mm_agefree/mimic_cohort.npz"); o = np.load(ROOT / "results/oald_v1/outcomes.npz"); z = np.load(ROOT / "data/mm_mcmed/data.npz")
    tr = ~c["partition"]; V = c["vit"]; med = np.nanmedian(V[tr], 0); sd = np.nanstd(V[tr], 0) + 1e-6   # MIMIC-TRAIN statistics only
    def feats(emb, vit, other):
        miss = np.isnan(vit); vz = np.where(miss, 0.0, (vit - med) / sd).astype(np.float32); tm = (emb == 0).all(1)
        return emb.astype(np.float32), tm.astype(np.float32), vz, miss.astype(np.float32), other.astype(np.float32)
    S = feats(c["emb"][c["cc_id"]], V, c["other"])                                   # source = MIMIC (temperature already deg C in cohort file)
    T = feats(z["emb"][z["cc_id"]], z["vit"], np.concatenate([z["male"], z["arr"]], 1))  # target = MC-MED (age dropped)
    return c, o, z, S, T

def run(kind, seed, c, o, S, T, epochs=15, patience=3):
    torch.manual_seed(seed); g = torch.Generator().manual_seed(seed)
    ytr = c["urg"]; tri = np.where(~c["partition"])[0]; vai = np.where(c["partition"])[0]
    cnt = np.bincount(ytr[tri], minlength=4).astype(float); w = 1 / np.sqrt(cnt); w = torch.tensor(w / w.mean(), dtype=torch.float32)
    adm = torch.from_numpy(o["mi_admit"]); av = torch.from_numpy(o["mi_valid"]).bool(); Y = torch.from_numpy(ytr)
    Btr, Bva = tens(S, tri), tens(S, vai)
    m = Enc(kind); opt = torch.optim.Adam(m.parameters(), 2e-3, weight_decay=1e-5)
    best, bad, state = 1e9, 0, None
    for ep in range(epochs):
        m.train(); perm = torch.randperm(len(tri), generator=g)
        for i in range(0, len(tri), 1024):
            ix = perm[i:i + 1024]; b = augment([x[ix] for x in Btr], g); gi = torch.from_numpy(tri)[ix]
            loss = losses(m, kind, m(b), Y[gi], adm[gi], av[gi], w); opt.zero_grad(); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            gv = torch.from_numpy(vai); vl = losses(m, "ce_uw" if kind.startswith("ce") else "ord", m(Bva), Y[gv], adm[gv], av[gv], w).item()
        if vl < best - 1e-4: best, bad, state = vl, 0, {k: v.clone() for k, v in m.state_dict().items()}
        else:
            bad += 1
            if bad >= patience: break
    m.load_state_dict(state); m.eval()
    def fwd(F_):
        B = tens(F_); outs = []
        with torch.no_grad():
            for i in range(0, len(B[0]), 50000): outs.append(m([x[i:i + 50000] for x in B]).numpy())
        return np.concatenate(outs)
    d = dict(val=fwd(tuple(a[vai] for a in S)), mcmed=fwd(T), best_val=best, epochs=ep + 1)
    if not kind.startswith("ce"): d["tau"] = m.tau().detach().numpy()
    if kind == "ord_out": d["alpha"] = float(torch.nn.functional.softplus(m.a_raw)); d["beta"] = float(m.beta)
    np.savez_compressed(OUT / "preds" / f"{kind}_s{seed}.npz", **d); return best, ep + 1

if __name__ == "__main__":
    kinds = sys.argv[1].split(","); seeds = [int(x) for x in sys.argv[2].split(",")]; torch.set_num_threads(int(sys.argv[3]))
    c, o, z, S, T = load_rev()
    for sd in seeds:
        for k in kinds:
            if (OUT / "preds" / f"{k}_s{sd}.npz").exists(): continue
            t = time.time(); b, e = run(k, sd, c, o, S, T); print(k, sd, "val", round(b, 4), "ep", e, f"{time.time()-t:.0f}s", flush=True)
