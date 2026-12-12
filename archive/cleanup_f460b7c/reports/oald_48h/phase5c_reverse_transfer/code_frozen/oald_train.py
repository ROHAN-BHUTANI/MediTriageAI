"""OALD v1 source training (MC-MED only; the MIMIC data are used ONLY for forward-pass predictions, never for training/selection).
Variants (same two-tower concat encoder, same augmentation, same optimiser; only the objective differs):
  ce_w    : 4-class CE with sqrt-inverse-frequency weights (existing recipe)
  ce_uw   : 4-class CE, unweighted
  ord     : cumulative-link ordinal NLL on a scalar latent acuity s = w^T h (kappa=1 on the source site), no outcome
  ord_out : ord + admission head  P(admit|x)=sigmoid(alpha*s+beta)   (lambda_out=0.5)
Epoch selection: source-val loss of the variant's own main objective (no MIMIC labels). Outputs -> results/oald_v1/preds (local only)."""
import sys, time, json
from pathlib import Path
import numpy as np, torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(r"C:/Users/bhuta/Desktop/MediTriageAI_Data_Engine"); OUT = ROOT / "results/oald_v1"; (OUT / "preds").mkdir(parents=True, exist_ok=True)
LAM_OUT = 0.5

def load():
    z = np.load(ROOT / "data/mm_mcmed/data.npz"); o = np.load(OUT / "outcomes.npz"); c = np.load(ROOT / "results/mm_agefree/mimic_cohort.npz")
    tr = z["split"] == 0
    V = z["vit"]; med = np.nanmedian(V[tr], 0); sd = np.nanstd(V[tr], 0) + 1e-6
    def feats(emb, vit, other):
        miss = np.isnan(vit); vz = np.where(miss, 0.0, (vit - med) / sd).astype(np.float32)
        tm = (emb == 0).all(1)
        return emb.astype(np.float32), tm.astype(np.float32), vz, miss.astype(np.float32), other.astype(np.float32)
    S = feats(z["emb"][z["cc_id"]], V, np.concatenate([z["male"], z["arr"]], 1))
    T = feats(c["emb"][c["cc_id"]], c["vit"], c["other"])
    return z, o, c, S, T

def tens(F_, ix=None):
    e, tm, vz, ms, ot = F_
    if ix is not None: e, tm, vz, ms, ot = e[ix], tm[ix], vz[ix], ms[ix], ot[ix]
    return [torch.from_numpy(a) for a in (e, tm, vz, ms, ot)]

class Enc(nn.Module):
    def __init__(s, kind, hid=256, p=0.2):
        super().__init__()
        s.kind = kind
        s.t = nn.Sequential(nn.Linear(385, hid), nn.ReLU(), nn.Dropout(p), nn.Linear(hid, hid), nn.ReLU())
        s.s = nn.Sequential(nn.Linear(17, hid), nn.ReLU(), nn.Dropout(p), nn.Linear(hid, hid), nn.ReLU())
        s.f = nn.Sequential(nn.Linear(2 * hid, hid), nn.ReLU(), nn.Dropout(p))
        if kind.startswith("ce"): s.head = nn.Linear(hid, 4)
        else:
            s.head = nn.Linear(hid, 1)
            s.traw = nn.Parameter(torch.tensor([-1.0, 0.0, 0.0]))  # tau1; softplus increments
            if kind == "ord_out": s.a_raw = nn.Parameter(torch.tensor(0.5)); s.beta = nn.Parameter(torch.tensor(-0.5))
    def tau(s): return torch.cumsum(torch.cat([s.traw[:1], F.softplus(s.traw[1:]) + 1e-3]), 0)
    def forward(s, b):
        e, tm, vz, ms, ot = b
        h = s.f(torch.cat([s.t(torch.cat([e, tm[:, None]], 1)), s.s(torch.cat([vz, ms, ot], 1))], 1))
        o = s.head(h)
        return o if s.kind.startswith("ce") else o[:, 0]

def ord_probs(s, tau):
    c = torch.sigmoid(s[:, None] - tau[None])  # P(Y>=k), k=1..3
    one, zero = torch.ones_like(c[:, :1]), torch.zeros_like(c[:, :1])
    c = torch.cat([one, c, zero], 1)
    return (c[:, :-1] - c[:, 1:]).clamp_min(1e-6)

def losses(m, kind, out, y, a, av, w):
    if kind.startswith("ce"):
        return F.cross_entropy(out, y, weight=w if kind == "ce_w" else None)
    L = -torch.log(ord_probs(out, m.tau()).gather(1, y[:, None]))[:, 0].mean()
    if kind == "ord_out" and av.any():
        lg = F.softplus(m.a_raw) * out + m.beta
        L = L + LAM_OUT * F.binary_cross_entropy_with_logits(lg[av], a[av].float())
    return L

def augment(b, g):
    e, tm, vz, ms, ot = [x.clone() for x in b]; n = len(e)
    d = (torch.rand(n, 6, generator=g) < 0.15); vz[d] = 0; ms = torch.clamp(ms + d.float(), max=1)
    t = torch.rand(n, generator=g) < 0.10; e[t] = 0; tm = torch.clamp(tm + t.float(), max=1)
    return [e, tm, vz, ms, ot]

def run(kind, seed, z, o, S, T, epochs=15, patience=3):
    torch.manual_seed(seed); g = torch.Generator().manual_seed(seed)
    ytr = z["urg"]; tri, vai, tei = (np.where(z["split"] == k)[0] for k in (0, 1, 2))
    cnt = np.bincount(ytr[tri], minlength=4).astype(float); w = 1 / np.sqrt(cnt); w = torch.tensor(w / w.mean(), dtype=torch.float32)
    adm = torch.from_numpy(o["mc_admit"]); av = torch.from_numpy(o["mc_valid"]).bool(); Y = torch.from_numpy(ytr)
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
    res = dict(best_val=best, epochs=ep + 1)
    def fwd(F_, ix=None):
        B = tens(F_, ix); outs = []
        with torch.no_grad():
            for i in range(0, len(B[0]), 50000): outs.append(m([x[i:i + 50000] for x in B]).numpy())
        return np.concatenate(outs)
    d = dict(val=fwd(S, vai), test=fwd(S, tei), mimic=fwd(T), best_val=best, epochs=ep + 1)
    if not kind.startswith("ce"): d["tau"] = m.tau().detach().numpy()
    if kind == "ord_out": d["alpha"] = float(F.softplus(m.a_raw)); d["beta"] = float(m.beta)
    np.savez_compressed(OUT / "preds" / f"{kind}_s{seed}.npz", **d)
    return best, ep + 1

if __name__ == "__main__":
    kinds = sys.argv[1].split(","); seeds = [int(x) for x in sys.argv[2].split(",")]; torch.set_num_threads(int(sys.argv[3]) if len(sys.argv) > 3 else 3)
    z, o, c, S, T = load()
    for sd in seeds:
        for k in kinds:
            if (OUT / "preds" / f"{k}_s{sd}.npz").exists(): continue
            t = time.time(); b, e = run(k, sd, z, o, S, T); print(k, sd, "val", round(b, 4), "ep", e, f"{time.time()-t:.0f}s", flush=True)
