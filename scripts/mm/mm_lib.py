"""Shared code for the MC-MED missingness-aware multimodal multi-task experiments (CPU, PyTorch + LightGBM)."""
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "mm_mcmed"
URG = ["Low", "Medium", "High", "Critical"]
NS, NU = 13, 4


class Data:
    def __init__(self):
        z = np.load(DATA / "data.npz")
        self.meta = json.load(open(DATA / "meta.json"))
        self.split, self.urg, self.spec, self.mrn = z["split"], z["urg"], z["spec"], z["mrn"]
        self.emb = z["emb"][z["cc_id"]]
        V = z["vit"]
        tr = self.split == 0
        self.med = np.nanmedian(V[tr], 0)
        self.std = np.nanstd(V[tr], 0) + 1e-6
        self.vit = V
        self.age_z = ((z["age"] - z["age"][tr].mean()) / (z["age"][tr].std() + 1e-6)).astype(np.float32)
        self.other = np.concatenate([self.age_z, z["male"], z["arr"]], 1).astype(np.float32)  # 6 columns
        self.nat_missing = np.isnan(V)
        self.text_missing = (z["emb"][z["cc_id"]] == 0).all(1)  # natural (empty complaint)
        self.vz = np.where(self.nat_missing, 0.0, (V - self.med) / self.std).astype(np.float32)
        self.cls_w = {"urg": self._w(self.urg[tr], NU), "spec": self._w(self.spec[tr & (self.spec >= 0)], NS)}

    @staticmethod
    def _w(y, k):
        c = np.bincount(y, minlength=k).astype(float)
        w = np.where(c > 0, 1 / np.sqrt(np.maximum(c, 1)), 0.0)
        return (w / w[c > 0].mean()).astype(np.float32)

    def idx(self, k):
        return np.where(self.split == k)[0]


def build_inputs(D, ix, extra_miss=None, drop_text=None):
    """Returns (emb, struct_values, mask7). extra_miss: bool (n,6) additional missing vitals; drop_text: bool (n,)."""
    miss = D.nat_missing[ix].copy()
    if extra_miss is not None:
        miss |= extra_miss
    vz = np.where(miss, 0.0, D.vz[ix] if extra_miss is None else (D.vit[ix] - D.med) / D.std)
    vz = np.where(miss, 0.0, vz).astype(np.float32)
    emb = D.emb[ix].copy()
    tm = D.text_missing[ix].copy()
    if drop_text is not None:
        emb[drop_text] = 0
        tm |= drop_text
    x = np.concatenate([vz, D.other[ix]], 1)
    m = np.concatenate([miss, tm[:, None]], 1).astype(np.float32)
    return emb, x, m


class Net(nn.Module):
    def __init__(self, kind, use_ind, hid=256, p=0.2):
        super().__init__()
        self.kind, self.use_ind = kind, use_ind
        sin = 12 + (6 if use_ind else 0)
        self.t = nn.Sequential(nn.Linear(384 + (1 if use_ind else 0), hid), nn.ReLU(), nn.Dropout(p), nn.Linear(hid, hid), nn.ReLU())
        self.s = nn.Sequential(nn.Linear(sin, hid), nn.ReLU(), nn.Dropout(p), nn.Linear(hid, hid), nn.ReLU())
        if kind == "concat":
            self.f = nn.Sequential(nn.Linear(2 * hid, hid), nn.ReLU())
        if kind == "gated":
            self.g = nn.Linear(2 * hid + (7 if use_ind else 0), hid)
        self.drop = nn.Dropout(p)
        self.hu, self.hs = nn.Linear(hid, NU), nn.Linear(hid, NS)

    def forward(self, emb, x, m):
        te = torch.cat([emb, m[:, 6:7]], 1) if self.use_ind else emb
        se = torch.cat([x, m[:, :6]], 1) if self.use_ind else x
        ht = self.t(te)
        hs = self.s(se)
        if self.kind == "text":
            h = ht
        elif self.kind == "struct":
            h = hs
        elif self.kind == "concat":
            h = self.f(torch.cat([ht, hs], 1))
        else:
            gi = torch.cat([ht, hs, m], 1) if self.use_ind else torch.cat([ht, hs], 1)
            g = torch.sigmoid(self.g(gi))
            h = g * ht + (1 - g) * hs
        h = self.drop(h)
        return self.hu(h), self.hs(h)


def macro_f1(y, p, k):
    f = []
    for c in range(k):
        tp = ((p == c) & (y == c)).sum()
        fp = ((p == c) & (y != c)).sum()
        fn = ((p != c) & (y == c)).sum()
        if (y == c).sum() > 0:
            f.append(2 * tp / max(2 * tp + fp + fn, 1))
    return float(np.mean(f))


def ece(P, y, bins=15):
    conf, pred = P.max(1), P.argmax(1)
    e, n = 0.0, len(y)
    edges = np.linspace(0, 1, bins + 1)
    for a, b in zip(edges[:-1], edges[1:]):
        s = (conf > a) & (conf <= b)
        if s.any():
            e += s.sum() / n * abs((pred[s] == y[s]).mean() - conf[s].mean())
    return float(e)


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def fit_temp(logits, y):
    best, bt = 1e18, 1.0
    for t in np.linspace(0.5, 4, 36):
        P = softmax(logits / t)
        nll = -np.log(P[np.arange(len(y)), y] + 1e-12).mean()
        if nll < best:
            best, bt = nll, t
    return float(bt)


def report(P, y, k, names=None):
    pred = P.argmax(1)
    cm = np.zeros((k, k), int)
    np.add.at(cm, (y, pred), 1)
    out = {"n": int(len(y)), "acc": float((pred == y).mean()), "macro_f1": macro_f1(y, pred, k),
           "weighted_f1": 0.0, "ece": ece(P, y), "confusion": cm.tolist()}
    sup = cm.sum(1)
    pc = {}
    wf = 0.0
    for c in range(k):
        tp = cm[c, c]
        pr = tp / max(cm[:, c].sum(), 1)
        rc = tp / max(sup[c], 1)
        f = 2 * pr * rc / max(pr + rc, 1e-12)
        pc[names[c] if names else str(c)] = {"precision": float(pr), "recall": float(rc), "f1": float(f), "support": int(sup[c])}
        wf += f * sup[c]
    out["weighted_f1"] = float(wf / sup.sum())
    out["per_class"] = pc
    try:
        present = [c for c in range(k) if sup[c] > 0 and sup[c] < len(y)]
        out["auroc_macro_ovr"] = float(np.mean([roc_auc_score(y == c, P[:, c]) for c in present]))
        out["auprc_macro"] = float(np.mean([average_precision_score(y == c, P[:, c]) for c in present]))
    except Exception:
        pass
    return out


def urgency_extra(P, y):
    """Safety metrics on the urgency head: critical (ESI1) recall, high-or-critical AUROC/AUPRC, under-triage."""
    hi = (y >= 2)
    s = P[:, 2] + P[:, 3]
    pred = P.argmax(1)
    return {"critical_recall": float((pred[y == 3] == 3).mean()), "highcrit_auroc": float(roc_auc_score(hi, s)),
            "highcrit_auprc": float(average_precision_score(hi, s)),
            "under_triage_rate": float((pred[hi] <= 1).mean())}


def escalation(Pv, yv, Pt, yt, coverage=0.8):
    """Escalate to a human when max urgency prob < tau; tau set on validation for the given coverage."""
    tau = float(np.quantile(Pv.max(1), 1 - coverage))
    keep = Pt.max(1) >= tau
    pred = Pt.argmax(1)
    hi = yt >= 2
    return {"tau": tau, "coverage": float(keep.mean()), "acc_kept": float((pred[keep] == yt[keep]).mean()),
            "macro_f1_kept": macro_f1(yt[keep], pred[keep], NU),
            "under_triage_no_escalation": float((pred[hi] <= 1).mean()),
            "under_triage_with_escalation": float(((pred <= 1) & keep)[hi].mean())}


def train_net(D, kind, use_ind, aug, tasks, seed, epochs=30, patience=5, bs=512, lr=2e-3):
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = Net(kind, use_ind)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    tr, va = D.idx(0), D.idx(1)
    E, X, M = (torch.from_numpy(a) for a in build_inputs(D, tr))
    yu, ys = torch.from_numpy(D.urg[tr]), torch.from_numpy(D.spec[tr])
    wu, ws = torch.from_numpy(D.cls_w["urg"]), torch.from_numpy(D.cls_w["spec"])
    Ev, Xv, Mv = (torch.from_numpy(a) for a in build_inputs(D, va))
    best, bstate, bad = -1, None, 0
    g = torch.Generator().manual_seed(seed)
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(tr), generator=g)
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            e, x, m = E[b].clone(), X[b].clone(), M[b].clone()
            if aug:
                p = torch.rand(len(b), 1, generator=g) * 0.5
                drop = torch.rand(len(b), 6, generator=g) < p
                x[:, :6] = torch.where(drop, torch.zeros_like(x[:, :6]), x[:, :6])
                m[:, :6] = torch.clamp(m[:, :6] + drop.float(), max=1)
                td = torch.rand(len(b), generator=g) < 0.1
                e[td] = 0
                m[td, 6] = 1
            lu, ls = net(e, x, m)
            loss = 0.0
            if "urg" in tasks:
                loss = loss + nn.functional.cross_entropy(lu, yu[b], weight=wu)
            if "spec" in tasks:
                sel = ys[b] >= 0
                if sel.any():
                    loss = loss + nn.functional.cross_entropy(ls[sel], ys[b][sel], weight=ws)
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            lu, ls = net(Ev, Xv, Mv)
        sc = []
        if "urg" in tasks:
            sc.append(macro_f1(D.urg[va], lu.argmax(1).numpy(), NU))
        if "spec" in tasks:
            sv = D.spec[va] >= 0
            sc.append(macro_f1(D.spec[va][sv], ls.argmax(1).numpy()[sv], NS))
        s = float(np.mean(sc))
        if s > best:
            best, bad = s, 0
            bstate = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(bstate)
    net.eval()
    return net, best, ep + 1


def predict(net, D, ix, **kw):
    e, x, m = (torch.from_numpy(a) for a in build_inputs(D, ix, **kw))
    with torch.no_grad():
        lu, ls = net(e, x, m)
    return lu.numpy(), ls.numpy()


def infer_ms_per_1k(net, D, ix):
    e, x, m = (torch.from_numpy(a) for a in build_inputs(D, ix[:1000]))
    t = time.time()
    with torch.no_grad():
        for _ in range(5):
            net(e, x, m)
    return (time.time() - t) / 5 * 1000
