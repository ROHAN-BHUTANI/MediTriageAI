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
SEEDS = [int(a) for a in sys.argv[1].split(",")] if len(sys.argv) > 1 else list(range(10))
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

res = {"zero_shot": {}, "fewshot": {}, "encoders": {}}
CMS = {}  # (method, n) -> list of [NBLK*16] arrays per run
METR = {}  # (method, n) -> list of metric dicts
def rec(method, n, cmb, extra=None):
    CMS.setdefault((method, n), []).append(cmb); m = mets_cm(cmb.sum(0).reshape(4, 4).astype(np.float64)); m.update(extra or {}); METR.setdefault((method, n), []).append(m)

t0 = time.time()
for sd in SEEDS:
    for kind in ("ce_w", "ce_uw", "ord", "ord_out"):
        f = OUT / "preds" / f"{kind}_s{sd}.npz"
        if not f.exists(): print("missing", f); continue
        d = np.load(f); isce = kind.startswith("ce")
        if isce: Lv, Lm = d["val"], d["mimic"]; Pm = softmax(Lm, 1); Pv = softmax(Lv, 1); s_all = Pm @ W4; s_val = Pv @ W4
        else: s_all = d["mimic"]; tau0 = d["tau"]; s_val = d["val"]; Pm = ord_probs_np(s_all, tau0); Pv = ord_probs_np(s_val, tau0)
        s_c = s_all[confix]; Pc = Pm[confix]; Ppool = Pm[devix]
        # encoder-level (zero-shot) ranking + outcome diagnostics on target-confirm
        ev = av[confix]
        enc = dict(cindex=cindex(s_c, yc), adm_auroc=float(roc_auc_score(adm[confix][ev], s_c[ev])), adm_auprc=float(average_precision_score(adm[confix][ev], s_c[ev])))
        res["encoders"].setdefault(kind, []).append(enc)
        # zero-shot N0, R2, BBSE
        B, E = brier_ece(Pc, yc); rec(f"{kind}|N0", 0, cm_blocks(Pc.argmax(1)), dict(brier=B, ece=E))
        rec(f"{kind}|N0_R2", 0, cm_blocks(r2(Pc, Ppool)))
        w = bbse_w(Pv.argmax(1), yva, Pm[devix].argmax(1)); Pb = Pc * w; Pb /= Pb.sum(1, keepdims=True)
        rec(f"{kind}|BBSE", 0, cm_blocks(Pb.argmax(1)))
        # few-shot
        for n in NS:
            for dr in range(DRAWS):
                g = np.random.default_rng(1000 * dr + n); pat = g.permutation(np.unique(subj[devix])); sel = []
                seen = set(); idx_by = None
                # one random stay per distinct patient from target-dev
                cand = g.permutation(devix); _, first = np.unique(subj[cand], return_index=True); sel = cand[np.sort(first)]; sel = sel[g.permutation(len(sel))[:n]]
                ys = y[sel]
                if isce:
                    Ls = Lm[sel]; T, b = fit_C1(Ls, ys); Pcal = softmax(Lm[confix] / T + b, 1); B, E = brier_ece(Pcal, yc)
                    rec(f"{kind}|C1", n, cm_blocks(Pcal.argmax(1)), dict(brier=B, ece=E))
                    rec(f"{kind}|C1_R2", n, cm_blocks(r2(Pcal, softmax(Lm[devix] / T + b, 1))))
                    cu = quant_cuts(Ppool @ W4, ys); rec(f"{kind}|C3", n, cm_blocks(np.searchsorted(cu, s_c, side="right")))
                else:
                    ss = s_all[sel]
                    for nm, fn in (("O1", fit_O1), ("O3", fit_O3)):
                        tt, kk = fn(ss, ys, tau0); Pp = ord_probs_np(s_c, tt, kk); B, E = brier_ece(Pp, yc)
                        rec(f"{kind}|{nm}", n, cm_blocks(Pp.argmax(1)), dict(brier=B, ece=E))
                        if nm == "O1": rec(f"{kind}|O1_R2", n, cm_blocks(r2(Pp, ord_probs_np(s_all[devix], tt, kk))))
                    cu = quant_cuts(s_all[devix], ys); rec(f"{kind}|O2", n, cm_blocks(np.searchsorted(cu, s_c, side="right")))
        print("seed", sd, kind, f"{time.time()-t0:.0f}s", flush=True)

def agg(lst):
    out = {}
    for k in lst[0]: v = np.array([m[k] for m in lst], float); out[k] = [float(np.nanmean(v)), float(np.nanstd(v))]
    return out
for (mth, n), lst in sorted(METR.items()): (res["zero_shot"] if n == 0 else res["fewshot"]).setdefault(mth, {})[str(n)] = agg(lst)
res["encoders"] = {k: {kk: [float(np.mean([e[kk] for e in v])), float(np.std([e[kk] for e in v]))] for kk in v[0]} | {"n_seeds": len(v)} for k, v in res["encoders"].items()}
# ---- paired patient-block bootstrap
rngb = np.random.default_rng(7); Wb = rngb.multinomial(NBLK, np.ones(NBLK) / NBLK, size=NBOOT).astype(np.float32)
def arr(m, n):
    a = np.stack(CMS[(m, n)]); return a
def seedrep(m, n_target):  # N0-like methods have 1 run per seed; replicate across draws
    a = arr(m, 0 if (m, n_target) not in CMS else n_target); return a
def mf1_boot(a):  # a [R,NBLK,16] -> [R,NBOOT]
    return mf1_vec(np.einsum("bk,rkj->rbj", Wb, a))
def paired(mA, mB, n):
    aA, aB = seedrep(mA, n), seedrep(mB, n)
    if len(aA) != len(aB):  # one is seed-level (n=0) and other draw-level: replicate seed-level across draws
        if len(aA) < len(aB): aA = np.repeat(aA, len(aB) // len(aA), 0)
        else: aB = np.repeat(aB, len(aA) // len(aB), 0)
    dlt = (mf1_boot(aA) - mf1_boot(aB)).mean(0); pt = float((mf1_vec(aA.sum(1)) - mf1_vec(aB.sum(1))).mean())
    return dict(diff=pt, lo=float(np.percentile(dlt, 2.5)), hi=float(np.percentile(dlt, 97.5)))
FULL = "ord_out|O1"
COMPS = ["ce_w|C1", "ce_uw|C1", "ce_w|C3", "ce_uw|C3", "ord|O2", "ord_out|O2", "ord|O3", "ord_out|O3"]
if (FULL, 1000) in CMS:
    meanf = {cm_: float(np.mean([m["macro_f1"] for m in METR[(cm_, 1000)]])) for cm_ in COMPS if (cm_, 1000) in METR}
    best = max(meanf, key=meanf.get); res["primary"] = dict(best_comparator=best, comparator_mean_f1_n1000=meanf)
    res["paired"] = {}
    for n in NS:
        res["paired"][str(n)] = {"PRIMARY_full_vs_best": paired(FULL, best, n), "full_vs_ord_O1 (H2/H4: outcome)": paired(FULL, "ord|O1", n),
                                 "full_vs_ord_out_N0 (site thresholds)": paired(FULL, "ord_out|N0", n), "full_vs_ce_w_C1": paired(FULL, "ce_w|C1", n),
                                 "full_vs_ce_uw_C1": paired(FULL, "ce_uw|C1", n), "ord_out_O1_vs_O2": paired(FULL, "ord_out|O2", n), "ord_out_O1_vs_O3": paired(FULL, "ord_out|O3", n),
                                 "ord_O1_vs_O2": paired("ord|O1", "ord|O2", n), "ord_O1_vs_ce_w_C1": paired("ord|O1", "ce_w|C1", n)}
    res["paired_zero_shot"] = {"ord_out_N0_vs_ord_N0 (H3 zero-shot)": paired("ord_out|N0", "ord|N0", 0), "ord_out_N0_vs_ce_w_N0": paired("ord_out|N0", "ce_w|N0", 0)}
res["config"] = dict(seeds=SEEDS, draws=DRAWS, ns=NS, nblocks=NBLK, nboot=NBOOT, prior_var=SIG2, confirm_stays=int(len(confix)), dev_stays=int(len(devix)), confirm_patients=int(len(np.unique(subj[confix]))))
json.dump(res, open(HERE / "eval_output.json", "w"), indent=1)
print("done", f"{time.time()-t0:.0f}s")
