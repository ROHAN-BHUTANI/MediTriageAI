"""Phase 5C evaluation (frozen). Target = MC-MED (all patients), new patient-level 50/50 split: target-dev (calibration draws only) / target-confirm
(evaluation only, patient-disjoint). All methods receive ONLY the n labeled calibration stays (no unlabeled pool). Patient-level bootstrap (resample confirm patients).
No method/threshold/hyperparameter is selected on confirm. Output: results.json + RESULTS_TABLES.md under reports/oald_48h/phase5c_reverse_transfer/."""
import json, sys, time, itertools
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import expit, log_softmax, softmax
from sklearn.metrics import roc_auc_score

ROOT = Path(r"C:/Users/bhuta/Desktop/MediTriageAI_Data_Engine"); OUT = ROOT / "results/oald_rev_v1"; REP = ROOT / "reports/oald_48h/phase5c_reverse_transfer"
SEEDS = [0, 1, 2, 5, 6, 7]; NS = [100, 300, 1000, 3000, 10000]; DRAWS = 10; NBOOT = 200; SIG2 = 4.0; W4 = np.arange(4.)
z = np.load(ROOT / "data/mm_mcmed/data.npz"); y = z["urg"]; mrn = z["mrn"]
u = np.unique(mrn); rng = np.random.default_rng(20261211); devp = rng.random(len(u)) < 0.5
dev = np.isin(mrn, u[devp]); devix = np.where(dev)[0]; confix = np.where(~dev)[0]; yc = y[confix]
assert not (set(mrn[devix]) & set(mrn[confix]))
pc = np.unique(mrn[confix], return_inverse=True)[1]; NP = pc.max() + 1
brng = np.random.default_rng(7); WP = brng.multinomial(NP, np.ones(NP) / NP, size=NBOOT).astype(np.float32); WS = WP[:, pc]  # [B, stays]

def cm_boot(pred):  # pred int array over confix -> [B,4,4] patient-bootstrap confusion
    oh = sparse.csr_matrix((np.ones(len(pred), np.float32), (np.arange(len(pred)), yc * 4 + pred)), shape=(len(pred), 16)); return (oh.T @ WS.T).T.reshape(NBOOT, 4, 4)
def cm_full(pred): return np.bincount(yc * 4 + pred, minlength=16).reshape(4, 4).astype(np.float64)
MN = ["macro_f1", "bal_acc", "crit_recall", "hc_recall", "under_triage", "false_escal", "qwk"]
def mets(cm):  # cm [...,4,4] (true,pred) -> [...,7]
    tp = np.einsum("...ii->...i", cm); rs = cm.sum(-1); cs = cm.sum(-2); f1 = (2 * tp / np.maximum(rs + cs, 1)).mean(-1); rec = tp / np.maximum(rs, 1)
    hc = cm[..., 2:, 2:].sum((-1, -2)) / np.maximum(cm[..., 2:, :].sum((-1, -2)), 1); fe = cm[..., :2, 2:].sum((-1, -2)) / np.maximum(cm[..., :2, :].sum((-1, -2)), 1)
    n = cm.sum((-1, -2)); i = np.arange(4); Wq = (i[:, None] - i[None]) ** 2 / 9.; E = rs[..., :, None] * cs[..., None, :] / np.maximum(n[..., None, None], 1)
    qwk = 1 - (Wq * cm).sum((-1, -2)) / np.maximum((Wq * E).sum((-1, -2)), 1e-9)
    return np.stack([f1, rec.mean(-1), rec[..., 3], hc, 1 - hc, fe, qwk], -1)
def brier_ece(P, yt):
    B = float(((np.eye(4)[yt] - P) ** 2).sum(1).mean()); cf = P.max(1); ok = P.argmax(1) == yt; b = np.minimum((cf * 10).astype(int), 9); e = 0.0
    for k in range(10):
        mk = b == k
        if mk.any(): e += mk.mean() * abs(ok[mk].mean() - cf[mk].mean())
    return B, float(e)
def ord_probs_np(s, tau, kappa=1.0):
    cc = expit((s[:, None] - tau[None]) / kappa); cc = np.hstack([np.ones((len(s), 1)), cc, np.zeros((len(s), 1))]); return np.clip(cc[:, :-1] - cc[:, 1:], 1e-6, 1)
def tau_from(tau0, d1, g): inc = np.diff(tau0) * np.exp(g); return np.concatenate([[tau0[0] + d1], tau0[0] + d1 + np.cumsum(inc)])
def fit_O1(s, yy, tau0):
    def f(th):
        P = ord_probs_np(s, tau_from(tau0, th[0], th[1:3]), np.exp(th[3])); return -np.log(P[np.arange(len(yy)), yy]).sum() + 0.5 * (th ** 2).sum() / SIG2
    th = minimize(f, np.zeros(4), method="L-BFGS-B").x; return tau_from(tau0, th[0], th[1:3]), float(np.exp(th[3]))
def fit_C1(L, yy):
    def f(th):
        lp = log_softmax(L / np.exp(th[0]) + np.concatenate([[0], th[1:]]), 1); return -lp[np.arange(len(yy)), yy].sum() + 0.5 * (th ** 2).sum() / SIG2
    th = minimize(f, np.zeros(4), method="L-BFGS-B").x; return np.exp(th[0]), np.concatenate([[0], th[1:]])
def cuts_prev(s_n, yy): pi = np.bincount(yy, minlength=4) + 1.0; pi /= pi.sum(); return np.quantile(s_n, np.cumsum(pi)[:3])
def cuts_mf1(s, yy, nb=20):
    qs = np.unique(np.quantile(s, np.linspace(0, 1, nb + 1)[1:-1])); b = np.searchsorted(qs, s, side="right"); K = len(qs) + 1
    C = np.zeros((K, 4)); np.add.at(C, (b, yy), 1); cum = np.vstack([np.zeros(4), np.cumsum(C, 0)]); best, bc = -1, None
    for i, j, k in itertools.combinations(range(1, K), 3):
        cm = np.stack([cum[i], cum[j] - cum[i], cum[k] - cum[j], cum[K] - cum[k]]); tp = np.diag(cm); v = (2 * tp / np.maximum(cm.sum(0) + cm.sum(1), 1e-9)).mean()
        if v > best: best, bc = v, (qs[i - 1], qs[j - 1], qs[k - 1])
    return np.array(bc) if bc is not None else np.quantile(s, [.25, .5, .75])
def cindex(s, yy):
    num = den = 0.0
    for a in range(4):
        for b in range(a + 1, 4):
            m = (yy == a) | (yy == b); na, nb = (yy == a).sum(), (yy == b).sum()
            if na and nb: num += na * nb * roc_auc_score(yy[m] == b, s[m]); den += na * nb
    return num / den

cc_ = np.load(ROOT / "results/mm_agefree/mimic_cohort.npz"); yval = cc_["urg"][cc_["partition"]]
def vmf(p): return float(mets(np.bincount(yval * 4 + p, minlength=16).reshape(4, 4).astype(float))[0])
PRED = {}; PROB = {}; ENC = {"ce_uw": [], "ord_out": []}; CALCNT = {n: [] for n in NS}; t0 = time.time()
def put(key, pred): PRED.setdefault(key, []).append(pred.astype(np.int8))
for sd in SEEDS:
    D = {k: np.load(OUT / "preds" / f"{k}_s{sd}.npz") for k in ("ce_uw", "ord_out")}
    Lm = D["ce_uw"]["mcmed"]; sc = D["ord_out"]["mcmed"]; tau0 = D["ord_out"]["tau"]
    Pce = softmax(Lm, 1); sce = Pce @ W4; Por = ord_probs_np(sc, tau0)
    ENC["ce_uw"].append(dict(cindex=cindex(sce[confix], yc), val_macro_f1=vmf(softmax(D["ce_uw"]["val"], 1).argmax(1))))
    ENC["ord_out"].append(dict(cindex=cindex(sc[confix], yc), val_macro_f1=vmf(ord_probs_np(D["ord_out"]["val"], tau0).argmax(1))))
    for k, P in (("ce_uw", Pce), ("ord_out", Por)):
        put(f"{k}|fixed|0", P[confix].argmax(1)); PROB.setdefault(f"{k}|fixed|0", []).append(brier_ece(P[confix], yc))
    for n in NS:
        for dr in range(DRAWS):
            g = np.random.default_rng(1000 * dr + n); g.permutation(np.unique(mrn[devix]))
            cand = g.permutation(devix); _, first = np.unique(mrn[cand], return_index=True); sel = cand[np.sort(first)]; sel = sel[g.permutation(len(sel))[:n]]
            assert not (set(mrn[sel]) & set(mrn[confix])) and len(set(mrn[sel])) == len(sel)
            ys = y[sel]; CALCNT[n].append((int((ys == 3).sum()), int((ys >= 2).sum())))
            T_, b_ = fit_C1(Lm[sel], ys); Pt = softmax(Lm[confix] / T_ + b_, 1); put(f"ce_uw|tempbias|{n}", Pt.argmax(1)); PROB.setdefault(f"ce_uw|tempbias|{n}", []).append(brier_ece(Pt, yc))
            put(f"ce_uw|prev|{n}", np.searchsorted(cuts_prev(sce[sel], ys), sce[confix], side="right")); put(f"ce_uw|mf1|{n}", np.searchsorted(cuts_mf1(sce[sel], ys), sce[confix], side="right"))
            tt, kk = fit_O1(sc[sel], ys, tau0); Po = ord_probs_np(sc[confix], tt, kk); put(f"ord_out|OALD|{n}", Po.argmax(1)); PROB.setdefault(f"ord_out|OALD|{n}", []).append(brier_ece(Po, yc))
            put(f"ord_out|prev|{n}", np.searchsorted(cuts_prev(sc[sel], ys), sc[confix], side="right")); put(f"ord_out|mf1|{n}", np.searchsorted(cuts_mf1(sc[sel], ys), sc[confix], side="right"))
    print("seed", sd, f"{time.time()-t0:.0f}s", flush=True)

res = {"config": dict(seeds=SEEDS, ns=NS, draws=DRAWS, nboot=NBOOT, confirm_stays=int(len(confix)), dev_stays=int(len(devix)), confirm_patients=int(NP), dev_patients=int(len(np.unique(mrn[devix]))),
                      confirm_critical_stays=int((yc == 3).sum()), confirm_high_plus=int((yc >= 2).sum())), "methods": {}, "calibration_sample_counts": {}, "encoders": {}}
for n in NS:
    a = np.array(CALCNT[n]); res["calibration_sample_counts"][str(n)] = dict(critical_mean=float(a[:, 0].mean()), critical_min=int(a[:, 0].min()), critical_max=int(a[:, 0].max()), share_draws_zero_critical=float((a[:, 0] == 0).mean()),
                                                                          high_plus_mean=float(a[:, 1].mean()), high_plus_min=int(a[:, 1].min()))
MB = {}
for key, preds in PRED.items():
    cmb = np.stack([cm_boot(p.astype(int)) for p in preds]); cmf = np.stack([cm_full(p.astype(int)) for p in preds])
    Mb = mets(cmb); Mf = mets(cmf)               # [R,B,7], [R,7]
    MB[key] = Mb; pe = Mf.mean(0); bs = Mb.mean(0)  # [B,7]
    res["methods"][key] = {m: dict(mean=float(pe[i]), ci=[float(np.percentile(bs[:, i], 2.5)), float(np.percentile(bs[:, i], 97.5))], run_sd=float(Mf[:, i].std())) for i, m in enumerate(MN)}
    if key in PROB: bb = np.array(PROB[key]); res["methods"][key]["brier"] = float(bb[:, 0].mean()); res["methods"][key]["ece"] = float(bb[:, 1].mean())
    res["methods"][key]["n_runs"] = len(preds)
def paired(a, b, mi=0):
    d = (MB[a][..., mi] - MB[b][..., mi]).mean(0); pt = float(np.mean([m for m in [res["methods"][a][MN[mi]]["mean"] - res["methods"][b][MN[mi]]["mean"]]]))
    return dict(diff=pt, lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)))
res["paired_macro_f1"] = {}
for n in NS:
    res["paired_macro_f1"][str(n)] = {"PRIMARY ce_uw_prev - ord_out_OALD": paired(f"ce_uw|prev|{n}", f"ord_out|OALD|{n}"), "ord_out_prev - ord_out_OALD": paired(f"ord_out|prev|{n}", f"ord_out|OALD|{n}"),
        "ce_uw_prev - ce_uw_tempbias": paired(f"ce_uw|prev|{n}", f"ce_uw|tempbias|{n}"), "ce_uw_mf1 - ce_uw_prev": paired(f"ce_uw|mf1|{n}", f"ce_uw|prev|{n}"),
        "ord_out_mf1 - ord_out_prev": paired(f"ord_out|mf1|{n}", f"ord_out|prev|{n}")}
for k in ("ce_uw", "ord_out"): res["encoders"][k] = dict(cindex_mean=float(np.mean([e["cindex"] for e in ENC[k]])), cindex_sd=float(np.std([e["cindex"] for e in ENC[k]])), source_val_macro_f1_mean=float(np.mean([e["val_macro_f1"] for e in ENC[k]])))
json.dump(res, open(REP / "results.json", "w"), indent=1)
L = ["# Phase 5C results (auto-generated from results.json; macro-F1 etc. = mean over 10 seeds x 10 draws, 95% CI = patient-level bootstrap)\n"]
for n in [0] + NS:
    L.append(f"\n## n = {n}\n| method | macro-F1 | bal.acc | Crit recall | High+Crit recall | severe under-triage | false escal. | Brier | ECE |\n|---|---|---|---|---|---|---|---|---|")
    for key, v in res["methods"].items():
        if key.endswith(f"|{n}"):
            f = lambda m: f"{v[m]['mean']:.3f} [{v[m]['ci'][0]:.3f},{v[m]['ci'][1]:.3f}]"
            L.append(f"| {key.rsplit('|',1)[0]} | {f('macro_f1')} | {f('bal_acc')} | {f('crit_recall')} | {f('hc_recall')} | {f('under_triage')} | {f('false_escal')} | {v.get('brier','-') if 'brier' not in v else round(v['brier'],3)} | {v.get('ece','-') if 'ece' not in v else round(v['ece'],3)} |")
L.append("\n## Critical cases in calibration samples\n| n | mean Critical | min | max | share draws with 0 Critical | mean High+Crit |\n|---|---|---|---|---|---|")
for n in NS: c_ = res["calibration_sample_counts"][str(n)]; L.append(f"| {n} | {c_['critical_mean']:.2f} | {c_['critical_min']} | {c_['critical_max']} | {c_['share_draws_zero_critical']:.2f} | {c_['high_plus_mean']:.1f} |")
L.append("\n## Paired macro-F1 differences (patient-bootstrap 95% CI)")
for n in NS: L.append(f"\n n={n}: " + "; ".join(f"{k}: {v['diff']:+.3f} [{v['lo']:+.3f},{v['hi']:+.3f}]" for k, v in res["paired_macro_f1"][str(n)].items()))
L.append(f"\n\nConfirm: {res['config']['confirm_stays']} stays, {res['config']['confirm_patients']} patients, {res['config']['confirm_critical_stays']} Critical stays. Encoders c-index: {res['encoders']}")
open(REP / "RESULTS_TABLES.md", "w").write("\n".join(L)); print("done", f"{time.time()-t0:.0f}s")
