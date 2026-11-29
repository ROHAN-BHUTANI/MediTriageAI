"""Patient-grouped bootstrap 95% CIs (B=1000) for the tuned GBM, paired differences vs the v1 GBM, and the safety layer.

MIMIC test: model GBM v2 (probs_gbm_v2_test.npy), lambda calibrated ONCE on VAL-B (no test peeking).
MC-MED:     probs from ts_mcmed_shift.py (data/mc_med/shift_probs.npz), lambda calibrated on MIMIC VAL-B (zero-shot shift).
Safety-layer baselines: argmax; naive empirical threshold (no finite-sample correction); CRC.
Note: thresholding P(S1)+P(S2) at lambda is exactly the ordinal-quantile rule, so the contribution of the safety layer
is the guaranteed CALIBRATION of the threshold, not a new decision rule.
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from triagesafe import crc  # noqa: E402
from triagesafe import data as D  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ts_mcmed_shift import pooled_crc  # noqa: E402

OUT = D.ROOT / "results" / "triagesafe"
B, ALPHAS = 1000, [0.05, 0.10]


def naive_lam(P, y, alpha):
    """Largest lambda whose EMPIRICAL critical-miss <= alpha (no n/(n+1) correction)."""
    m = y <= 1
    for lam in crc.LAM_GRID:
        if (crc.ordinal_quantile(P[m], lam) > 1).mean() <= alpha:
            return float(lam)
    return float(crc.LAM_GRID[-1])


def conf(y, pred, w):
    return np.bincount(y * 5 + pred, weights=w, minlength=25).reshape(5, 5)


def mf1_qwk_bacc(C):
    tp = np.diag(C)
    prec = tp / np.maximum(C.sum(0), 1e-12)
    rec = tp / np.maximum(C.sum(1), 1e-12)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    n = C.sum()
    W = (np.arange(5)[:, None] - np.arange(5)[None, :]) ** 2 / 16.0
    E = np.outer(C.sum(1), C.sum(0)) / n
    return float(f1.mean()), float(1 - (W * C).sum() / max((W * E).sum(), 1e-12)), float(rec.mean())


def rule(P, y, w, lam):
    pred = crc.ordinal_quantile(P, lam)
    crit = y <= 1
    miss = float((w * crit * (pred > 1)).sum() / (w * crit).sum())
    return miss, float((w * (pred <= 1)).sum() / w.sum())


def one(P, y, w, lams, P_ref=None):
    C = conf(y, P.argmax(1), w)
    f1, qwk, bacc = mf1_qwk_bacc(C)
    out = {"macro_f1": f1, "qwk": qwk, "balanced_acc": bacc,
           "accuracy": float(np.trace(C) / C.sum()),
           "critical_auroc": float(roc_auc_score(y <= 1, P[:, 0] + P[:, 1], sample_weight=w))}
    am = P.argmax(1)
    crit = y <= 1
    out["argmax_miss"] = float((w * crit * (am > 1)).sum() / (w * crit).sum())
    out["argmax_flag"] = float((w * (am <= 1)).sum() / w.sum())
    for a, (lc, ln) in lams.items():
        out[f"crc_miss@{a}"], out[f"crc_flag@{a}"] = rule(P, y, w, lc)
        out[f"naive_miss@{a}"], out[f"naive_flag@{a}"] = rule(P, y, w, ln)
    return out


def boot(P, y, g, lams, Pb=None, seed=0):
    rng = np.random.default_rng(seed)
    G = g.max() + 1
    pt = one(P, y, np.ones(len(y)), lams)
    rows, drows = [], []
    for _ in range(B):
        m = np.bincount(rng.integers(0, G, G), minlength=G)
        w = m[g].astype(float)
        r = one(P, y, w, lams)
        rows.append(r)
        if Pb is not None:
            rb = one(Pb, y, w, lams)
            drows.append({k: r[k] - rb[k] for k in ("macro_f1", "qwk", "critical_auroc", "balanced_acc")})
    ci = lambda arr: [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))]
    res = {k: {"point": pt[k], "lo": ci([r[k] for r in rows])[0], "hi": ci([r[k] for r in rows])[1]} for k in pt}
    if drows:
        res["paired_vs_v1"] = {k: {"diff_point": pt[k] - one(Pb, y, np.ones(len(y)), lams)[k],
                                   "lo": ci([r[k] for r in drows])[0], "hi": ci([r[k] for r in drows])[1]} for k in drows[0]}
    return res


def main():
    va, te = D.load_split("val"), D.load_split("test")
    yva, yte = D.labels(va), D.labels(te)
    _, ib = D.grouped_halves(va, seed=0)
    Pva = np.load(OUT / "probs_gbm_v2_val.npy")[ib]
    lams = {a: (pooled_crc(Pva, yva[ib], a), naive_lam(Pva, yva[ib], a)) for a in ALPHAS}
    res = {"B": B, "lams": {str(a): {"crc": l[0], "naive": l[1]} for a, l in lams.items()}}
    gte = np.unique(te.subject_id.to_numpy(), return_inverse=True)[1]
    P2, P1 = np.load(OUT / "probs_gbm_v2_test.npy"), np.load(OUT / "probs_fusion_lgbm_sqrtw_test.npy")
    res["mimic_test_gbm_v2"] = boot(P2, yte, gte, lams, Pb=P1)
    z = np.load(D.ROOT / "data" / "mc_med" / "shift_probs.npz")
    res["mcmed_zero_shot"] = boot(z["Pm"], z["ym"], z["gm"], lams, seed=1)
    (OUT / "bootstrap_ci.json").write_text(json.dumps(res, indent=1))
    for k in ("mimic_test_gbm_v2", "mcmed_zero_shot"):
        print(k)
        for m, v in res[k].items():
            if m != "paired_vs_v1":
                print(f"  {m:18s} {v['point']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}]")
    print("paired v2-v1:", {m: [round(v['diff_point'], 4), round(v['lo'], 4), round(v['hi'], 4)] for m, v in res["mimic_test_gbm_v2"]["paired_vs_v1"].items()})


if __name__ == "__main__":
    main()
