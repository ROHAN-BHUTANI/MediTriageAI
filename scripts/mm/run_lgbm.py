"""Gradient-boosting baselines (LightGBM) on the same split, same tasks, same outputs as run_mm.py.
lgbm_concat: embedding + structured (NaN kept natively); lgbm_struct: structured only."""
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mm_lib import NS, NU, URG, Data, ROOT, escalation, fit_temp, macro_f1, report, softmax, urgency_extra  # noqa: E402
from run_mm import CONDS  # noqa: E402
from mm_ext import EXT, Degrader  # noqa: E402

OUT = ROOT / "results" / "mm" / "runs"


def feats(D, ix, use_emb, extra_miss=None, drop_text=False):
    V = D.vit[ix].copy()
    if extra_miss is not None:
        V[extra_miss] = np.nan
    parts = [V, D.other[ix]]
    if use_emb:
        e = D.emb[ix]
        parts.append(np.zeros_like(e) if drop_text else e)
    return np.concatenate(parts, 1).astype(np.float32)


def fit(X, y, w, Xv, yv, wv, k, seed):
    m = lgb.LGBMClassifier(objective="multiclass", num_class=k, n_estimators=400, learning_rate=0.08, num_leaves=31,
                           subsample=0.8, subsample_freq=1, colsample_bytree=0.6, random_state=seed, n_jobs=12, verbose=-1)
    m.fit(X, y, sample_weight=w, eval_set=[(Xv, yv)], eval_sample_weight=[wv],
          callbacks=[lgb.early_stopping(25, verbose=False)])
    return m


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    D = Data()
    DEG = Degrader(D)
    tr, va, te = D.idx(0), D.idx(1), D.idx(2)
    for name, use_emb in [("lgbm_concat", True), ("lgbm_struct", False)]:
        for seed in (0, 1, 2):
            f = OUT / f"{name}_s{seed}.json"
            if f.exists():
                continue
            t0 = time.time()
            wu = D.cls_w["urg"]
            ws = D.cls_w["spec"]
            Xtr, Xva = feats(D, tr, use_emb), feats(D, va, use_emb)
            mu = fit(Xtr, D.urg[tr], wu[D.urg[tr]], Xva, D.urg[va], wu[D.urg[va]], NU, seed)
            lt, lv = D.spec[tr] >= 0, D.spec[va] >= 0
            ms = fit(Xtr[lt], D.spec[tr][lt], ws[D.spec[tr][lt]], Xva[lv], D.spec[va][lv], ws[D.spec[va][lv]], NS, seed)
            # lightgbm drops classes absent from training (PEDS); map back to 13 columns
            def pred_s(X):
                p = np.full((len(X), NS), 1e-9, np.float32)
                p[:, ms.classes_] = ms.predict_proba(X)
                return p / p.sum(1, keepdims=True)
            yu_t, ys_t = D.urg[te], D.spec[te]
            st = ys_t >= 0
            Xte = feats(D, te, use_emb)
            Pu, Ps_all = mu.predict_proba(Xte), pred_s(Xte)
            Pu_v, Ps_v = mu.predict_proba(Xva), pred_s(Xva)
            Tu = fit_temp(np.log(Pu_v + 1e-9), D.urg[va])
            Ts = fit_temp(np.log(Ps_v[lv] + 1e-9), D.spec[va][lv])
            r = {"name": name, "seed": seed, "tasks": ["urg", "spec"], "kind": "lgbm", "missing_indicators": False,
                 "mask_augmentation": False}
            r["urgency"] = report(Pu, yu_t, NU, URG)
            r["urgency"].update(urgency_extra(Pu, yu_t))
            r["urgency"]["ece_temp_scaled"] = report(softmax(np.log(Pu + 1e-9) / Tu), yu_t, NU)["ece"]
            r["specialist"] = report(Ps_all[st], ys_t[st], NS)
            r["specialist"]["ece_temp_scaled"] = report(softmax(np.log(Ps_all[st] + 1e-9) / Ts), ys_t[st], NS)["ece"]
            r["escalation"] = {f"cov{int(c * 100)}": escalation(Pu_v, D.urg[va], Pu, yu_t, c) for c in (0.9, 0.8, 0.6)}
            rng = np.random.default_rng(777 + seed)
            rob = {}
            for cn, (p, td) in CONDS.items():
                runs = []
                for _ in range(2 if not td and p < 1 else 1):
                    em = (rng.random((len(te), 6)) < p) if p > 0 else None
                    if p >= 1:
                        em = np.ones((len(te), 6), bool)
                    X2 = feats(D, te, use_emb, extra_miss=em, drop_text=td)
                    Pq, Pq_s = mu.predict_proba(X2), pred_s(X2)
                    runs.append({"urg_macro_f1": macro_f1(yu_t, Pq.argmax(1), NU),
                                 "critical_recall": float((Pq.argmax(1)[yu_t == 3] == 3).mean()),
                                 "under_triage_rate": float((Pq.argmax(1)[yu_t >= 2] <= 1).mean()),
                                 "spec_macro_f1": macro_f1(ys_t[st], Pq_s[st].argmax(1), NS)})
                rob[cn] = {k: float(np.mean([x[k] for x in runs])) for k in runs[0]}
            rng2 = np.random.default_rng(991 + seed)
            for cn in EXT:
                runs = []
                for _ in range(2):
                    e, _x, _m, em, tmiss = DEG.inputs(D, te, cn, rng2)
                    X2 = feats(D, te, use_emb, extra_miss=em)
                    if use_emb:
                        X2[:, -384:] = e
                    Pq, Pq_s = mu.predict_proba(X2), pred_s(X2)
                    runs.append({"urg_macro_f1": macro_f1(yu_t, Pq.argmax(1), NU),
                                 "critical_recall": float((Pq.argmax(1)[yu_t == 3] == 3).mean()),
                                 "under_triage_rate": float((Pq.argmax(1)[yu_t >= 2] <= 1).mean()),
                                 "spec_macro_f1": macro_f1(ys_t[st], Pq_s[st].argmax(1), NS)})
                rob[cn] = {k: float(np.mean([x[k] for x in runs])) for k in runs[0]}
            r["robustness"] = rob
            t1 = time.time()
            mu.predict_proba(Xte[:1000]); pred_s(Xte[:1000])
            r["inference_ms_per_1000"] = (time.time() - t1) * 1000
            r["params"] = int(mu.n_estimators_ * NU + ms.n_estimators_ * len(ms.classes_))
            r["train_seconds"] = time.time() - t0
            np.savez_compressed(OUT / f"{name}_s{seed}_test_probs.npz", urg=Pu.astype(np.float32),
                                spec=Ps_all[st].astype(np.float32))
            f.write_text(json.dumps(r, indent=1))
            print(name, seed, "urgF1 %.3f specF1 %.3f %.0fs" % (r["urgency"]["macro_f1"], r["specialist"]["macro_f1"],
                                                               r["train_seconds"]), flush=True)


if __name__ == "__main__":
    main()
