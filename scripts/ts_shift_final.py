"""Round-2 experiments on saved probabilities (models A = TF-IDF, C = TF-IDF+retrieval; common features, 3 seeds).

1. Zero-shot threshold (calibrated on MIMIC VAL-B) at MC-MED with patient-bootstrap CIs, incl. PPV.
2. Naive vs finite-sample-corrected (CRC) threshold across local calibration sizes (500 patient-grouped repetitions).
3. Matched-miss baselines (random, logistic regression on vitals, vitals-only GBM, A, C): flag rate and PPV at the same miss target.
4. Shift diagnostics (prevalence, ESI mix, arrival mix, vitals, domain-classifier AUROC, vitals-only AUROC per site).
5. Label-free score-reweighted CRC (covariate-shift style) vs zero-shot.
6. Fine-tuning A on local labels vs extending the retrieval index (C) at equal local-label budgets.
Aggregates only -> results/triagesafe/shift_final.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from triagesafe import crc  # noqa: E402
from triagesafe import data as D  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ts_mcmed_shift import load_mcmed, load_mimic, pooled_crc  # noqa: E402

OUT = D.ROOT / "results" / "triagesafe"
GRID = crc.LAM_GRID
ALPHAS = [0.05, 0.10]
rng = np.random.default_rng(0)


def crit_score(P):
    return P[:, 0] + P[:, 1]


def lam_for(s_crit, alpha, correct=True, w=None):
    """Largest lambda with (corrected) miss <= alpha. Weighted version uses w + max-weight test-point mass (Tibshirani-style)."""
    ss_idx = np.argsort(s_crit)
    ss = s_crit[ss_idx]
    if w is None:
        n = len(ss)
        miss = np.searchsorted(ss, GRID, side="left") / n
        risk = n / (n + 1) * miss + 1 / (n + 1) if correct else miss
    else:
        ww = w[ss_idx]
        cum = np.concatenate([[0], np.cumsum(ww)])
        miss = cum[np.searchsorted(ss, GRID, side="left")]
        risk = (miss + ww.max()) / (ww.sum() + ww.max())
    ok = np.where(risk <= alpha)[0]
    return float(GRID[ok[0]]) if len(ok) else float(GRID[-1])


def ev(s, crit, lam):
    flag = s >= lam
    return float((s[crit] < lam).mean()), float(flag.mean()), float(crit[flag].mean()) if flag.any() else float("nan")


def draw(gm, G, counts, n):
    perm = rng.permutation(G)
    k = int(np.searchsorted(np.cumsum(counts[perm]), n)) + 1
    inc = np.zeros(G, bool)
    inc[perm[:k]] = True
    return inc[gm]


def main():
    import lightgbm as lgb

    t0 = time.time()
    Xtr, Ctr, ytr, dtr = load_mimic("train")
    Xva, Cva, yva, dva = load_mimic("val")
    Xm, Cm, ym, _ = load_mcmed()
    gm = np.load(D.ROOT / "data" / "mc_med" / "shift_probs.npz")["gm"]
    assert len(gm) == len(ym)
    ia, ib = D.grouped_halves(dva, seed=0)
    G = int(gm.max()) + 1
    counts = np.bincount(gm, minlength=G)
    critm, critb = ym <= 1, yva[ib] <= 1
    S = {k: {"val": crit_score(np.load(OUT / f"probs_ret_{k}_val.npy")[ib]), "m": crit_score(np.load(OUT / f"probs_ret_{k}_mcmed.npy"))} for k in "AC"}
    # self-check: fast lambda == library lambda
    Pv = np.load(OUT / "probs_ret_C_val.npy")[ib]
    assert abs(lam_for(S["C"]["val"][critb], 0.05) - pooled_crc(Pv, yva[ib], 0.05)) < 1e-9
    res = {"n_mcmed": int(len(ym)), "n_patients": int(G)}

    # 1. zero-shot with patient bootstrap
    res["zero_shot"] = {}
    for k in "AC":
        for a in ALPHAS:
            lam = lam_for(S[k]["val"][critb], a)
            pt = ev(S[k]["m"], critm, lam)
            bs = []
            for _ in range(500):
                w = np.bincount(rng.integers(0, G, G), minlength=G)[gm].astype(float)
                fl = S[k]["m"] >= lam
                bs.append(((w * critm * (S[k]["m"] < lam)).sum() / (w * critm).sum(), (w * fl).sum() / w.sum(), (w * critm * fl).sum() / (w * fl).sum()))
            bs = np.array(bs)
            mb = ev(S[k]["val"], critb, lam)
            res["zero_shot"][f"{k}@{a}"] = {"lam": lam, "mimic_valB_miss": mb[0], "mimic_valB_flag": mb[1], "mimic_valB_ppv": mb[2],
                                            **{n: {"point": float(p), "lo": float(np.percentile(bs[:, i], 2.5)), "hi": float(np.percentile(bs[:, i], 97.5))}
                                               for i, (n, p) in enumerate(zip(("miss", "flag", "ppv"), pt))}}
    print("1 done", f"({time.time()-t0:.0f}s)", flush=True)

    # 2. naive vs CRC across local calibration sizes (model C)
    res["naive_vs_crc"] = []
    s = S["C"]["m"]
    for a in ALPHAS:
        for n in (50, 100, 250, 500, 1000, 2500):
            acc = {"naive": [], "crc": []}
            for _ in range(500):
                cal = draw(gm, G, counts, n)
                sc = s[cal & critm]
                if len(sc) < 2:
                    continue
                for rule in acc:
                    lam = lam_for(sc, a, correct=(rule == "crc"))
                    acc[rule].append(ev(s[~cal], critm[~cal], lam) + (int(cal.sum()),))
            row = {"alpha": a, "n_cal": n, "mean_n_visits": float(np.mean([x[3] for x in acc["crc"]]))}
            for rule, v in acc.items():
                v = np.array(v)[:, :3]
                row[rule] = {"mean_miss": float(v[:, 0].mean()), "p95_miss": float(np.percentile(v[:, 0], 95)),
                             "frac_above": float((v[:, 0] > a).mean()), "mean_flag": float(v[:, 1].mean()), "mean_ppv": float(np.nanmean(v[:, 2]))}
            res["naive_vs_crc"].append(row)
    print("2 done", f"({time.time()-t0:.0f}s)", flush=True)

    # 3. matched-miss baselines: scores on MIMIC (for training) and MC-MED
    med = Xtr.median()
    mu, sd = Xtr.fillna(med).mean(), Xtr.fillna(med).std().replace(0, 1)
    z = lambda X: ((X.fillna(med) - mu) / sd).clip(-6, 6).to_numpy()
    yc = (ytr <= 1).astype(int)
    lr = LogisticRegression(max_iter=300, C=1.0).fit(z(Xtr), yc)
    lgbv = lgb.train(dict(objective="binary", learning_rate=0.1, num_leaves=63, min_data_in_leaf=60, feature_fraction=0.8, verbose=-1, n_jobs=12, seed=1),
                     lgb.Dataset(Xtr, yc), 400, valid_sets=[lgb.Dataset(Xva.iloc[ia], (yva[ia] <= 1).astype(int))],
                     callbacks=[lgb.early_stopping(30, verbose=False)])
    base = {"random": (rng.random(len(ym)), None),
            "logreg_vitals": (lr.predict_proba(z(Xm))[:, 1], lr.predict_proba(z(Xva))[:, 1][ib]),
            "gbm_vitals_only": (lgbv.predict(Xm, num_iteration=lgbv.best_iteration), lgbv.predict(Xva, num_iteration=lgbv.best_iteration)[ib]),
            "A_tfidf": (S["A"]["m"], S["A"]["val"]), "C_retrieval": (S["C"]["m"], S["C"]["val"])}
    res["matched"] = {}
    for name, (sm, sv) in base.items():
        res["matched"][name] = {"auroc_mcmed": float(roc_auc_score(critm, sm)),
                                "auroc_mimic_valB": float(roc_auc_score(critb, sv)) if sv is not None else None}
        for a in ALPHAS:
            acc = []
            for _ in range(100):
                cal = draw(gm, G, counts, 1000)
                lam = lam_for(sm[cal & critm], a)
                acc.append(ev(sm[~cal], critm[~cal], lam))
            v = np.array(acc)
            res["matched"][name][str(a)] = {"miss": float(v[:, 0].mean()), "flag": float(v[:, 1].mean()), "ppv": float(np.nanmean(v[:, 2]))}
    print("3 done", f"({time.time()-t0:.0f}s)", flush=True)

    # 4. shift diagnostics
    V6 = ["temperature", "heartrate", "resprate", "o2sat", "sbp", "dbp"]
    dom = lambda df: df
    Xb = Xva.iloc[ib].reset_index(drop=True)
    res["diag"] = {
        "crit_prevalence": {"mimic_valB": float(critb.mean()), "mcmed": float(critm.mean())},
        "esi_mix": {"mimic_valB": np.bincount(yva[ib], minlength=5).tolist(), "mcmed": np.bincount(ym, minlength=5).tolist()},
        "transport_codes_mix": {"mimic_valB": np.bincount(Xb["transport"], minlength=5).tolist(), "mcmed": np.bincount(Xm["transport"], minlength=5).tolist()},
        "median_vitals": {"mimic_valB": Xb[V6].median().round(2).to_dict(), "mcmed": Xm[V6].median().round(2).to_dict()},
        "missing_vitals_frac": {"mimic_valB": Xb[V6].isna().mean().round(3).to_dict(), "mcmed": Xm[V6].isna().mean().round(3).to_dict()},
    }
    Xd = pd.concat([Xb, Xm.reset_index(drop=True)], ignore_index=True)
    yd = np.r_[np.zeros(len(Xb)), np.ones(len(Xm))]
    perm = rng.permutation(len(yd))
    half = len(perm) // 2
    dc = lgb.train(dict(objective="binary", learning_rate=0.1, num_leaves=31, verbose=-1, n_jobs=12), lgb.Dataset(Xd.iloc[perm[:half]], yd[perm[:half]]), 150)
    res["diag"]["domain_classifier_auroc_vitals_arrival_gender"] = float(roc_auc_score(yd[perm[half:]], dc.predict(Xd.iloc[perm[half:]])))
    res["diag"]["vitals_only_crit_auroc"] = {"mimic_valB": res["matched"]["gbm_vitals_only"]["auroc_mimic_valB"], "mcmed": res["matched"]["gbm_vitals_only"]["auroc_mcmed"]}
    print("4 done", f"({time.time()-t0:.0f}s)", flush=True)

    # 5. label-free score-reweighted CRC (model C): density ratio of the critical-score logit between sites, no MC-MED labels
    res["reweighted"] = {}
    lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    fe = lambda p: np.c_[lg(p), lg(p) ** 2]
    sv_all, sm_all = S["C"]["val"], S["C"]["m"]
    dcl = LogisticRegression(max_iter=300).fit(np.r_[fe(sv_all), fe(sm_all)], np.r_[np.zeros(len(sv_all)), np.ones(len(sm_all))])
    pr = dcl.predict_proba(fe(sv_all))[:, 1]
    w_all = pr / (1 - pr) * (len(sv_all) / len(sm_all))
    for a in ALPHAS:
        lam0, lam1 = lam_for(sv_all[critb], a), lam_for(sv_all[critb], a, w=w_all[critb])
        res["reweighted"][str(a)] = {"zero_shot": dict(zip(("miss", "flag", "ppv"), ev(sm_all, critm, lam0))),
                                     "reweighted": dict(zip(("miss", "flag", "ppv"), ev(sm_all, critm, lam1))), "lam0": lam0, "lam1": lam1}
    print("5 done", f"({time.time()-t0:.0f}s)", flush=True)

    # 6. fine-tune A on local labels vs retrieval-index extension (already in retrieval_final.json)
    tf = TfidfVectorizer(ngram_range=(1, 2), min_df=30, max_features=1500, token_pattern=r"[a-z0-9/]+", sublinear_tf=True)
    mk = lambda X, T: sparse.hstack([sparse.csr_matrix(X.to_numpy(dtype=np.float32)), T], format="csr")
    Ftr, Fva_, Fm_ = mk(Xtr, tf.fit_transform(Ctr)), mk(Xva, tf.transform(Cva)), mk(Xm, tf.transform(Cm))
    w = (1.0 / np.sqrt(D.class_prior(ytr)))[ytr]
    prm = dict(objective="multiclass", num_class=5, learning_rate=0.08, num_leaves=63, min_data_in_leaf=40, feature_fraction=0.7,
               bagging_fraction=0.8, bagging_freq=1, lambda_l2=2.0, n_jobs=12, verbose=-1, seed=42)
    dt = lgb.Dataset(Ftr, ytr, weight=w / w.mean(), free_raw_data=False)
    bst = lgb.train(prm, dt, 800, valid_sets=[lgb.Dataset(Fva_[ia], yva[ia], reference=dt)], callbacks=[lgb.early_stopping(40, verbose=False)])
    res["finetune"] = {}
    for n_loc in (1000, 5000):
        acc = []
        for _ in range(5):
            order = rng.permutation(G)
            cs = np.cumsum(counts[order])
            k_loc = int(np.searchsorted(cs, n_loc)) + 1
            loc = np.isin(gm, order[:k_loc])
            cal_p = order[k_loc:k_loc + 700]
            cal = np.isin(gm, cal_p) & ~loc
            test = ~loc & ~cal
            ft = lgb.train({**prm, "learning_rate": 0.03}, lgb.Dataset(Fm_[loc], ym[loc], free_raw_data=False), 100, init_model=bst)
            P = ft.predict(Fm_[cal | test])
            idx = np.where(cal | test)[0]
            s_all = np.zeros(len(ym))
            s_all[idx] = crit_score(P)
            lam = lam_for(s_all[cal & critm], 0.05)
            m_, f_, p_ = ev(s_all[test], critm[test], lam)
            acc.append((roc_auc_score(critm[test], s_all[test]), m_, f_, p_))
        v = np.array(acc)
        res["finetune"][str(n_loc)] = {"critical_auroc": float(v[:, 0].mean()), "miss": float(v[:, 1].mean()), "flag": float(v[:, 2].mean()), "ppv": float(v[:, 3].mean())}
        print("finetune", n_loc, res["finetune"][str(n_loc)], flush=True)
    (OUT / "shift_final.json").write_text(json.dumps(res, indent=1))
    print("wrote shift_final.json", f"({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
