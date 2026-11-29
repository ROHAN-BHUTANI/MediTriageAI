"""Cross-site decomposition and retrieval ablations (DEV: MIMIC VAL-B and MC-MED zero-shot; test split untouched).

Variants (5-class LightGBM, MIMIC-trained, common features): V vitals+arrival only; T TF-IDF only; R_only retrieval only;
A = V+T; C = V+T+R; R = V+R; E = V+PCA(embedding); K = V+TF-IDF-kNN; Y = V+complaint target-encoding.
A and C are fitted with 3 separate seeds (per-seed spread, paired gain). k/tau ablation on R. Also complaint-overlap diagnostics.
Metrics: critical AUROC (P(ESI1)+P(ESI2)) and QWK. Aggregates only -> results/triagesafe/decomp.json
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from triagesafe import data as D  # noqa: E402
from triagesafe.metrics import triage_metrics  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ts_mcmed_shift import load_mcmed, load_mimic  # noqa: E402
from ts_retrieval import counts, embed_all, knn_feats, norm  # noqa: E402

OUT = D.ROOT / "results" / "triagesafe"


def met(P, y):
    return {"auroc": float(roc_auc_score(y <= 1, P[:, 0] + P[:, 1])), "qwk": float(triage_metrics(y, P.argmax(1), P)["qwk"])}


def main():
    import lightgbm as lgb

    t0 = time.time()
    Xtr, Ctr, ytr, dtr = load_mimic("train")
    Xva, Cva, yva, dva = load_mimic("val")
    Xm, Cm, ym, _ = load_mcmed()
    ia, ib = D.grouped_halves(dva, seed=0)
    s_tr, s_va, s_m = norm(Ctr), norm(Cva), norm(Cm)
    u_tr = pd.unique(s_tr)
    idx_tr = pd.Index(u_tr)
    uid_tr = idx_tr.get_indexer(s_tr)
    allu = pd.unique(np.concatenate([u_tr, s_va, s_m]))
    idx_all = pd.Index(allu)
    E = embed_all(allu.tolist())
    emb = lambda strs: E[idx_all.get_indexer(strs)]
    Etr = emb(u_tr)
    prior = D.class_prior(ytr)
    w = (1.0 / np.sqrt(prior))[ytr]
    subj = dtr.subject_id.to_numpy()
    up = np.unique(subj)
    np.random.default_rng(0).shuffle(up)
    fold = pd.Series(np.arange(len(up)) % 5, index=up).reindex(subj).to_numpy()
    Call = counts(uid_tr, ytr, len(u_tr))

    def oof(fn, dim):
        out = np.zeros((len(ytr), dim), np.float32)
        for f in range(5):
            m = fold == f
            fu = np.unique(uid_tr[m])
            lut = np.zeros((len(u_tr), dim), np.float32)
            lut[fu] = fn(fu, Call - counts(uid_tr[m], ytr[m], len(u_tr)))
            out[m] = lut[uid_tr[m]]
        return out

    def ev_feats(strs, fn_query):
        u = pd.unique(strs)
        return fn_query(u)[pd.Index(u).get_indexer(strs)]

    # ---- feature families -------------------------------------------------------------------------
    tf = TfidfVectorizer(ngram_range=(1, 2), min_df=30, max_features=1500, token_pattern=r"[a-z0-9/]+", sublinear_tf=True)
    T_tr, T_va, T_m = tf.fit_transform(Ctr), tf.transform(Cva), tf.transform(Cm)
    tfk = TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_features=1500, token_pattern=r"[a-z0-9/]+", sublinear_tf=True)
    Ktr = tfk.fit_transform(u_tr).toarray().astype(np.float32)
    pca = PCA(32, random_state=0).fit(Etr)
    M = 5.0
    te = lambda C: np.c_[(C + M * prior) / (C.sum(1, keepdims=True) + M), np.log1p(C.sum(1))].astype(np.float32)

    def R_fam(k=30, tau=0.05):
        tr = oof(lambda q, C: knn_feats(Etr[q], Etr, C, k, tau), 7)
        va = ev_feats(s_va, lambda u: knn_feats(emb(u), Etr, Call, k, tau))
        mm = ev_feats(s_m, lambda u: knn_feats(emb(u), Etr, Call, k, tau))
        return tr, va, mm

    fam = {"R": R_fam()}
    fam["K"] = (oof(lambda q, C: knn_feats(Ktr[q], Ktr, C), 7),
                ev_feats(s_va, lambda u: knn_feats(tfk.transform(u).toarray().astype(np.float32), Ktr, Call)),
                ev_feats(s_m, lambda u: knn_feats(tfk.transform(u).toarray().astype(np.float32), Ktr, Call)))
    def te_query(u):
        j = idx_tr.get_indexer(u)
        C = np.where((j >= 0)[:, None], Call[np.clip(j, 0, None)], 0.0).astype(np.float32)
        return te(C)
    fam["Y"] = (oof(lambda q, C: te(C[q]), 6), ev_feats(s_va, te_query), ev_feats(s_m, te_query))
    fam["E"] = (pca.transform(emb(s_tr)).astype(np.float32), pca.transform(emb(s_va)).astype(np.float32), pca.transform(emb(s_m)).astype(np.float32))
    print(f"features ready ({time.time()-t0:.0f}s)", flush=True)

    base = (Xtr.to_numpy(np.float32), Xva.to_numpy(np.float32), Xm.to_numpy(np.float32))
    def mat(use_v=False, use_t=False, fams=(), famset=fam):
        out = []
        for i, T in enumerate((T_tr, T_va, T_m)):
            parts = ([sparse.csr_matrix(base[i])] if use_v else []) + ([T] if use_t else []) + [sparse.csr_matrix(famset[f][i]) for f in fams]
            out.append(sparse.hstack(parts, format="csr"))
        return out

    params = dict(objective="multiclass", num_class=5, learning_rate=0.1, num_leaves=63, min_data_in_leaf=40, feature_fraction=0.7,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=2.0, n_jobs=12, verbose=-1)

    def fit(name, F, seeds=(42,)):
        Ftr, Fva, Fm = F
        d = lgb.Dataset(Ftr, ytr, weight=w / w.mean())
        Pv, Pm, per = 0, 0, []
        for sd in seeds:
            b = lgb.train({**params, "seed": sd}, d, 400, valid_sets=[lgb.Dataset(Fva[ia], yva[ia], reference=d)], callbacks=[lgb.early_stopping(30, verbose=False)])
            pv, pm = b.predict(Fva, num_iteration=b.best_iteration), b.predict(Fm, num_iteration=b.best_iteration)
            per.append({"valB": met(pv[ib], yva[ib]), "mcmed": met(pm, ym)})
            Pv, Pm = Pv + pv / len(seeds), Pm + pm / len(seeds)
        r = {"valB": met(Pv[ib], yva[ib]), "mcmed": met(Pm, ym), "per_seed": per if len(seeds) > 1 else None}
        print(name, {k: {a: round(b_, 3) for a, b_ in v.items()} for k, v in r.items() if k != "per_seed"}, f"({time.time()-t0:.0f}s)", flush=True)
        return r

    res = {"variants": {}, "ktau": {}, "overlap": {}}
    spec = {"V_vitals_only": mat(use_v=True), "T_tfidf_only": mat(use_t=True), "R_only_retrieval": mat(fams=("R",)),
            "R_vitals+retrieval": mat(use_v=True, fams=("R",)), "E_vitals+embedding_pca": mat(use_v=True, fams=("E",)),
            "K_vitals+tfidf_knn": mat(use_v=True, fams=("K",)), "Y_vitals+target_encoding": mat(use_v=True, fams=("Y",))}
    for name, F in spec.items():
        res["variants"][name] = fit(name, F)
    res["variants"]["A_vitals+tfidf"] = fit("A", mat(use_v=True, use_t=True), seeds=(42, 43, 44))
    res["variants"]["C_vitals+tfidf+retrieval"] = fit("C", mat(use_v=True, use_t=True, fams=("R",)), seeds=(42, 43, 44))
    a, c = res["variants"]["A_vitals+tfidf"]["per_seed"], res["variants"]["C_vitals+tfidf+retrieval"]["per_seed"]
    res["seed_gain_C_minus_A"] = {s: {m: [c[i][s][m] - a[i][s][m] for i in range(3)] for m in ("auroc", "qwk")} for s in ("valB", "mcmed")}
    for k, tau in ((10, 0.05), (100, 0.05), (30, 0.02), (30, 0.2)):
        fk = {"R": R_fam(k, tau)}
        res["ktau"][f"k={k},tau={tau}"] = fit(f"R k={k} tau={tau}", mat(use_v=True, fams=("R",), famset=fk))
    res["ktau"]["k=30,tau=0.05"] = res["variants"]["R_vitals+retrieval"]
    seen = lambda strs: float(np.isin(strs, u_tr).mean())
    res["overlap"] = {"exact_complaint_seen_in_train": {"mimic_valB": seen(s_va[ib]), "mcmed": seen(s_m)},
                      "rows_with_no_tfidf_vocab_hit": {"mimic_valB": float((T_va[ib].getnnz(axis=1) == 0).mean()), "mcmed": float((T_m.getnnz(axis=1) == 0).mean())},
                      "unique_complaints": {"mcmed": int(len(pd.unique(s_m))), "mimic_train": int(len(u_tr))}}
    (OUT / "decomp.json").write_text(json.dumps(res, indent=1))
    print("wrote decomp.json", f"({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
