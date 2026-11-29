"""Train the dashboard model (model C, one seed) on MIMIC train and save local artifacts to data/dashboard.

Calibrates the safety threshold lambda on MIMIC VAL-B (finite-sample CRC) for alpha = 0.05 and 0.10, and builds the embedding-map data
(complaints seen >= MIN_COUNT times, 3-D PCA). Nothing here is committed (data/dashboard is gitignored).
Usage: python dashboard/build_artifacts.py
"""
import os
import pickle
import sys
import time
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from triagesafe import data as D  # noqa: E402
from ts_mcmed_shift import load_mimic, pooled_crc  # noqa: E402
from ts_retrieval import counts, embed_all, knn_feats, norm  # noqa: E402
from dashboard.core import ART  # noqa: E402

MIN_COUNT = 20


def main():
    import lightgbm as lgb

    t0 = time.time()
    ART.mkdir(parents=True, exist_ok=True)
    Xtr, Ctr, ytr, dtr = load_mimic("train")
    Xva, Cva, yva, dva = load_mimic("val")
    ia, ib = D.grouped_halves(dva, seed=0)
    s_tr, s_va = norm(Ctr), norm(Cva)
    u_tr = pd.unique(s_tr)
    uid_tr = pd.Index(u_tr).get_indexer(s_tr)
    allu = pd.unique(np.concatenate([u_tr, s_va]))
    idx_all = pd.Index(allu)
    E_all = embed_all(allu.tolist())
    Etr = E_all[idx_all.get_indexer(u_tr)].astype(np.float32)
    Call = counts(uid_tr, ytr, len(u_tr))

    subj = dtr.subject_id.to_numpy()
    up = np.unique(subj)
    np.random.default_rng(0).shuffle(up)
    fold = pd.Series(np.arange(len(up)) % 5, index=up).reindex(subj).to_numpy()
    Rtr = np.zeros((len(ytr), 7), np.float32)
    for f in range(5):
        m = fold == f
        fu = np.unique(uid_tr[m])
        lut = np.zeros((len(u_tr), 7), np.float32)
        lut[fu] = knn_feats(Etr[fu], Etr, Call - counts(uid_tr[m], ytr[m], len(u_tr)))
        Rtr[m] = lut[uid_tr[m]]
    uva = pd.unique(s_va)
    Fu = knn_feats(E_all[idx_all.get_indexer(uva)], Etr, Call)
    Rva = Fu[pd.Index(uva).get_indexer(s_va)]
    print(f"features ready ({time.time()-t0:.0f}s)", flush=True)

    tf = TfidfVectorizer(ngram_range=(1, 2), min_df=30, max_features=1500, token_pattern=r"[a-z0-9/]+", sublinear_tf=True)
    mk = lambda X, T, R: sparse.hstack([sparse.csr_matrix(X.to_numpy(dtype=np.float32)), T, sparse.csr_matrix(R)], format="csr")
    Ftr, Fva = mk(Xtr, tf.fit_transform(Ctr), Rtr), mk(Xva, tf.transform(Cva), Rva)
    w = (1.0 / np.sqrt(D.class_prior(ytr)))[ytr]
    params = dict(objective="multiclass", num_class=5, learning_rate=0.1, num_leaves=63, min_data_in_leaf=40, feature_fraction=0.7,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=2.0, n_jobs=12, verbose=-1, seed=42)
    d = lgb.Dataset(Ftr, ytr, weight=w / w.mean())
    bst = lgb.train(params, d, 500, valid_sets=[lgb.Dataset(Fva[ia], yva[ia], reference=d)], callbacks=[lgb.early_stopping(30, verbose=False)])
    bst.save_model(str(ART / "model.txt"), num_iteration=bst.best_iteration)
    Pva = bst.predict(Fva, num_iteration=bst.best_iteration)
    lam = {a: pooled_crc(Pva[ib], yva[ib], a) for a in (0.05, 0.10)}
    crit = yva[ib] <= 1
    stats = {}
    for a, l in lam.items():
        flag = (Pva[ib][:, 0] + Pva[ib][:, 1]) >= l
        stats[a] = {"lam": l, "miss": float((~flag[crit]).mean()), "flag": float(flag.mean()), "ppv": float(crit[flag].mean())}
    print("lambda/stats", stats, f"({time.time()-t0:.0f}s)", flush=True)

    meta = {"E": Etr, "C": Call, "strings": u_tr, "tfidf": tf, "lam": lam, "stats": stats, "n_train_rows": int(len(ytr))}
    meta.update(build_map(Etr, Call))
    with open(ART / "meta.pkl", "wb") as f:
        pickle.dump(meta, f)
    print(f"saved artifacts; map points={len(meta['map']['idx'])} ({time.time()-t0:.0f}s)")


def build_map(Etr, Call):
    """Embedding map: frequent complaints only (aggregated; no patient rows). 3-D t-SNE for layout, PCA kept as a fallback projection."""
    from sklearn.manifold import TSNE
    n = Call.sum(1)
    sel = np.where(n >= MIN_COUNT)[0]
    pca = PCA(3, random_state=0).fit(Etr[sel])
    xyz = TSNE(n_components=3, perplexity=30, init="pca", random_state=0, metric="cosine").fit_transform(Etr[sel])
    xyz = ((xyz - xyz.mean(0)) / xyz.std()).astype(np.float32)
    return {"map": {"idx": sel, "xyz": xyz, "n": n[sel], "crit_share": (Call[sel, 0] + Call[sel, 1]) / n[sel],
                    "mean_esi": (Call[sel] * np.arange(1, 6)).sum(1) / n[sel], "layout": "3-D t-SNE (cosine)"}, "pca": pca}


if __name__ == "__main__":
    if "--map-only" in sys.argv:  # rebuild just the map from the saved artifacts (no retraining)
        with open(ART / "meta.pkl", "rb") as f:
            meta = pickle.load(f)
        meta.update(build_map(meta["E"], meta["C"]))
        with open(ART / "meta.pkl", "wb") as f:
            pickle.dump(meta, f)
        print("map rebuilt, points =", len(meta["map"]["idx"]))
    else:
        main()
