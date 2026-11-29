"""Retrieval-augmented triage (vector embeddings of the chief complaint) - DEV study (VAL-B / MC-MED, test untouched).

Idea: embed every complaint with a multilingual sentence encoder; for a query, retrieve its k nearest labelled complaints from an
INDEX and use the (similarity-weighted) neighbour ESI distribution as features for a gradient-boosted model.
Because the index is data, not weights, it can be (a) augmented with Hindi/Hinglish renderings and (b) extended with a new
hospital's few labelled visits - adaptation WITHOUT retraining. Leakage control: training-row features are out-of-fold by patient.

Configs (all use 6 vitals + arrival + gender, MIMIC-trained, 1 seed): A = TF-IDF, B = retrieval only, C = TF-IDF + retrieval.
Studies: (1) in-domain VAL-B, (2) language shift (index English vs augmented), (3) MC-MED zero-shot and index-adaptation.
Embedding cache lives in data/retrieval (gitignored; derived from credentialed text).
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
import numpy as np
import pandas as pd
import torch
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from triagesafe import crc  # noqa: E402
from triagesafe import data as D  # noqa: E402
from triagesafe import multilingual as ML  # noqa: E402
from triagesafe.metrics import triage_metrics  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ts_mcmed_shift import load_mcmed, load_mimic, pooled_crc, op  # noqa: E402

OUT = D.ROOT / "results" / "triagesafe"
CACHE = D.ROOT / "data" / "retrieval"
CACHE.mkdir(parents=True, exist_ok=True)
MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
K, TEMP = 30, 0.05
ALPHA = 0.05
FINAL = bool(os.environ.get("FINAL"))  # final: configs A and C only, scores the sealed MIMIC test once, saves probabilities
SEEDS = int(os.environ.get("SEEDS", "1"))


class Bag:
    """Mean of several LightGBM boosters (seed bagging); predict() mimics Booster.predict."""
    best_iteration = None

    def __init__(self, boosters):
        self.b = boosters

    def predict(self, X, num_iteration=None):
        return np.mean([b.predict(X, num_iteration=b.best_iteration) for b in self.b], axis=0)


def norm(s):
    return pd.Series(s).fillna("").astype(str).str.lower().str.strip().to_numpy()


def embed_all(strings):
    f = CACHE / "emb.npz"
    have = {}
    if f.exists():
        z = np.load(f, allow_pickle=True)
        have = dict(zip(z["s"].tolist(), z["e"]))
    new = [s for s in strings if s not in have]
    if new:
        from sentence_transformers import SentenceTransformer
        m = SentenceTransformer(MODEL, device="cpu")
        t0 = time.time()
        e = m.encode(new, batch_size=256, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
        print(f"embedded {len(new)} strings in {time.time()-t0:.0f}s", flush=True)
        have.update(dict(zip(new, e)))
        np.savez(f, s=np.array(list(have), dtype=object), e=np.stack(list(have.values())))
    return np.stack([have[s] for s in strings])


def knn_feats(Q, Eref, Cref, k=K, T=TEMP, chunk=1024):
    """Neighbour ESI distribution (5), top-1 similarity, log neighbour mass. Reference rows with zero count are dropped."""
    keep = Cref.sum(1) > 0
    R, C = torch.from_numpy(Eref[keep]), torch.from_numpy(Cref[keep]).float()
    n = C.sum(1)
    Qt, out = torch.from_numpy(Q), []
    for i in range(0, len(Qt), chunk):
        v, ix = torch.topk(Qt[i:i + chunk] @ R.T, k, dim=1)
        w = torch.exp((v - v[:, :1]) / T)
        num = (w.unsqueeze(2) * C[ix]).sum(1)
        out.append(torch.cat([num / num.sum(1, keepdim=True).clamp_min(1e-9), v[:, :1], torch.log1p((w * n[ix]).sum(1, keepdim=True))], 1))
    return torch.cat(out).numpy()


def counts(ids, y, n_u):
    C = np.zeros((n_u, 5), np.float32)
    np.add.at(C, (ids, y), 1.0)
    return C


def metrics(P, y):
    m = triage_metrics(y, P.argmax(1), P)
    return {"macro_f1": m["macro_f1"], "qwk": m["qwk"], "critical_auroc": float(roc_auc_score(y <= 1, P[:, 0] + P[:, 1]))}


def main():
    import lightgbm as lgb

    t0 = time.time()
    Xtr, Ctr, ytr, dtr = load_mimic("train")
    Xva, Cva, yva, dva = load_mimic("val")
    Xm, Cm, ym, gm = load_mcmed()
    if FINAL:
        Xte, Cte, yte, dte = load_mimic("test")
    if os.environ.get("SMOKE"):  # tiny run to catch bugs; writes nothing
        a, b, c = np.arange(0, len(ytr), 15), np.arange(0, len(yva), 8), np.arange(0, len(ym), 6)
        Xtr, Ctr, ytr, dtr = Xtr.iloc[a].reset_index(drop=True), Ctr.iloc[a].reset_index(drop=True), ytr[a], dtr.iloc[a].reset_index(drop=True)
        Xva, Cva, yva, dva = Xva.iloc[b].reset_index(drop=True), Cva.iloc[b].reset_index(drop=True), yva[b], dva.iloc[b].reset_index(drop=True)
        Xm, Cm, ym, gm = Xm.iloc[c].reset_index(drop=True), Cm.iloc[c].reset_index(drop=True), ym[c], gm[c]
    ia, ib = D.grouped_halves(dva, seed=0)
    tr_keys, held = ML.split_keys()
    s_tr, s_va, s_m = norm(Ctr), norm(Cva), norm(Cm)

    # ---- string universe + renderings ------------------------------------------------------
    u_tr = pd.unique(s_tr)
    u_va = pd.unique(s_va)
    r_tr = {sc: [ML.render(t, sc, 1.0, None, tr_keys) for t in u_tr] for sc in ("hinglish", "hindi")}  # index augmentation
    conds = {"english": lambda t: t,
             "hinglish": lambda t: ML.render(t, "hinglish"), "hindi": lambda t: ML.render(t, "hindi"),
             "heldout_hinglish": lambda t: ML.render(t, "hinglish", 1.0, None, held),
             "heldout_hindi": lambda t: ML.render(t, "hindi", 1.0, None, held)}
    r_va = {c: [fn(t) for t in u_va] for c, fn in conds.items()}
    universe = pd.unique(np.concatenate([u_tr, u_va, pd.unique(s_m), *( [pd.unique(norm(Cte))] if FINAL else [] ), *r_tr.values(), *r_va.values()]))
    idx_of = pd.Index(universe)
    E = embed_all(universe.tolist())
    emb = lambda strs: E[idx_of.get_indexer(strs)]
    print(f"universe={len(universe)} unique-train={len(u_tr)} ({time.time()-t0:.0f}s)", flush=True)

    # ---- out-of-fold retrieval features for TRAIN rows ---------------------------------------
    uid_tr = pd.Index(u_tr).get_indexer(s_tr)
    Etr = emb(u_tr)
    subj = dtr.subject_id.to_numpy()
    up = np.unique(subj)
    np.random.default_rng(0).shuffle(up)
    fold = pd.Series(np.arange(len(up)) % 5, index=up).reindex(subj).to_numpy()
    Call = counts(uid_tr, ytr, len(u_tr))
    Ftr_ret = np.zeros((len(ytr), 7), np.float32)
    for f in range(5):
        m = fold == f
        fu = np.unique(uid_tr[m])
        Fu = knn_feats(Etr[fu], Etr, Call - counts(uid_tr[m], ytr[m], len(u_tr)))
        lut = np.zeros((len(u_tr), 7), np.float32)
        lut[fu] = Fu
        Ftr_ret[m] = lut[uid_tr[m]]
    print(f"OOF train retrieval features done ({time.time()-t0:.0f}s)", flush=True)

    # ---- eval-time features -------------------------------------------------------------------
    def feats_for(strs, ref_E, ref_C):
        u = pd.unique(strs)
        F = knn_feats(emb(u), ref_E, ref_C)
        lut = pd.Index(u)
        return F[lut.get_indexer(strs)]

    Eaug = np.concatenate([Etr, emb(r_tr["hinglish"]), emb(r_tr["hindi"])])
    Caug = np.concatenate([Call, Call, Call])
    tf = TfidfVectorizer(ngram_range=(1, 2), min_df=30, max_features=1500, token_pattern=r"[a-z0-9/]+", sublinear_tf=True)
    T_tr = tf.fit_transform(Ctr)
    mkX = lambda X, T, F: sparse.hstack([sparse.csr_matrix(X.to_numpy(dtype=np.float32)), *( [T] if T is not None else []),
                                          sparse.csr_matrix(F) if F is not None else sparse.csr_matrix((len(X), 0))], format="csr")
    cfg = {"A_tfidf": (True, False), "B_retrieval": (False, True), "C_tfidf+retrieval": (True, True)}
    if FINAL:
        cfg.pop("B_retrieval")
    Fva_ret = feats_for(s_va, Etr, Call)
    Fm_ret0 = feats_for(s_m, Etr, Call)
    w = (1.0 / np.sqrt(D.class_prior(ytr)))[ytr]
    params = dict(objective="multiclass", num_class=5, learning_rate=0.08, num_leaves=63, min_data_in_leaf=40, feature_fraction=0.7,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=2.0, n_jobs=12, verbose=-1, seed=42)
    res = {"K": K, "T": TEMP, "n_unique_train_cc": int(len(u_tr)), "inDomain": {}, "language": {}, "mcmed": {}}
    models = {}
    for name, (use_t, use_r) in cfg.items():
        Ftr = mkX(Xtr, T_tr if use_t else None, Ftr_ret if use_r else None)
        Fva = mkX(Xva, tf.transform(Cva) if use_t else None, Fva_ret if use_r else None)
        dt = lgb.Dataset(Ftr, ytr, weight=w / w.mean())
        boosters = []
        for sd in range(SEEDS):
            boosters.append(lgb.train({**params, "seed": 42 + sd}, dt, 800, valid_sets=[lgb.Dataset(Fva[ia], yva[ia], reference=dt)],
                                      callbacks=[lgb.early_stopping(40, verbose=False)]))
        bst = models[name] = Bag(boosters)
        P = bst.predict(Fva)
        res["inDomain"][name] = {"iters": [int(b.best_iteration) for b in boosters], **metrics(P[ib], yva[ib])}
        if FINAL:
            tag = name[0]
            np.save(OUT / f"probs_ret_{tag}_val.npy", P.astype(np.float32))
            Fte_ret = feats_for(norm(Cte), Etr, Call)
            Pte = bst.predict(mkX(Xte, tf.transform(Cte) if use_t else None, Fte_ret if use_r else None))
            np.save(OUT / f"probs_ret_{tag}_test.npy", Pte.astype(np.float32))
            res["inDomain"][name]["test"] = metrics(Pte, yte)
        print(name, res["inDomain"][name], f"({time.time()-t0:.0f}s)", flush=True)

    # ---- language shift: val-B, English-only index vs augmented index ------------------------------
    sub_va = lambda strs: np.asarray(strs)
    for cond in conds:
        rendered = np.asarray(r_va[cond])[pd.Index(u_va).get_indexer(s_va)]
        res["language"][cond] = {}
        for name, (use_t, use_r) in cfg.items():
            for ixname, (rE, rC) in (("index_en", (Etr, Call)), ("index_aug", (Eaug, Caug))):
                if not use_r and ixname == "index_aug":
                    continue
                T = tf.transform(pd.Series(rendered)) if use_t else None
                F = feats_for(rendered, rE, rC) if use_r else None
                P = models[name].predict(mkX(Xva, T, F), num_iteration=models[name].best_iteration)
                res["language"][cond][f"{name}|{ixname}"] = metrics(P[ib], yva[ib])
        print("lang", cond, {k: round(v["macro_f1"], 3) for k, v in res["language"][cond].items()}, flush=True)

    # ---- MC-MED: zero-shot and index adaptation with local labels -----------------------------------------
    uid_m = pd.Index(pd.unique(s_m)).get_indexer(s_m)
    Em_u = emb(pd.unique(s_m))
    Tm = tf.transform(Cm)
    def predict_m(name, F):
        use_t, use_r = cfg[name]
        return models[name].predict(mkX(Xm, Tm if use_t else None, F if use_r else None), num_iteration=models[name].best_iteration)
    rng = np.random.default_rng(0)
    pats = np.unique(gm)
    Pb_va = {n: models[n].predict(mkX(Xva, tf.transform(Cva) if cfg[n][0] else None, Fva_ret if cfg[n][1] else None),
                                   num_iteration=models[n].best_iteration)[ib] for n in cfg}
    for name in cfg:
        P0 = predict_m(name, Fm_ret0)
        if FINAL:
            np.save(OUT / f"probs_ret_{name[0]}_mcmed.npy", P0.astype(np.float32))
        lam = pooled_crc(Pb_va[name], yva[ib], ALPHA)
        miss, flag = op(P0, ym, lam)
        res["mcmed"][name] = {"zero_shot": {**metrics(P0, ym), "mimic_lam_miss": miss, "mimic_lam_flag": flag}, "adapt": {}}
        print("mcmed zero-shot", name, res["mcmed"][name]["zero_shot"], flush=True)
    n_cal, reps = 1000, 10
    for n_idx in (0, 1000, 5000):
        acc = {n: [] for n in cfg}
        for r in range(reps):
            rng.shuffle(pats)
            rank = pd.Series(np.arange(len(pats)), index=pats).reindex(gm).to_numpy()
            order = np.argsort(rank, kind="stable")
            cum = np.cumsum(np.ones(len(order)))
            idx_rows = order[:n_idx]
            cal_rows = order[n_idx:n_idx + n_cal]
            used = set(gm[idx_rows].tolist()) | set(gm[cal_rows].tolist())
            test_rows = np.where(~np.isin(gm, list(used)))[0]
            Cloc = counts(uid_m[idx_rows], ym[idx_rows], len(Em_u)) if n_idx else np.zeros((len(Em_u), 5), np.float32)
            Fu = knn_feats(Em_u, np.concatenate([Etr, Em_u]), np.concatenate([Call, Cloc]))
            F = Fu[uid_m]
            for name in cfg:
                P = predict_m(name, F)
                lam = pooled_crc(P[cal_rows], ym[cal_rows], ALPHA)
                miss, flag = op(P[test_rows], ym[test_rows], lam)
                acc[name].append({**metrics(P[test_rows], ym[test_rows]), "miss": miss, "flag": flag})
        for name in cfg:
            res["mcmed"][name]["adapt"][str(n_idx)] = {k: float(np.mean([a[k] for a in acc[name]])) for k in acc[name][0]}
            print("mcmed adapt", n_idx, name, {k: round(v, 3) for k, v in res["mcmed"][name]["adapt"][str(n_idx)].items()}, flush=True)
    if os.environ.get("SMOKE"):
        print("SMOKE ok (nothing written)")
        return
    (OUT / ("retrieval_final.json" if FINAL else "retrieval_dev.json")).write_text(json.dumps(res, indent=1))
    print("wrote retrieval_dev.json", f"({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
