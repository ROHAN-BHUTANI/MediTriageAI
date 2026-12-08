"""Third setting: zero-shot transfer from MIMIC-IV-ED to NHAMCS (CDC national ED survey, 2019-2021, adults).

Differences to flag in the paper: label is NHAMCS 'immediacy' (IMMEDR 1-5, ESI-like, not guaranteed ESI); complaint text is the NCHS
reason-for-visit classification title (coded, not free text); records are a survey sample (unweighted here); clusters = hospital-year.
Models (MIMIC-trained, 1 seed, common features): V vitals+arrival+sex, T complaint TF-IDF only, A = V+T, C = V+T+retrieval.
Outputs aggregates only -> results/triagesafe/nhamcs_shift.json
Run: python -I scripts/ts_nhamcs_shift.py  (needs data/nhamcs_docs/rfv_codes_*.json from ts_nhamcs_rfv.py and datasets/raw/nhamcs_ed)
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
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from triagesafe import crc  # noqa: E402
from triagesafe import data as D  # noqa: E402
from triagesafe.metrics import triage_metrics  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ts_mcmed_shift import feats, load_mimic  # noqa: E402
from ts_retrieval import counts, embed_all, knn_feats, norm  # noqa: E402
from ts_shift_final import lam_for  # noqa: E402

OUT = D.ROOT / "results" / "triagesafe"
RAW = D.ROOT / "datasets" / "raw" / "nhamcs_ed"
DOCS = D.ROOT / "data" / "nhamcs_docs"
DICT = D.ROOT / "meditriage" / "builder" / "adapters" / "nhamcs_dict.json"
FIELDS = ["IMMEDR", "TEMPF", "PULSE", "RESPR", "BPSYS", "BPDIAS", "POPCT", "ARREMS", "SEX", "AGE", "RFV1", "RFV2", "RFV3", "HOSPCODE"]
rng = np.random.default_rng(0)
ALPHAS = [0.05, 0.10]


def load_nhamcs():
    dd = json.loads(DICT.read_text())
    frames = []
    for y in ("2019", "2020", "2021"):
        cols = {c["name"]: c for c in dd[y]}
        rfv = json.loads((DOCS / f"rfv_codes_{y}.json").read_text())
        rows = []
        with open(RAW / f"ed{y}" / f"ed{y}", encoding="ascii", errors="ignore") as f:
            for line in f:
                r = {n: line[cols[n]["start"]:cols[n]["start"] + cols[n]["length"]].strip() for n in FIELDS}
                r["year"] = y
                r["text"] = ", ".join(rfv[r[k]] for k in ("RFV1", "RFV2", "RFV3") if r[k] in rfv)
                rows.append(r)
        frames.append(pd.DataFrame(rows))
    x = pd.concat(frames, ignore_index=True)
    num = lambda c: pd.to_numeric(x[c], errors="coerce")
    lab = num("IMMEDR")
    keep = lab.between(1, 5) & (num("AGE") >= 18) & (x.text != "")
    x = x[keep].copy()
    out = pd.DataFrame({"temperature": num("TEMPF")[keep] / 10.0, "heartrate": num("PULSE")[keep], "resprate": num("RESPR")[keep],
                        "o2sat": num("POPCT")[keep], "sbp": num("BPSYS")[keep], "dbp": num("BPDIAS")[keep]})
    for c in out.columns:  # non-positive codes are blank/unknown sentinels
        out.loc[out[c] <= 0, c] = np.nan
    tr = x.ARREMS.map({"1": "AMBULANCE", "2": "WALK IN"}).fillna("UNKNOWN")
    g = x.SEX.map({"1": "F", "2": "M"}).fillna("F")
    X = feats(out.reset_index(drop=True), tr.reset_index(drop=True), g.reset_index(drop=True))
    y = (num("IMMEDR")[keep].astype(int) - 1).to_numpy()
    cluster = pd.factorize(x.year + "_" + x.HOSPCODE)[0]
    return X, x.text.reset_index(drop=True), y, cluster


def met(P, y, w=None):
    pred = P.argmax(1)
    m = triage_metrics(y, pred, P)
    return {"auroc": float(roc_auc_score(y <= 1, P[:, 0] + P[:, 1], sample_weight=w)), "qwk": float(m["qwk"]), "macro_f1": float(m["macro_f1"])}


def main():
    import lightgbm as lgb

    t0 = time.time()
    Xtr, Ctr, ytr, dtr = load_mimic("train")
    Xva, Cva, yva, dva = load_mimic("val")
    Xn, Cn, yn, cl = load_nhamcs()
    ia, ib = D.grouped_halves(dva, seed=0)
    G = int(cl.max()) + 1
    counts_cl = np.bincount(cl, minlength=G)
    print(f"NHAMCS adults with usable triage level: {len(yn)} visits, {G} hospital-year clusters, critical share {np.mean(yn <= 1):.3f}", flush=True)
    s_tr, s_va, s_n = norm(Ctr), norm(Cva), norm(Cn)
    u_tr = pd.unique(s_tr)
    uid_tr = pd.Index(u_tr).get_indexer(s_tr)
    allu = pd.unique(np.concatenate([u_tr, s_va, s_n]))
    idx_all = pd.Index(allu)
    E = embed_all(allu.tolist())
    emb = lambda strs: E[idx_all.get_indexer(strs)]
    Etr = emb(u_tr)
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

    def ev_R(strs):
        u = pd.unique(strs)
        return knn_feats(emb(u), Etr, Call)[pd.Index(u).get_indexer(strs)]

    Rva, Rn = ev_R(s_va), ev_R(s_n)
    tf = TfidfVectorizer(ngram_range=(1, 2), min_df=30, max_features=1500, token_pattern=r"[a-z0-9/]+", sublinear_tf=True)
    Ttr, Tva, Tn = tf.fit_transform(Ctr), tf.transform(Cva), tf.transform(Cn)
    cells = lambda v, t, r, X, T, R: sparse.hstack(([sparse.csr_matrix(X.to_numpy(np.float32))] if v else []) + ([T] if t else []) +
                                                    ([sparse.csr_matrix(R)] if r else []), format="csr")
    spec = {"V_vitals_only": (1, 0, 0), "T_tfidf_only": (0, 1, 0), "A_vitals+tfidf": (1, 1, 0), "C_vitals+tfidf+retrieval": (1, 1, 1)}
    w = (1.0 / np.sqrt(D.class_prior(ytr)))[ytr]
    params = dict(objective="multiclass", num_class=5, learning_rate=0.1, num_leaves=63, min_data_in_leaf=40, feature_fraction=0.7,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=2.0, n_jobs=12, verbose=-1, seed=42)
    P = {}
    res = {"n_visits": int(len(yn)), "n_clusters": G, "crit_share": float(np.mean(yn <= 1)), "esi_mix": np.bincount(yn, minlength=5).tolist(), "models": {}}
    for name, (v, t, r) in spec.items():
        Ftr, Fva, Fn = cells(v, t, r, Xtr, Ttr, Rtr), cells(v, t, r, Xva, Tva, Rva), cells(v, t, r, Xn, Tn, Rn)
        d = lgb.Dataset(Ftr, ytr, weight=w / w.mean())
        b = lgb.train(params, d, 400, valid_sets=[lgb.Dataset(Fva[ia], yva[ia], reference=d)], callbacks=[lgb.early_stopping(30, verbose=False)])
        pv, pn = b.predict(Fva, num_iteration=b.best_iteration), b.predict(Fn, num_iteration=b.best_iteration)
        P[name] = (pv[ib], pn)
        res["models"][name] = {"valB": met(pv[ib], yva[ib]), "nhamcs": met(pn, yn)}
        print(name, {k: {a: round(c, 3) for a, c in v_.items()} for k, v_ in res["models"][name].items()}, f"({time.time()-t0:.0f}s)", flush=True)

    sc = lambda p: p[:, 0] + p[:, 1]
    critn, critv = yn <= 1, yva[ib] <= 1
    # de-identified scores for the ALC-FS analysis (scores, binary labels, cluster ids only)
    np.savez_compressed(OUT / "nhamcs_scores.npz", crit_n=critn, cluster=cl, crit_v=critv,
                        **{f"{k[0]}_n": sc(P[k][1]) for k in P}, **{f"{k[0]}_v": sc(P[k][0]) for k in P})
    if os.environ.get("SAVE_ONLY"):
        return
    # cluster-bootstrap CIs for key metrics + paired C - A
    def wmet(Pn, w_):
        return met(Pn, yn, w_)
    boots = {k: [] for k in P}
    paired = []
    for _ in range(300):
        wcl = np.bincount(rng.integers(0, G, G), minlength=G)[cl].astype(float)
        mm = {k: wmet(P[k][1], wcl) for k in P}
        paired.append({m_: mm["C_vitals+tfidf+retrieval"][m_] - mm["A_vitals+tfidf"][m_] for m_ in ("auroc",)})
        for k in P:
            boots[k].append(mm[k]["auroc"])
    for k in P:
        res["models"][k]["nhamcs_auroc_ci"] = [float(np.percentile(boots[k], 2.5)), float(np.percentile(boots[k], 97.5))]
    pa = np.array([p["auroc"] for p in paired])
    res["paired_auroc_C_minus_A"] = {"point": res["models"]["C_vitals+tfidf+retrieval"]["nhamcs"]["auroc"] - res["models"]["A_vitals+tfidf"]["nhamcs"]["auroc"],
                                      "lo": float(np.percentile(pa, 2.5)), "hi": float(np.percentile(pa, 97.5))}

    # zero-shot threshold calibrated on MIMIC VAL-B, applied to NHAMCS
    res["zero_shot"] = {}
    for k in ("A_vitals+tfidf", "C_vitals+tfidf+retrieval"):
        for a in ALPHAS:
            lam = lam_for(sc(P[k][0])[critv], a)
            s = sc(P[k][1])
            flag = s >= lam
            bs = []
            for _ in range(300):
                wcl = np.bincount(rng.integers(0, G, G), minlength=G)[cl].astype(float)
                bs.append(((wcl * critn * (s < lam)).sum() / (wcl * critn).sum(), (wcl * flag).sum() / wcl.sum(), (wcl * critn * flag).sum() / (wcl * flag).sum()))
            bs = np.array(bs)
            pt = ((s[critn] < lam).mean(), flag.mean(), critn[flag].mean())
            res["zero_shot"][f"{k}@{a}"] = {"lam": lam, **{n: {"point": float(p_), "lo": float(np.percentile(bs[:, i], 2.5)), "hi": float(np.percentile(bs[:, i], 97.5))}
                                                           for i, (n, p_) in enumerate(zip(("miss", "flag", "ppv"), pt))}}
            print("zero-shot", k, a, {n: round(v_["point"], 3) for n, v_ in res["zero_shot"][f"{k}@{a}"].items() if n != "lam"}, flush=True)

    # naive vs CRC by local calibration size (model C), cluster-grouped draws
    def draw(n):
        perm = rng.permutation(G)
        k = int(np.searchsorted(np.cumsum(counts_cl[perm]), n)) + 1
        inc = np.zeros(G, bool)
        inc[perm[:k]] = True
        return inc[cl]

    res["naive_vs_crc"] = []
    s = sc(P["C_vitals+tfidf+retrieval"][1])
    for a in ALPHAS[:1]:
        for n in (50, 100, 250, 500, 1000, 2500):
            acc = {"naive": [], "crc": []}
            for _ in range(300):
                cal = draw(n)
                scores = s[cal & critn]
                if len(scores) < 2:
                    continue
                for rule in acc:
                    lam = lam_for(scores, a, correct=(rule == "crc"))
                    acc[rule].append(((s[~cal & critn] < lam).mean(), (s[~cal] >= lam).mean()))
            row = {"alpha": a, "n_cal": n}
            for rule, v_ in acc.items():
                v_ = np.array(v_)
                row[rule] = {"mean_miss": float(v_[:, 0].mean()), "frac_above": float((v_[:, 0] > a).mean()), "mean_flag": float(v_[:, 1].mean())}
            res["naive_vs_crc"].append(row)

    # matched-miss baselines at 1000 local visits
    res["matched"] = {}
    base = {"random": rng.random(len(yn))}
    for k in P:
        base[k] = sc(P[k][1])
    for name, sn in base.items():
        res["matched"][name] = {"auroc": float(roc_auc_score(critn, sn))}
        for a in ALPHAS:
            accs = []
            for _ in range(100):
                cal = draw(1000)
                lam = lam_for(sn[cal & critn], a)
                fl = sn[~cal] >= lam
                accs.append(((sn[~cal & critn] < lam).mean(), fl.mean(), critn[~cal][fl].mean() if fl.any() else np.nan))
            v_ = np.array(accs)
            res["matched"][name][str(a)] = {"miss": float(v_[:, 0].mean()), "flag": float(v_[:, 1].mean()), "ppv": float(np.nanmean(v_[:, 2]))}
    res["diag"] = {"crit_share_mimic_valB": float(critv.mean()), "exact_complaint_seen_in_train": float(np.isin(s_n, u_tr).mean()),
                   "n_unique_complaints": int(len(pd.unique(s_n)))}
    (OUT / "nhamcs_shift.json").write_text(json.dumps(res, indent=1))
    print("wrote nhamcs_shift.json", f"({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
