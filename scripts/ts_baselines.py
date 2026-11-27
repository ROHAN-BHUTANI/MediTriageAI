"""Full-data CPU baselines on frozen MIMIC-IV-ED splits (no GPU needed).

Protocol
--------
* train.parquet  -> model fitting only
* val.parquet    -> split patient-grouped into VAL-A (early stopping, tau tuning) and
                    VAL-B (conformal calibration / development evaluation)
* test.parquet   -> SEALED. Probabilities are saved, but metrics are computed only
                    when --final is passed (run once, after all choices are frozen).

Outputs: results/triagesafe/{probs_*.npy (gitignored), baselines_*.json (tracked, aggregate only)}
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from triagesafe import data as D  # noqa: E402
from triagesafe.metrics import logit_adjust, triage_metrics  # noqa: E402

OUT = D.ROOT / "results" / "triagesafe"
OUT.mkdir(parents=True, exist_ok=True)


def tune_tau(p, y, prior):
    best = (-1, 0.0)
    for tau in np.arange(0.0, 1.51, 0.1):
        pred = logit_adjust(p, prior, tau).argmax(1)
        f = triage_metrics(y, pred)["macro_f1"]
        if f > best[0]:
            best = (f, float(tau))
    return best[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", action="store_true", help="also compute TEST metrics (use once)")
    ap.add_argument("--rounds", type=int, default=300)
    ap.add_argument("--quick", action="store_true", help="subsample train to 30k for smoke test")
    args = ap.parse_args()

    import lightgbm as lgb

    tr, va, te = D.load_split("train"), D.load_split("val"), D.load_split("test")
    if args.quick:
        tr = tr.sample(30000, random_state=0).reset_index(drop=True)
    ytr, yva, yte = D.labels(tr), D.labels(va), D.labels(te)
    prior = D.class_prior(ytr)
    ia, ib = D.grouped_halves(va, seed=0)
    np.save(OUT / "val_a_idx.npy", ia)
    np.save(OUT / "val_b_idx.npy", ib)
    print(f"train={len(tr)} val={len(va)} (A={len(ia)}, B={len(ib)}) test={len(te)} [sealed]")

    Xtr_t, Xva_t, Xte_t = D.tabular(tr), D.tabular(va), D.tabular(te)
    tf = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=5, max_features=30000,
                         token_pattern=r"[a-z0-9/]+", sublinear_tf=True)
    Ttr = tf.fit_transform(tr.chiefcomplaint)
    Tva, Tte = tf.transform(va.chiefcomplaint), tf.transform(te.chiefcomplaint)

    results, all_probs = {}, {}

    def record(name, pva, pte):
        np.save(OUT / f"probs_{name}_val.npy", pva.astype(np.float32))
        np.save(OUT / f"probs_{name}_test.npy", pte.astype(np.float32))
        tau = tune_tau(pva[ia], yva[ia], prior)
        entry = {"tau_logit_adjust": tau}
        for tag, pv, pt in (("argmax", pva, pte),
                            ("logit_adjusted", logit_adjust(pva, prior, tau), logit_adjust(pte, prior, tau))):
            entry[f"valB_{tag}"] = triage_metrics(yva[ib], pv[ib].argmax(1), pv[ib])
            if args.final:
                entry[f"test_{tag}"] = triage_metrics(yte, pt.argmax(1), pt)
        results[name] = entry
        all_probs[name] = pva
        m = entry["valB_logit_adjusted"]
        print(f"[{name}] valB argmax macroF1={entry['valB_argmax']['macro_f1']:.4f} | "
              f"LA(tau={tau:.1f}) macroF1={m['macro_f1']:.4f} bAcc={m['balanced_accuracy']:.4f} "
              f"acc={m['accuracy']:.4f} critUnder={m['critical_under_triage_rate']:.3f}")

    # 0) majority class
    pm = np.tile(prior, (len(va), 1)); record("majority", pm, np.tile(prior, (len(te), 1)))

    # 1) text-only multinomial LR on TF-IDF
    t0 = time.time()
    lr = LogisticRegression(max_iter=300, C=4.0, n_jobs=-1)
    lr.fit(Ttr, ytr)
    record("text_tfidf_lr", lr.predict_proba(Tva), lr.predict_proba(Tte))
    print(f"   ({time.time()-t0:.0f}s)")

    # 2) vitals-only LightGBM
    def fit_lgb(Xtr, Xva_a, Xva, Xte, name, **kw):
        t0 = time.time()
        params = dict(objective="multiclass", num_class=5, learning_rate=0.08, num_leaves=63,
                      min_data_in_leaf=40, feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1,
                      lambda_l2=1.0, n_jobs=12, verbose=-1, seed=42, **kw)
        dtr = lgb.Dataset(Xtr, ytr)
        dva = lgb.Dataset(Xva_a, yva[ia], reference=dtr)
        bst = lgb.train(params, dtr, args.rounds, valid_sets=[dva],
                        callbacks=[lgb.early_stopping(30, verbose=False)])
        print(f"   {name}: best_iter={bst.best_iteration} ({time.time()-t0:.0f}s)")
        record(name, bst.predict(Xva, num_iteration=bst.best_iteration),
               bst.predict(Xte, num_iteration=bst.best_iteration))
        return bst

    fit_lgb(Xtr_t, Xva_t.iloc[ia], Xva_t, Xte_t, "vitals_lgbm")

    # 3) fusion: vitals + TF-IDF sparse
    def fuse(Xt, T):
        return sparse.hstack([sparse.csr_matrix(Xt.to_numpy(dtype=np.float32)), T], format="csr")

    # compact vocabulary for tree models (keeps LightGBM tractable on 292k rows)
    tf_small = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=30, max_features=1500,
                               token_pattern=r"[a-z0-9/]+", sublinear_tf=True)
    Str = tf_small.fit_transform(tr.chiefcomplaint)
    Ftr = fuse(Xtr_t, Str)
    Fva = fuse(Xva_t, tf_small.transform(va.chiefcomplaint))
    Fte = fuse(Xte_t, tf_small.transform(te.chiefcomplaint))
    fit_lgb(Ftr, Fva[ia], Fva, Fte, "fusion_lgbm")

    # 4) fusion with sqrt-inverse-frequency sample weights (imbalance variant)
    w = (1.0 / np.sqrt(prior))[ytr]
    t0 = time.time()
    params = dict(objective="multiclass", num_class=5, learning_rate=0.08, num_leaves=63,
                  min_data_in_leaf=40, feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1,
                  lambda_l2=1.0, n_jobs=12, verbose=-1, seed=42)
    dtr = lgb.Dataset(Ftr, ytr, weight=w / w.mean())
    dva = lgb.Dataset(Fva[ia], yva[ia], reference=dtr)
    bst = lgb.train(params, dtr, args.rounds, valid_sets=[dva], callbacks=[lgb.early_stopping(30, verbose=False)])
    print(f"   fusion_lgbm_sqrtw: best_iter={bst.best_iteration} ({time.time()-t0:.0f}s)")
    record("fusion_lgbm_sqrtw", bst.predict(Fva, num_iteration=bst.best_iteration),
           bst.predict(Fte, num_iteration=bst.best_iteration))

    suffix = "final" if args.final else "dev"
    if args.quick:
        suffix += "_quick"
    out = OUT / f"baselines_{suffix}.json"
    out.write_text(json.dumps({"prior": prior.tolist(), "results": results}, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
