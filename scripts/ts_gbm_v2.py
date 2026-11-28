"""Tuned tabular+text GBM (v2): vitals + prior-visit history + TF-IDF, 3-seed bag, more rounds, lower LR.

Writes val probabilities (val-B used for dev reporting) and aggregate metrics. TEST is scored only with --final (once).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from triagesafe import data as D  # noqa: E402
from triagesafe.metrics import logit_adjust, triage_metrics  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ts_history_probe import add_history  # noqa: E402

OUT = D.ROOT / "results" / "triagesafe"


def build(df, tf, fit=False):
    X = pd.concat([D.tabular(df), add_history(df)], axis=1)
    T = tf.fit_transform(df.chiefcomplaint) if fit else tf.transform(df.chiefcomplaint)
    return sparse.hstack([sparse.csr_matrix(X.to_numpy(dtype=np.float32)), T], format="csr")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args()
    import lightgbm as lgb

    tr, va, te = D.load_split("train"), D.load_split("val"), D.load_split("test")
    ytr, yva, yte = D.labels(tr), D.labels(va), D.labels(te)
    prior = D.class_prior(ytr)
    ia, ib = D.grouped_halves(va, seed=0)
    tf = TfidfVectorizer(ngram_range=(1, 2), min_df=30, max_features=1500, token_pattern=r"[a-z0-9/]+", sublinear_tf=True)
    Ftr, Fva = build(tr, tf, True), build(va, tf)
    Fte = build(te, tf) if a.final else None
    w = (1.0 / np.sqrt(prior))[ytr]
    pva, pte, iters = 0, 0, []
    for s in range(a.seeds):
        params = dict(objective="multiclass", num_class=5, learning_rate=0.05, num_leaves=127, min_data_in_leaf=60,
                      feature_fraction=0.6, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0, n_jobs=12, verbose=-1,
                      seed=42 + s)
        dtr = lgb.Dataset(Ftr, ytr, weight=w / w.mean())
        dva = lgb.Dataset(Fva[ia], yva[ia], reference=dtr)
        t0 = time.time()
        bst = lgb.train(params, dtr, 1500, valid_sets=[dva], callbacks=[lgb.early_stopping(50, verbose=False)])
        iters.append(int(bst.best_iteration))
        pva = pva + bst.predict(Fva, num_iteration=bst.best_iteration) / a.seeds
        if a.final:
            pte = pte + bst.predict(Fte, num_iteration=bst.best_iteration) / a.seeds
        print(f"seed {s}: iters={bst.best_iteration} ({time.time()-t0:.0f}s)", flush=True)
    np.save(OUT / "probs_gbm_v2_val.npy", pva.astype(np.float32))
    res = {"iters": iters}
    m = triage_metrics(yva[ib], pva[ib].argmax(1), pva[ib])
    res["valB"] = {k: m[k] for k in ("accuracy", "macro_f1", "balanced_accuracy", "qwk", "critical_under_triage_rate", "ece",
                                      "per_class_recall")}
    res["valB"]["critical_auroc"] = float(roc_auc_score(yva[ib] <= 1, pva[ib][:, 0] + pva[ib][:, 1]))
    if a.final:
        np.save(OUT / "probs_gbm_v2_test.npy", pte.astype(np.float32))
        mt = triage_metrics(yte, pte.argmax(1), pte)
        res["test"] = {k: mt[k] for k in ("accuracy", "macro_f1", "balanced_accuracy", "qwk", "critical_under_triage_rate", "ece",
                                           "per_class_recall")}
        res["test"]["critical_auroc"] = float(roc_auc_score(yte <= 1, pte[:, 0] + pte[:, 1]))
    (OUT / ("gbm_v2_final.json" if a.final else "gbm_v2_dev.json")).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res["valB"].items()}))


if __name__ == "__main__":
    main()
