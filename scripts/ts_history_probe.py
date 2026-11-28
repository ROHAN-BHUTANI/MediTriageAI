"""Probe: do leakage-safe PRIOR-VISIT features improve ESI prediction? (CPU, LightGBM, aggregates only)

History features use ONLY the same patient's strictly earlier ED visits (ordered by triage time), which are known when
the current patient is triaged: n_prior_visits, days_since_last, prior mean/last/min ESI, prior critical fraction.
Splits are patient-disjoint, so history never crosses a split boundary. Also adds hour-of-day / weekday of arrival.

Compares, on identical data/seeds/early-stopping: baseline (vitals+text) vs +history. Test split is NOT touched.
"""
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

OUT = D.ROOT / "results" / "triagesafe"
HIST = ["n_prior", "days_since_last", "prior_mean_esi", "prior_last_esi", "prior_min_esi", "prior_crit_frac", "hour", "dow"]


def add_history(df: pd.DataFrame) -> pd.DataFrame:
    t = pd.to_datetime(df["intime"])
    work = pd.DataFrame({"s": df["subject_id"].to_numpy(), "t": t.to_numpy(), "y": D.labels(df), "i": np.arange(len(df))})
    work = work.sort_values(["s", "t", "i"])
    g = work.groupby("s", sort=False)
    work["n_prior"] = g.cumcount()
    work["days_since_last"] = g["t"].diff().dt.total_seconds() / 86400.0
    prev = g["y"].shift(1)
    work["prior_last_esi"] = prev
    work["prior_mean_esi"] = g["y"].transform(lambda s: s.shift(1).expanding().mean())
    work["prior_min_esi"] = g["y"].transform(lambda s: s.shift(1).expanding().min())
    crit = (work["y"] <= 1).astype(float).where(prev.notna())
    work["_c"] = (work["y"] <= 1).astype(float)
    work["prior_crit_frac"] = work.groupby("s", sort=False)["_c"].transform(lambda s: s.shift(1).expanding().mean())
    work["hour"] = pd.to_datetime(work["t"]).dt.hour
    work["dow"] = pd.to_datetime(work["t"]).dt.dayofweek
    work = work.sort_values("i")
    return work[HIST].reset_index(drop=True)


def main():
    import lightgbm as lgb

    tr, va = D.load_split("train"), D.load_split("val")
    ytr, yva = D.labels(tr), D.labels(va)
    prior = D.class_prior(ytr)
    ia, ib = D.grouped_halves(va, seed=0)
    Htr, Hva = add_history(tr), add_history(va)
    Xtr, Xva = D.tabular(tr), D.tabular(va)
    tf = TfidfVectorizer(ngram_range=(1, 2), min_df=30, max_features=1500, token_pattern=r"[a-z0-9/]+", sublinear_tf=True)
    Ttr, Tva = tf.fit_transform(tr.chiefcomplaint), tf.transform(va.chiefcomplaint)
    w = (1.0 / np.sqrt(prior))[ytr]
    res = {}
    for name, use_h in (("baseline_vitals_text", False), ("plus_history", True)):
        A = Xtr.copy(), Xva.copy()
        if use_h:
            A = pd.concat([Xtr, Htr], axis=1), pd.concat([Xva, Hva], axis=1)
        Ftr = sparse.hstack([sparse.csr_matrix(A[0].to_numpy(dtype=np.float32)), Ttr], format="csr")
        Fva = sparse.hstack([sparse.csr_matrix(A[1].to_numpy(dtype=np.float32)), Tva], format="csr")
        params = dict(objective="multiclass", num_class=5, learning_rate=0.08, num_leaves=63, min_data_in_leaf=40,
                      feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, n_jobs=12, verbose=-1, seed=42)
        dtr = lgb.Dataset(Ftr, ytr, weight=w / w.mean())
        dva = lgb.Dataset(Fva[ia], yva[ia], reference=dtr)
        t0 = time.time()
        bst = lgb.train(params, dtr, 400, valid_sets=[dva], callbacks=[lgb.early_stopping(30, verbose=False)])
        p = bst.predict(Fva, num_iteration=bst.best_iteration)
        m = triage_metrics(yva[ib], p[ib].argmax(1), p[ib])
        crit_auc = roc_auc_score(yva[ib] <= 1, p[ib][:, 0] + p[ib][:, 1])
        res[name] = {"best_iter": int(bst.best_iteration), "secs": round(time.time() - t0), "critical_auroc": float(crit_auc),
                     **{k: m[k] for k in ("accuracy", "macro_f1", "balanced_accuracy", "qwk", "critical_under_triage_rate", "ece")},
                     "per_class_recall": m["per_class_recall"]}
        if use_h:
            imp = dict(zip(list(A[0].columns) + [f"tf{i}" for i in range(Ttr.shape[1])], bst.feature_importance("gain")))
            res[name]["top_gain"] = sorted(((k, float(v)) for k, v in imp.items() if k in HIST), key=lambda x: -x[1])
            np.save(OUT / "probs_history_lgbm_val.npy", p.astype(np.float32))
        print(name, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res[name].items() if k != "top_gain"}))
    (OUT / "history_probe.json").write_text(json.dumps(res, indent=1))
    print("wrote history_probe.json")


if __name__ == "__main__":
    main()
