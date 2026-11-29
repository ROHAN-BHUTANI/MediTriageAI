"""External validation + hospital-shift study: train on MIMIC-IV-ED (Beth Israel), test on MC-MED (Stanford).

Common features only (no pain score in MC-MED): 6 vitals, arrival mode, gender, chief-complaint TF-IDF.
1. Discrimination/accuracy of the MIMIC-trained model on MC-MED.
2. Does a CRC threshold calibrated on MIMIC keep the critical-miss target at MC-MED?
3. Label-efficient recalibration: calibrate on n local MC-MED labels (patient-grouped), test on the rest.
Reads data/mc_med/visits.csv (credentialed, local only). Writes aggregate numbers only.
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
from triagesafe import crc  # noqa: E402
from triagesafe import data as D  # noqa: E402
from triagesafe.metrics import triage_metrics  # noqa: E402

OUT = D.ROOT / "results" / "triagesafe"
V6 = ["temperature", "heartrate", "resprate", "o2sat", "sbp", "dbp"]
LIM = {"temperature": (80, 115), "heartrate": (10, 300), "resprate": (2, 80), "o2sat": (30, 100), "sbp": (30, 300), "dbp": (10, 200)}
ESI = {"1-Resuscitation": 0, "2-Emergent": 1, "3-Urgent": 2, "4-Semi-Urgent": 3, "5-Non-Urgent": 4}
ALPHAS = [0.05, 0.10]
SIZES = [100, 250, 500, 1000, 2500, 5000]


def feats(df, transport, gender):
    X = df[V6].astype(float).copy()
    for c, (lo, hi) in LIM.items():
        X.loc[(X[c] < lo) | (X[c] > hi), c] = np.nan
    X["transport"] = pd.Categorical(transport, categories=D.TRANSPORT).codes
    X["gender"] = pd.Categorical(gender, categories=D.GENDER).codes
    X["n_missing_vitals"] = X[V6].isna().sum(axis=1)
    return X


def load_mimic(name):
    df = D.load_split(name)
    return feats(df, df["arrival_transport"].fillna("UNKNOWN"), df["gender"].fillna("F")), df.chiefcomplaint, D.labels(df), df


def load_mcmed():
    d = pd.read_csv(D.ROOT / "data" / "mc_med" / "visits.csv", low_memory=False)
    d = d[d.Triage_acuity.isin(ESI)].copy()
    d["temperature"] = d.Triage_Temp * 9 / 5 + 32  # MC-MED is Celsius, MIMIC Fahrenheit
    d = d.rename(columns={"Triage_HR": "heartrate", "Triage_RR": "resprate", "Triage_SpO2": "o2sat", "Triage_SBP": "sbp", "Triage_DBP": "dbp"})
    tr = d.Means_of_arrival.map({"Self": "WALK IN", "EMS": "AMBULANCE"}).fillna("OTHER")
    g = d.Gender.where(d.Gender.isin(D.GENDER), "F")
    return feats(d, tr, g), d.CC.fillna("").astype(str), d.Triage_acuity.map(ESI).to_numpy(), d.MRN.to_numpy()


def pooled_crc(P, y, alpha):
    """Largest lam such that the finite-sample-corrected miss rate on critical (S1+S2) calibration cases <= alpha."""
    m = y <= 1
    n = int(m.sum())
    for lam in crc.LAM_GRID:
        miss = (crc.ordinal_quantile(P[m], lam) > 1).mean()
        if n / (n + 1) * miss + 1.0 / (n + 1) <= alpha:
            return float(lam)
    return float(crc.LAM_GRID[-1])


def op(P, y, lam):
    pred = crc.ordinal_quantile(P, lam)
    crit = y <= 1
    return float((pred[crit] > 1).mean()), float((pred <= 1).mean())


def main():
    import lightgbm as lgb

    t0 = time.time()
    Xtr, Ctr, ytr, _ = load_mimic("train")
    Xva, Cva, yva, dva_ = load_mimic("val")
    Xm, Cm, ym, gm = load_mcmed()
    ia, ib = D.grouped_halves(dva_, seed=0)
    prior = D.class_prior(ytr)
    tf = TfidfVectorizer(ngram_range=(1, 2), min_df=30, max_features=1500, token_pattern=r"[a-z0-9/]+", sublinear_tf=True)
    mk = lambda X, T: sparse.hstack([sparse.csr_matrix(X.to_numpy(dtype=np.float32)), T], format="csr")
    Ftr, Fva, Fm = mk(Xtr, tf.fit_transform(Ctr)), mk(Xva, tf.transform(Cva)), mk(Xm, tf.transform(Cm))
    w = (1.0 / np.sqrt(prior))[ytr]
    params = dict(objective="multiclass", num_class=5, learning_rate=0.05, num_leaves=127, min_data_in_leaf=60, feature_fraction=0.6,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0, n_jobs=12, verbose=-1, seed=42)
    dtr = lgb.Dataset(Ftr, ytr, weight=w / w.mean())
    bst = lgb.train(params, dtr, 1500, valid_sets=[lgb.Dataset(Fva[ia], yva[ia], reference=dtr)],
                    callbacks=[lgb.early_stopping(50, verbose=False)])
    Pva, Pm = bst.predict(Fva, num_iteration=bst.best_iteration), bst.predict(Fm, num_iteration=bst.best_iteration)
    print(f"trained iters={bst.best_iteration} ({time.time()-t0:.0f}s)", flush=True)
    # de-identified arrays for bootstrap CIs (patient ids replaced by integer codes; gitignored)
    np.savez_compressed(D.ROOT / "data" / "mc_med" / "shift_probs.npz", Pm=Pm.astype(np.float32), ym=ym,
                        gm=np.unique(gm, return_inverse=True)[1], Pb=Pva[ib].astype(np.float32), yb=yva[ib],
                        gb=np.unique(dva_.subject_id.to_numpy()[ib], return_inverse=True)[1])
    res = {"n_mcmed": int(len(ym)), "n_patients_mcmed": int(len(np.unique(gm))), "features": V6 + ["transport", "gender", "cc_tfidf"],
           "mimic_class_dist": np.bincount(yva[ib], minlength=5).tolist(), "mcmed_class_dist": np.bincount(ym, minlength=5).tolist(),
           "best_iter": int(bst.best_iteration)}

    for tag, (P, y) in {"mimic_valB": (Pva[ib], yva[ib]), "mcmed": (Pm, ym)}.items():
        m = triage_metrics(y, P.argmax(1), P)
        res[tag] = {k: m[k] for k in ("accuracy", "macro_f1", "balanced_accuracy", "qwk", "critical_under_triage_rate", "ece", "per_class_recall")}
        res[tag]["critical_auroc"] = float(roc_auc_score(y <= 1, P[:, 0] + P[:, 1]))
        print(tag, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in res[tag].items() if k != "per_class_recall"}, flush=True)

    # (2) source-calibrated threshold applied at the new hospital
    res["shift"] = []
    for a in ALPHAS:
        lam = pooled_crc(Pva[ib], yva[ib], a)
        ms, fs = op(Pva[ib], yva[ib], lam)
        mm, fm = op(Pm, ym, lam)
        res["shift"].append({"alpha": a, "lam": lam, "mimic_valB_miss": ms, "mimic_flag": fs, "mcmed_miss": mm, "mcmed_flag": fm})
        print(f"alpha={a}: lam={lam:.3f} | MIMIC miss={ms:.3f} flag={fs:.3f} | MC-MED miss={mm:.3f} flag={fm:.3f}", flush=True)

    # (3) label-efficient recalibration at the new hospital (patient-grouped, repeated)
    rng = np.random.default_rng(0)
    pats = np.unique(gm)
    res["recal"] = []
    for a in ALPHAS:
        for n in SIZES:
            miss, flag, ncrit = [], [], []
            for _ in range(200):
                rng.shuffle(pats)
                order = {p: i for i, p in enumerate(pats)}
                rank = np.fromiter((order[g] for g in gm), int, count=len(gm))
                idx = np.argsort(rank, kind="stable")
                cal = idx[:n]
                cal_set = set(gm[cal].tolist())
                te = np.where(~np.isin(gm, list(cal_set)))[0]
                lam = pooled_crc(Pm[cal], ym[cal], a)
                mi, fl = op(Pm[te], ym[te], lam)
                miss.append(mi), flag.append(fl), ncrit.append(int((ym[cal] <= 1).sum()))
            miss = np.array(miss)
            r = {"alpha": a, "n_cal": n, "mean_n_crit": float(np.mean(ncrit)), "mean_miss": float(miss.mean()), "p95_miss": float(np.percentile(miss, 95)),
                 "frac_reps_above_alpha": float((miss > a).mean()), "mean_flag": float(np.mean(flag))}
            res["recal"].append(r)
            print(r, flush=True)
    (OUT / "mcmed_shift.json").write_text(json.dumps(res, indent=1))
    print("wrote mcmed_shift.json", f"({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
