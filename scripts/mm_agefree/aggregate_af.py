"""Aggregate age-free results: per-seed metrics, means/sd, patient-grouped bootstrap CIs, comparisons A/B/C. Aggregates only."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from af_lib import OUTD  # noqa: E402
from mm_lib import DATA, ROOT, ece  # noqa: E402
from train_af import ARCHS, SEEDS  # noqa: E402

B = 1000
URG = ["Low", "Medium", "High", "Critical"]
LAB = {"text_mt": "Text only", "struct_mt": "Vitals/structured only", "concat_mt": "Concat fusion", "gated_plain_mt": "Gated (plain)",
       "gated_ind_mt": "Gated + indicators", "gated_aug_noind_mt": "Gated + augmentation", "concat_ind_aug_mt": "Concat + ind. + aug.",
       "proposed_mt": "Gated + ind. + aug."}


def cm_of(y, p, w=None):
    return np.bincount(y * 4 + p, weights=w, minlength=16).reshape(4, 4)


def met(cm):
    tp = np.diag(cm)
    sup, pred = cm.sum(1), cm.sum(0)
    f1 = np.where(sup + pred > 0, 2 * tp / np.maximum(sup + pred, 1e-12), 0.0)
    prec = tp / np.maximum(pred, 1e-12)
    rec = tp / np.maximum(sup, 1e-12)
    return {"macro_f1": float(f1[sup > 0].mean()), "weighted_f1": float((f1 * sup).sum() / sup.sum()),
            "crit_recall": float(rec[3]), "crit_precision": float(prec[3]),
            "under_triage": float(cm[2:, :2].sum() / cm[2:].sum()), "accuracy": float(tp.sum() / cm.sum()),
            "precision": prec.tolist(), "recall": rec.tolist(), "f1": f1.tolist()}


def full(P, y):
    cm = cm_of(y, P.argmax(1))
    m = met(cm)
    hi = y >= 2
    s = P[:, 2] + P[:, 3]
    m["auroc_highcrit"] = float(roc_auc_score(hi, s))
    m["auprc_highcrit"] = float(average_precision_score(hi, s))
    m["ece"] = ece(P, y)
    m["confusion"] = cm.tolist()
    return m


def meansd(vals):
    v = np.array(vals, float)
    return [float(v.mean()), float(v.std(ddof=1))]


def boot_metrics(y, cluster, preds, seed):
    """preds: dict key -> argmax array. Returns dict key -> dict metric -> (B,) array of cluster-bootstrap values."""
    _, pid = np.unique(cluster, return_inverse=True)
    n = pid.max() + 1
    rng = np.random.default_rng(seed)
    out = {k: {m: np.zeros(B) for m in ("macro_f1", "crit_recall", "crit_precision", "under_triage")} for k in preds}
    for b in range(B):
        w = rng.multinomial(n, np.ones(n) / n)[pid].astype(float)
        for k, p in preds.items():
            m = met(cm_of(y, p, w))
            for key in out[k]:
                out[k][key][b] = m[key]
    return out


def ci(a):
    return [float(a.mean()), float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


def main():
    z = np.load(DATA / "data.npz")
    te = z["split"] == 2
    ymc, mrn = z["urg"][te], z["mrn"][te]
    mc = np.load(OUTD / "mimic_cohort.npz")
    ymi, subj = mc["urg"], mc["subject"]
    res = {"mcmed_test": {"n_visits": int(te.sum()), "n_patients": int(len(set(mrn))), "prevalence": np.bincount(ymc, minlength=4).tolist()},
           "mimic": {"n_stays": int(len(ymi)), "n_patients": int(len(set(subj))), "prevalence": np.bincount(ymi, minlength=4).tolist()},
           "archs": {}}
    pr_orig, pr_af, pr_mi, P_af, P_mi, P_or = {}, {}, {}, {}, {}, {}
    for a in ARCHS:
        per = {"orig_mcmed": [], "af_mcmed": [], "af_mimic": []}
        for s in SEEDS:
            Po = np.load(ROOT / "results/mm/runs" / f"{a}_s{s}_test_probs.npz")["urg"]
            Pa = np.load(OUTD / "runs" / f"{a}_s{s}_mcmed_test_probs.npz")["urg"]
            Pm = np.load(OUTD / "mimic_probs" / f"{a}_s{s}.npz")["urg"]
            for tag, P, y in (("orig_mcmed", Po, ymc), ("af_mcmed", Pa, ymc), ("af_mimic", Pm, ymi)):
                r = full(P, y)
                r["seed"] = s
                per[tag].append(r)
            pr_orig[(a, s)], pr_af[(a, s)], pr_mi[(a, s)] = Po.argmax(1), Pa.argmax(1), Pm.argmax(1)
        res["archs"][a] = {"per_seed": per}
        for tag in per:
            rs = per[tag]
            res["archs"][a][tag] = {k: meansd([r[k] for r in rs]) for k in ("macro_f1", "weighted_f1", "crit_recall", "crit_precision",
                                                                        "under_triage", "accuracy", "auroc_highcrit", "auprc_highcrit", "ece")}
            res["archs"][a][tag]["per_class_f1"] = np.mean([r["f1"] for r in rs], 0).tolist()
            res["archs"][a][tag]["per_class_recall"] = np.mean([r["recall"] for r in rs], 0).tolist()
            res["archs"][a][tag]["per_class_precision"] = np.mean([r["precision"] for r in rs], 0).tolist()
            res["archs"][a][tag]["confusion_mean"] = np.mean([r["confusion"] for r in rs], 0).tolist()
        print("metrics", a, flush=True)

    # bootstrap (seed-averaged per architecture; clusters = patients)
    bm = boot_metrics(ymc, mrn, {**{("o", a, s): pr_orig[(a, s)] for a in ARCHS for s in SEEDS}, **{("f", a, s): pr_af[(a, s)] for a in ARCHS for s in SEEDS}}, 20261211)
    bi = boot_metrics(ymi, subj, {("f", a, s): pr_mi[(a, s)] for a in ARCHS for s in SEEDS}, 20261212)
    comp = {"A_orig_vs_agefree_mcmed": {}, "B_mcmed_vs_mimic": {}, "ci": {}}
    for a in ARCHS:
        avg = lambda d, tag, m: np.mean([d[(tag, a, s)][m] for s in SEEDS], 0)  # noqa: E731
        res["archs"][a]["boot_ci"] = {"orig_mcmed": {}, "af_mcmed": {}, "af_mimic": {}}
        comp["A_orig_vs_agefree_mcmed"][a], comp["B_mcmed_vs_mimic"][a] = {}, {}
        for m in ("macro_f1", "crit_recall", "crit_precision", "under_triage"):
            o, f, i = avg(bm, "o", m), avg(bm, "f", m), avg(bi, "f", m)
            res["archs"][a]["boot_ci"]["orig_mcmed"][m] = ci(o)
            res["archs"][a]["boot_ci"]["af_mcmed"][m] = ci(f)
            res["archs"][a]["boot_ci"]["af_mimic"][m] = ci(i)
            comp["A_orig_vs_agefree_mcmed"][a][m] = ci(f - o)       # paired: identical test visits and identical resamples
            comp["B_mcmed_vs_mimic"][a][m] = ci(i - f)              # independent cohorts: difference of independent bootstrap draws
    res["comparisons"] = comp
    (OUTD / "summary_agefree.json").write_text(json.dumps(res, indent=1))

    # dataset comparison aggregates
    vm = z["vit"]
    ds = {"vital_missing_share_mcmed_all": np.isnan(vm).mean(0).round(4).tolist(), "vital_missing_share_mimic": np.isnan(mc["vit"]).mean(0).round(4).tolist(),
          "vital_median_mcmed": np.nanmedian(vm, 0).round(1).tolist(), "vital_median_mimic": np.nanmedian(mc["vit"], 0).round(1).tolist(),
          "vital_iqr_mcmed": (np.nanpercentile(vm, 75, 0) - np.nanpercentile(vm, 25, 0)).round(1).tolist(),
          "vital_iqr_mimic": (np.nanpercentile(mc["vit"], 75, 0) - np.nanpercentile(mc["vit"], 25, 0)).round(1).tolist(),
          "male_share_mcmed": float(z["male"].mean()), "male_share_mimic": float(mc["other"][:, 0].mean()),
          "ems_share_mcmed": float((np.asarray(z["arr"])[:, 0]).mean()), "ems_share_mimic": float(mc["other"][:, 1].mean())}
    cc_m = pd.read_csv(ROOT / "data/mc_med/visits.csv", usecols=["Triage_acuity", "CC"])
    cc_m = cc_m[cc_m.Triage_acuity.notna() & cc_m.Triage_acuity.isin(["1-Resuscitation", "2-Emergent", "3-Urgent", "4-Semi-Urgent", "5-Non-Urgent"])]
    cm_s = cc_m.CC.fillna("").astype(str).str.lower().str.strip()
    tr_idx = np.where(z["split"] == 0)[0]
    mc_train_set = set(cm_s.to_numpy()[tr_idx])
    mi = pd.concat([pd.read_parquet(ROOT / "data/mimic_iv_ed/splits" / f"{s}.parquet", columns=["chiefcomplaint"]) for s in ("train", "val")])
    mi_s = mi.chiefcomplaint.fillna("").astype(str).str.lower().str.strip()
    ds["cc_unique_mcmed"] = int(cm_s.nunique())
    ds["cc_unique_mimic"] = int(mi_s.nunique())
    ds["cc_median_chars_mcmed"] = float(cm_s.str.len().median())
    ds["cc_median_chars_mimic"] = float(mi_s.str.len().median())
    ds["share_mimic_stays_with_exact_cc_seen_in_mcmed_train"] = float(mi_s.isin(mc_train_set).mean())
    ds["share_mcmed_test_visits_with_exact_cc_seen_in_mcmed_train"] = float(cm_s.iloc[np.where(z["split"] == 2)[0]].isin(mc_train_set).mean())
    res["dataset_comparison"] = ds
    (OUTD / "summary_agefree.json").write_text(json.dumps(res, indent=1))
    print("done")


if __name__ == "__main__":
    main()
