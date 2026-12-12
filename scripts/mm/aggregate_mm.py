"""Aggregate MC-MED runs: mean/sd over seeds, patient-grouped bootstrap CIs and paired differences. Aggregates only."""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mm_lib import DATA, ROOT, NS, NU  # noqa: E402

RUNS = ROOT / "results" / "mm" / "runs"
B = 1000
ORDER = ["text_mt", "struct_mt", "concat_mt", "concat_st_urg", "concat_st_spec", "gated_plain_mt", "gated_ind_mt",
         "gated_aug_noind_mt", "concat_ind_aug_mt", "proposed_mt", "proposed_st_urg", "proposed_st_spec", "lgbm_concat",
         "lgbm_struct"]


def wcm(y, p, w, k):
    return np.bincount(y * k + p, weights=w, minlength=k * k).reshape(k, k)


def mf1(cm):
    tp = np.diag(cm)
    d = cm.sum(0) + cm.sum(1)
    sup = cm.sum(1)
    f = np.where(d > 0, 2 * tp / np.maximum(d, 1e-12), 0.0)
    return float(f[sup > 0].mean())


def main():
    z = np.load(DATA / "data.npz")
    te = z["split"] == 2
    mrn, yu, ys = z["mrn"][te], z["urg"][te], z["spec"][te]
    lab = ys >= 0
    _, pid = np.unique(mrn, return_inverse=True)
    npat = pid.max() + 1
    rng = np.random.default_rng(20261210)
    cnt = rng.multinomial(npat, np.ones(npat) / npat, size=B)  # patient resample multiplicities (B, npat)
    names = [n for n in ORDER if list(RUNS.glob(f"{n}_s*_test_probs.npz"))]
    stats, boot = {}, {}
    for n in names:
        seeds = sorted(int(f.stem.split("_s")[-1].split("_")[0]) for f in RUNS.glob(f"{n}_s*_test_probs.npz"))
        P = [np.load(RUNS / f"{n}_s{s}_test_probs.npz") for s in seeds]
        js = [json.load(open(RUNS / f"{n}_s{s}.json")) for s in seeds]
        bu = np.zeros((len(seeds), B, 3))
        bs = np.zeros((len(seeds), B))
        for i, p in enumerate(P):
            pu = p["urg"].argmax(1)
            ps = p["spec"].argmax(1)
            for b in range(B):
                w = cnt[b][pid].astype(float)
                cm = wcm(yu, pu, w, NU)
                bu[i, b] = [mf1(cm), cm[3, 3] / max(cm[3].sum(), 1e-12), cm[2:, :2].sum() / max(cm[2:].sum(), 1e-12)]
                bs[i, b] = mf1(wcm(ys[lab], ps, w[lab], NS))
        boot[n] = {"urg_macro_f1": bu[:, :, 0].mean(0), "critical_recall": bu[:, :, 1].mean(0),
                   "under_triage": bu[:, :, 2].mean(0), "spec_macro_f1": bs.mean(0)}
        row = {"n_seeds": len(seeds)}
        for key, getter in [("urg_macro_f1", lambda j: j["urgency"]["macro_f1"]), ("urg_acc", lambda j: j["urgency"]["acc"]),
                            ("urg_weighted_f1", lambda j: j["urgency"]["weighted_f1"]), ("urg_ece", lambda j: j["urgency"]["ece"]),
                            ("urg_ece_ts", lambda j: j["urgency"]["ece_temp_scaled"]),
                            ("critical_recall", lambda j: j["urgency"]["critical_recall"]),
                            ("under_triage", lambda j: j["urgency"]["under_triage_rate"]),
                            ("highcrit_auroc", lambda j: j["urgency"]["highcrit_auroc"]),
                            ("highcrit_auprc", lambda j: j["urgency"]["highcrit_auprc"]),
                            ("urg_auroc_macro", lambda j: j["urgency"].get("auroc_macro_ovr", np.nan)),
                            ("spec_macro_f1", lambda j: j["specialist"]["macro_f1"]), ("spec_acc", lambda j: j["specialist"]["acc"]),
                            ("spec_weighted_f1", lambda j: j["specialist"]["weighted_f1"]),
                            ("spec_ece", lambda j: j["specialist"]["ece"]),
                            ("spec_ece_ts", lambda j: j["specialist"]["ece_temp_scaled"]),
                            ("spec_auroc_macro", lambda j: j["specialist"].get("auroc_macro_ovr", np.nan)),
                            ("ms_per_1000", lambda j: j["inference_ms_per_1000"]),
                            ("esc80_under_triage", lambda j: j["escalation"]["cov80"]["under_triage_with_escalation"]),
                            ("esc80_acc_kept", lambda j: j["escalation"]["cov80"]["acc_kept"])]:
            v = np.array([getter(j) for j in js], float)
            row[key] = [float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0]
        rob = defaultdict(list)
        for j in js:
            for cn, d in j["robustness"].items():
                for m, v in d.items():
                    rob[f"{cn}.{m}"].append(v)
        row["robustness"] = {k: float(np.mean(v)) for k, v in rob.items()}
        for k in boot[n]:
            lo, hi = np.percentile(boot[n][k], [2.5, 97.5])
            row[f"boot_{k}"] = [float(boot[n][k].mean()), float(lo), float(hi)]
        stats[n] = row

    diffs = {}
    for a, b in [("proposed_mt", "concat_mt"), ("proposed_mt", "concat_ind_aug_mt"), ("proposed_mt", "gated_plain_mt"),
                 ("proposed_mt", "text_mt"), ("concat_mt", "text_mt"), ("concat_mt", "struct_mt"),
                 ("proposed_mt", "proposed_st_urg"), ("proposed_mt", "proposed_st_spec"), ("concat_mt", "concat_st_urg"),
                 ("concat_mt", "concat_st_spec"), ("proposed_mt", "gated_ind_mt"), ("proposed_mt", "gated_aug_noind_mt"),
                 ("proposed_mt", "lgbm_concat")]:
        if a in boot and b in boot:
            d = {}
            for k in boot[a]:
                x = boot[a][k] - boot[b][k]
                d[k] = [float(x.mean()), float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
            diffs[f"{a} - {b}"] = d
    out = {"bootstrap": f"{B} patient-grouped resamples of the test set, metric averaged over seeds", "models": stats,
           "paired_differences": diffs}
    (ROOT / "results" / "mm" / "summary.json").write_text(json.dumps(out, indent=1))
    print("models:", list(stats))


if __name__ == "__main__":
    main()
