"""Label-quality and baseline audit for the Hinglish triage datasets (read-only on data).

Writes reports/final_delivery/label_audit_results.json. Fixed seed 42. No model training beyond
TF-IDF + logistic regression baselines.
"""
import json, re
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score, confusion_matrix

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "final_delivery" / "label_audit_results.json"


def metrics(y, p, labels):
    return {
        "accuracy": round(float(accuracy_score(y, p)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y, p)), 4),
        "macro_f1": round(float(f1_score(y, p, labels=labels, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y, p, labels=labels, average="weighted", zero_division=0)), 4),
        "per_class_recall": {str(l): round(float(r), 4) for l, r in zip(labels, recall_score(y, p, labels=labels, average=None, zero_division=0))},
        "confusion_matrix": confusion_matrix(y, p, labels=labels).tolist(),
    }


def baselines(tr, te, col, labels):
    ytr, yte = tr[col].values, te[col].values
    maj = pd.Series(ytr).mode()[0]
    out = {"majority_class": str(maj), "majority": metrics(yte, np.full(len(yte), maj), labels)}
    rng = np.random.default_rng(SEED)
    pri = pd.Series(ytr).value_counts(normalize=True)
    out["stratified_random"] = metrics(yte, rng.choice(pri.index.values, size=len(yte), p=pri.values), labels)
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=100000, sublinear_tf=True)
    Xtr, Xte = vec.fit_transform(tr["text"]), vec.transform(te["text"])
    clf = LogisticRegression(max_iter=300, C=5.0, class_weight=None, random_state=SEED).fit(Xtr, ytr)
    out["tfidf_logreg"] = metrics(yte, clf.predict(Xte), labels)
    clf2 = LogisticRegression(max_iter=300, C=5.0, class_weight="balanced", random_state=SEED).fit(Xtr, ytr)
    out["tfidf_logreg_balanced"] = metrics(yte, clf2.predict(Xte), labels)
    return out


res = {}
d = pd.read_csv(ROOT / "data/processed/improved/dataset_improved.csv")
tr, va, te = (d[d.split == s] for s in ("train", "val", "test"))
dep_labels = sorted(d.department_code.unique()); sev_labels = sorted(d.severity_heuristic.unique())
res["improved"] = {
    "rows": len(d), "split_sizes": d.split.value_counts().to_dict(),
    "department_counts": d.department_code.value_counts().to_dict(),
    "severity_counts": d.severity_heuristic.value_counts().to_dict(),
    "severity_label_source": d.severity_label_source.value_counts().to_dict(),
    "severity_confidence": d.severity_confidence.value_counts().to_dict(),
    "language_counts": d.language.value_counts().to_dict(),
    "seed_overlap_train_val": len(set(tr.seed_id) & set(va.seed_id)),
    "seed_overlap_train_test": len(set(tr.seed_id) & set(te.seed_id)),
    "exact_text_duplicates": int(d.text.duplicated().sum()),
    "text_overlap_train_val": len(set(tr.text) & set(va.text)),
    "department_by_split_majority": {s: round(float(g.department_code.value_counts(normalize=True).iloc[0]), 4) for s, g in d.groupby("split")},
    "severity_by_split_majority": {s: round(float(g.severity_heuristic.value_counts(normalize=True).iloc[0]), 4) for s, g in d.groupby("split")},
    "department_baselines_val": baselines(tr, va, "department_code", dep_labels),
    "severity_baselines_val": baselines(tr, va, "severity_heuristic", sev_labels),
}
# how "Hinglish" text is built: fraction of perturbed rows whose text still contains the English clinical note
p = d[d.is_perturbed]
res["improved"]["perturbed_sample_texts"] = [t[:220] for t in p.text.sample(4, random_state=SEED)]
res["improved"]["median_chars"] = {"en": int(d[~d.is_perturbed].text.str.len().median()), "hinglish": int(p.text.str.len().median())}

c = pd.read_csv(ROOT / "data/clinical_triage_hinglish.csv")
res["clinical_triage_hinglish"] = {
    "rows": len(c), "patients": int(c.patient_id.nunique()),
    "specialist_counts": c.specialist_label.value_counts().sort_index().to_dict(),
    "severity_counts": c.severity_label.value_counts().sort_index().to_dict(),
    "exact_text_duplicates": int(c.text.duplicated().sum()),
}
pids = np.array(sorted(c.patient_id.unique())); rng = np.random.default_rng(SEED); rng.shuffle(pids)
n = len(pids); ptr, pva = set(pids[: int(.8 * n)]), set(pids[int(.8 * n): int(.9 * n)])
ctr, cva = c[c.patient_id.isin(ptr)], c[c.patient_id.isin(pva)]
res["clinical_triage_hinglish"]["note_split"] = "80/10/10 by patient_id, seed 42, computed here only for audit (not an official split)"
res["clinical_triage_hinglish"]["specialist_baselines_val"] = baselines(ctr, cva, "specialist_label", sorted(c.specialist_label.unique()))
res["clinical_triage_hinglish"]["severity_baselines_val"] = baselines(ctr, cva, "severity_label", sorted(c.severity_label.unique()))
OUT.write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
for k in ("improved", "clinical_triage_hinglish"):
    for t in ("department_baselines_val", "specialist_baselines_val", "severity_baselines_val"):
        if t in res[k]:
            print(k, t, {m: {x: v for x, v in r.items() if x in ("accuracy", "balanced_accuracy", "macro_f1")} for m, r in res[k][t].items() if isinstance(r, dict)})
