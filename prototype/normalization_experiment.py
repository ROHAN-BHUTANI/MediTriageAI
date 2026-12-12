"""Controlled comparison on ONE fixed protocol: ML-only vs ML+normalisation (vs AI workflow: not run).

ML system = TF-IDF(1-2gram)+LogReg(balanced) department classifier (the only classifier on this data that learns
anything; see reports/final_delivery/LABEL_QUALITY_AND_BASELINE_AUDIT.md). Data = dataset_improved.csv fixed split
(train/val), seed 42. Normalisation = deterministic spelling-variant -> canonical map (src/hinglish_perturbation).
The AI arm is NOT run: it needs an API key and would send text to an external service; no claim is made about it.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score, confusion_matrix
from prototype.engine import normalise

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/final_delivery/prototype_experiment"; OUT.mkdir(parents=True, exist_ok=True)
d = pd.read_csv(ROOT / "data/processed/improved/dataset_improved.csv")
tr, va = d[d.split == "train"], d[d.split == "val"]
labels = sorted(d.department_code.unique())


def fit_eval(trt, vat, tag):
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=100000, sublinear_tf=True)
    clf = LogisticRegression(max_iter=300, C=5.0, class_weight="balanced", random_state=42).fit(vec.fit_transform(trt), tr.department_code)
    p = clf.predict(vec.transform(vat)); y = va.department_code.values
    res = {"accuracy": accuracy_score(y, p), "balanced_accuracy": balanced_accuracy_score(y, p),
           "macro_f1": f1_score(y, p, labels=labels, average="macro", zero_division=0),
           "per_class_recall": dict(zip(labels, recall_score(y, p, labels=labels, average=None, zero_division=0).round(4).tolist())),
           "confusion_matrix": confusion_matrix(y, p, labels=labels).tolist()}
    for lang in ("en", "hinglish"):
        m = (va.language == lang).values
        res[f"macro_f1_{lang}"] = f1_score(y[m], p[m], labels=labels, average="macro", zero_division=0)
        res[f"accuracy_{lang}"] = accuracy_score(y[m], p[m])
    return {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in res.items()}


norm = lambda s: s.map(lambda t: normalise(t)[0])
out = {"protocol": "dataset_improved.csv fixed split; TF-IDF+LogReg balanced; seed 42; department task",
       "n_train": len(tr), "n_val": len(va), "labels": labels,
       "ml_only": fit_eval(tr.text, va.text, "raw"),
       "ml_plus_normalisation": fit_eval(norm(tr.text), norm(va.text), "norm"),
       "ai_workflow": "NOT RUN (needs API key; would send text externally; no claim made)"}
a, b = out["ml_only"], out["ml_plus_normalisation"]
out["delta_macro_f1"] = round(b["macro_f1"] - a["macro_f1"], 4)
(OUT / "results.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print({k: out[k][m] for k in ("ml_only", "ml_plus_normalisation") for m in ("accuracy", "balanced_accuracy", "macro_f1", "macro_f1_en", "macro_f1_hinglish") if True} if False else "")
for k in ("ml_only", "ml_plus_normalisation"):
    print(k, {m: out[k][m] for m in ("accuracy", "balanced_accuracy", "macro_f1", "macro_f1_en", "macro_f1_hinglish")})
print("delta macro-F1:", out["delta_macro_f1"])
