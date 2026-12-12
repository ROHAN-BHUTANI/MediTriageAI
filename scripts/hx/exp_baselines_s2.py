# -*- coding: utf-8 -*-
"""Exploratory baselines on MEDiTRIAGEAI-HX v1.2 with family-level split S2. FIXED configs, NO hyper-parameter tuning, NO model selection.
Train = S2 train families. Reported on S2 dev and S2 eval. BOTH ARE EXPOSED (inspected in Gate 4): these are development diagnostics, never an untouched test.
Synthetic AI-authored data; labels deterministic from an authored lexicon; no clinician / native-speaker validation.
Outputs: reports/final_submission/experiments/{results.json,predictions_summary.json}; model: prototype/artifacts/hx_tfidf_baseline.joblib (synthetic-only).
"""
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/meditriageai_hx/pilot_v1_2_style_balanced.jsonl"
S2 = ROOT / "data/meditriageai_hx/splits_S2_family_map.json"
OUT = ROOT / "reports/final_submission/experiments"
ART = ROOT / "prototype/artifacts"
LANGS = ["english", "hindi", "romanized_hindi", "hinglish"]
URG = ["U1", "U2", "U3", "U4", "U5", "INSUFF", "OOS"]
SEED = 20261214
NBOOT = 300


def ulabel(lb):
    return "INSUFF" if lb["insufficient_information"] else "OOS" if lb["out_of_scope"] else lb["urgency"]


def load():
    fp = json.load(open(S2, encoding="utf-8"))["family_partition"]
    docs = []
    for r in (json.loads(l) for l in open(DATA, encoding="utf-8")):
        lb = r["labels"]
        base = dict(sid=r["scenario_id"], fam=r["concept_family"], part=fp[r["concept_family"]]["s2"], urg=ulabel(lb), spec=lb["primary_specialist"] or "none")
        for lang in LANGS:
            texts = [("original", r["variants"][lang]["text"])]
            texts += [("phrasingC", e["text"]) for e in r.get("extra_variants", {}).get(lang, [])]
            texts += [("style_cf", e["text"]) for e in r.get("style_variants", {}).get(lang, [])]
            texts += [("surface", e["text"]) for e in r.get("surface_variants", {}).get(lang, [])]
            for kind, t in texts:
                docs.append(dict(base, lang=lang, kind=kind, text=t))
    return docs


def struct(texts):
    """language-agnostic structure-only features (shortcut baseline)."""
    f = []
    for t in texts:
        w = t.split()
        f.append([len(w), len(t), t.count(","), t.strip().endswith((".", "।")), t.strip().endswith("?"), t == t.lower(), any(c.isdigit() for c in t),
                  sum("ऀ" <= c <= "ॿ" for c in t) / max(1, len(t))])
    return np.array(f, dtype=float)


def metrics(y, p, labels):
    prec, rec, f1, sup = precision_recall_fscore_support(y, p, labels=labels, zero_division=0)
    present = [l for l in labels if l in set(y)]
    return {"n": len(y), "macro_f1_present_classes": round(float(f1_score(y, p, labels=present, average="macro", zero_division=0)), 3),
            "balanced_accuracy": round(float(balanced_accuracy_score(y, p)), 3), "accuracy": round(float(np.mean(np.array(y) == np.array(p))), 3),
            "per_class": {l: {"precision": round(float(a), 3), "recall": round(float(b), 3), "support": int(s)} for l, a, b, s in zip(labels, prec, rec, sup)},
            "confusion_matrix": {"labels": labels, "matrix": confusion_matrix(y, p, labels=labels).tolist()}}


def under_triage(y, p):
    """Definitions are the project's, NOT clinician-validated. Urgent = true U1/U2.
    any: urgent predicted U3/U4/U5.  severe: urgent predicted U4/U5.  unsafe-routing: urgent predicted INSUFF/OOS (no urgency given)."""
    y, p = np.array(y), np.array(p)
    m = np.isin(y, ["U1", "U2"])
    n = int(m.sum())
    if n == 0:
        return {"n_urgent": 0}
    return {"n_urgent": n, "under_triage_any": round(float(np.isin(p[m], ["U3", "U4", "U5"]).mean()), 3),
            "under_triage_severe": round(float(np.isin(p[m], ["U4", "U5"]).mean()), 3), "urgent_predicted_insuff_or_oos": round(float(np.isin(p[m], ["INSUFF", "OOS"]).mean()), 3)}


def cluster_boot(fams, y, p, labels, rng):
    """bootstrap over FAMILIES (the independent unit), macro-F1 over present classes."""
    idx = defaultdict(list)
    for i, f in enumerate(fams):
        idx[f].append(i)
    keys = sorted(idx)
    y, p = np.array(y), np.array(p)
    vals = []
    for _ in range(NBOOT):
        pick = [rng.choice(keys) for _ in keys]
        ii = [i for k in pick for i in idx[k]]
        present = [l for l in labels if l in set(y[ii])]
        vals.append(f1_score(y[ii], p[ii], labels=present, average="macro", zero_division=0))
    return [round(float(np.percentile(vals, 2.5)), 3), round(float(np.percentile(vals, 97.5)), 3)]


def fit_predict(kind, task, tr, te):
    ytr = [d[task] for d in tr]
    if kind == "majority":
        m = Counter(ytr).most_common(1)[0][0]
        return [m] * len(te), None
    if kind == "structure_only":
        sc = StandardScaler().fit(struct([d["text"] for d in tr]))
        clf = LogisticRegression(max_iter=500, class_weight="balanced").fit(sc.transform(struct([d["text"] for d in tr])), ytr)
        return list(clf.predict(sc.transform(struct([d["text"] for d in te])))), None
    if kind == "tfidf_word":
        v = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    else:  # tfidf_char
        v = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)
    X = v.fit_transform([d["text"] for d in tr])
    clf = LogisticRegression(max_iter=1000, class_weight="balanced", C=1.0).fit(X, ytr)
    return list(clf.predict(v.transform([d["text"] for d in te]))), (v, clf)


def main():
    rng = random.Random(SEED)
    docs = load()
    OUT.mkdir(parents=True, exist_ok=True)
    ART.mkdir(parents=True, exist_ok=True)
    part = {p: [d for d in docs if d["part"] == p] for p in ("train", "dev", "eval")}
    spec_labels = sorted({d["spec"] for d in docs})
    res = {"dataset": DATA.name, "split": "S2-proposed (family-level)", "seed": SEED, "bootstrap": f"{NBOOT} family-level resamples, percentile 95%",
           "status": "EXPLORATORY. dev and eval partitions are EXPOSED (inspected in Gate 4); not an untouched test. Fixed configs, no tuning, no selection.",
           "counts": {p: {"documents": len(v), "scenarios": len({d['sid'] for d in v}), "families": len({d['fam'] for d in v}),
                          "urgency_documents": dict(Counter(d['urg'] for d in v)), "urgency_families": {u: len({d['fam'] for d in v if d['urg'] == u}) for u in URG}} for p, v in part.items()},
           "caveat": "documents per family are dependent samples (language variants, paraphrases); CIs are over families. Eval has only 1-3 families per specialist and 2-7 per urgency class: per-class numbers are descriptive.",
           "results": {}}
    for task, labels in (("urg", URG), ("spec", spec_labels)):
        for kind in ("majority", "structure_only", "tfidf_word", "tfidf_char"):
            for p in ("dev", "eval"):
                pred, _ = fit_predict(kind, task, part["train"], part[p])
                y = [d[task] for d in part[p]]
                m = metrics(y, pred, labels)
                m["macro_f1_ci95_family_bootstrap"] = cluster_boot([d["fam"] for d in part[p]], y, pred, labels, rng)
                if task == "urg":
                    m["under_triage"] = under_triage(y, pred)
                    m["by_language"] = {l: {k: metrics([d[task] for d in part[p] if d["lang"] == l], [pr for d, pr in zip(part[p], pred) if d["lang"] == l], labels)[k]
                                            for k in ("n", "macro_f1_present_classes", "balanced_accuracy")} for l in LANGS}
                    # cross-language agreement per scenario (same prediction across the 4 original-text language variants)
                    by = defaultdict(dict)
                    for d, pr in zip(part[p], pred):
                        if d["kind"] == "original":
                            by[d["sid"]][d["lang"]] = pr
                    ag = [len(set(v.values())) == 1 for v in by.values() if len(v) == 4]
                    m["cross_language_agreement_original_texts"] = round(float(np.mean(ag)), 3)
                    # agreement of a constant predictor is 1.0: report to show agreement alone is not evidence
                res["results"][f"{task}/{kind}/{p}"] = m
    # permuted-label control (word TF-IDF, urgency)
    perm = [dict(d) for d in part["train"]]
    famlab = {}
    fams = sorted({d["fam"] for d in perm})
    labs = [next(d["urg"] for d in perm if d["fam"] == f) for f in fams]
    rng.shuffle(labs)
    famlab = dict(zip(fams, labs))
    for d in perm:
        d["urg"] = famlab[d["fam"]]
    for p in ("dev", "eval"):
        pred, _ = fit_predict("tfidf_word", "urg", perm, part[p])
        y = [d["urg"] for d in part[p]]
        res["results"][f"urg/permuted_label_control_tfidf_word/{p}"] = {"macro_f1_present_classes": metrics(y, pred, URG)["macro_f1_present_classes"]}
    # cross-language transfer: train on one language, test on another (word TF-IDF, urgency, dev)
    xl = {}
    for a in LANGS:
        for b in LANGS:
            tr = [d for d in part["train"] if d["lang"] == a]
            te = [d for d in part["dev"] if d["lang"] == b]
            pred, _ = fit_predict("tfidf_word", "urg", tr, te)
            y = [d["urg"] for d in te]
            xl[f"{a}->{b}"] = metrics(y, pred, URG)["macro_f1_present_classes"]
    res["results"]["urg/tfidf_word/cross_language_transfer_dev_macro_f1"] = xl
    # style ablation: train on 'original' kind only vs all kinds (shows style-counterfactual effect), dev+eval
    ab = {}
    for name, f in (("all_kinds", lambda d: True), ("original_only", lambda d: d["kind"] == "original")):
        tr = [d for d in part["train"] if f(d)]
        for p in ("dev", "eval"):
            pred, _ = fit_predict("tfidf_word", "urg", tr, part[p])
            ab[f"{name}/{p}"] = metrics([d["urg"] for d in part[p]], pred, URG)["macro_f1_present_classes"]
    res["results"]["urg/tfidf_word/train_kind_ablation"] = ab
    # demo model (urgency + specialist), trained on S2 train only; synthetic-only artifact
    import joblib
    demo = {}
    for task in ("urg", "spec"):
        _, (v, clf) = fit_predict("tfidf_word", task, part["train"], part["dev"][:1])
        demo[task] = (v, clf)
    joblib.dump({"urgency": demo["urg"], "specialist": demo["spec"], "trained_on": "HX v1.2 S2 train families only (synthetic, AI-authored)",
                 "labels_urgency": URG, "note": "research baseline; not clinically validated; no tuning"}, ART / "hx_tfidf_baseline.joblib")
    json.dump(res, open(OUT / "results.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    for t in ("urg", "spec"):
        for k in ("majority", "structure_only", "tfidf_word", "tfidf_char"):
            for p in ("dev", "eval"):
                m = res["results"][f"{t}/{k}/{p}"]
                print(t, k, p, "macroF1", m["macro_f1_present_classes"], m["macro_f1_ci95_family_bootstrap"], "balAcc", m["balanced_accuracy"], m.get("under_triage", ""))
    print("perm", {k: v for k, v in res["results"].items() if "permuted" in k})
    print("ablation", ab)
    print("xl", xl)


if __name__ == "__main__":
    main()
