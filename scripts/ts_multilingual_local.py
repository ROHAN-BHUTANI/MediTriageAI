"""CPU multilingual robustness study (English-only vs lexicon-augmented training).

Conditions (same patients, same gold ESI labels, only the complaint language changes):
  english | hinglish | hindi | mixed(p=.5) | heldout_hinglish (ONLY lexicon words never seen at train time)
Models: TF-IDF + logistic regression (text-only, deliberately simple) on the frozen splits.
Reports macro-F1 and critical-under-triage on VAL-B. TEST is not touched.
NOTE: synthetic rendering - see triagesafe/multilingual.py header for scope + caveats.
"""
import json, sys
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from triagesafe import data as D, multilingual as ML
from triagesafe.metrics import logit_adjust, triage_metrics

OUT = D.ROOT / "results" / "triagesafe"
tr, va = D.load_split("train"), D.load_split("val")
ytr, yva = D.labels(tr), D.labels(va)
ib = np.load(OUT / "val_b_idx.npy")
prior = D.class_prior(ytr)
train_keys, held_keys = ML.split_keys()
print(f"lexicon keys: train={len(train_keys)} heldout={len(held_keys)}")

rng = np.random.default_rng(0)
aug_idx = rng.choice(len(tr), size=int(0.5 * len(tr)), replace=False)
aug_txt = []
for k, i in enumerate(aug_idx):
    script = "hinglish" if k % 2 == 0 else "hindi"
    aug_txt.append(ML.render(tr.chiefcomplaint.iat[i], script, p=[0.5, 1.0][k % 3 == 0], rng=rng, allow=train_keys))
tr_txt_aug = tr.chiefcomplaint.tolist() + aug_txt
ytr_aug = np.concatenate([ytr, ytr[aug_idx]])

vb = va.iloc[ib].reset_index(drop=True); yb = yva[ib]
conds = {
    "english": vb.chiefcomplaint.tolist(),
    "hinglish": ML.render_series(vb.chiefcomplaint, "hinglish", 1.0),
    "hindi": ML.render_series(vb.chiefcomplaint, "hindi", 1.0),
    "mixed": ML.render_series(vb.chiefcomplaint, "hinglish", 0.5),
    "heldout_hinglish": ML.render_series(vb.chiefcomplaint, "hinglish", 1.0, allow=held_keys),
    "heldout_hindi": ML.render_series(vb.chiefcomplaint, "hindi", 1.0, allow=held_keys),
}
res = {}
for name, (txt, y) in {"english_only_train": (tr.chiefcomplaint.tolist(), ytr),
                       "lexicon_augmented_train": (tr_txt_aug, ytr_aug)}.items():
    # char n-grams give a fair chance on romanised/Devanagari spellings
    tf = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=10, max_features=60000, sublinear_tf=True)
    X = tf.fit_transform(txt)
    lr = LogisticRegression(max_iter=200, C=3.0).fit(X, y)
    res[name] = {}
    for c, t in conds.items():
        p = lr.predict_proba(tf.transform(t))
        pa = logit_adjust(p, prior, 0.4)
        m = triage_metrics(yb, pa.argmax(1), pa)
        res[name][c] = {k: m[k] for k in ("macro_f1", "balanced_accuracy", "accuracy", "critical_under_triage_rate", "qwk")}
        print(f"{name:26s} {c:17s} macroF1={m['macro_f1']:.3f} critUnder={m['critical_under_triage_rate']:.3f}")
(OUT / "multilingual_local.json").write_text(json.dumps({"lexicon_reviewed": ML.LEXICON_REVIEWED, "results": res}, indent=2))
