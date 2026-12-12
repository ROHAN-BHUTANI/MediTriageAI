# -*- coding: utf-8 -*-
"""Research-demonstration predictor: word TF-IDF + logistic regression trained on MEDiTRIAGEAI-HX v1.2, S2 TRAIN families only
(synthetic, AI-authored data; see reports/final_submission/EXPERIMENTAL_RESULTS.md). This is a REAL trained (weak) baseline, not the XLM-R model.
Not clinically validated. Abstains when the top probability is below ABSTAIN_P (an UNTUNED heuristic threshold, chosen a priori)."""
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "prototype" / "artifacts" / "hx_tfidf_baseline.joblib"
ABSTAIN_P = 0.35
URG_TEXT = {"U1": "U1 (most urgent)", "U2": "U2", "U3": "U3", "U4": "U4", "U5": "U5 (least urgent)",
            "INSUFF": "Insufficient information", "OOS": "Out of scope (not a clinical complaint)"}


def available() -> bool:
    return MODEL.exists()


class HXBaseline:
    def __init__(self, path: Path = MODEL):
        self.m = joblib.load(path)
        self.trained_on = self.m["trained_on"]

    def _probs(self, key: str, text: str) -> dict:
        v, clf = self.m[key]
        p = clf.predict_proba(v.transform([text]))[0]
        return dict(sorted(zip(clf.classes_, (float(x) for x in p)), key=lambda kv: -kv[1]))

    def predict(self, text: str) -> dict:
        out = {}
        for key, name in (("urgency", "urgency"), ("specialist", "specialist")):
            pr = self._probs(key, text)
            top, p = next(iter(pr.items()))
            out[name] = {"probs": pr, "top": top, "top_p": round(p, 3), "abstained": p < ABSTAIN_P}
        return out
