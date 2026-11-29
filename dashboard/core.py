"""Shared inference code for the TriageSafe research demo (model C: vitals + TF-IDF + embedding-retrieval features).

Artifacts live in data/dashboard (gitignored: they are derived from credentialed MIMIC-IV-ED text).
Research demo only - not a medical device, not clinical advice.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "data" / "dashboard"
EMB_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
V6 = ["temperature", "heartrate", "resprate", "o2sat", "sbp", "dbp"]
TRANSPORT = ["AMBULANCE", "HELICOPTER", "OTHER", "UNKNOWN", "WALK IN"]
GENDER = ["F", "M"]
LIM = {"temperature": (80, 115), "heartrate": (10, 300), "resprate": (2, 80), "o2sat": (30, 100), "sbp": (30, 300), "dbp": (10, 200)}
K, TAU = 30, 0.05
ESI_NAMES = ["ESI 1 (resuscitation)", "ESI 2 (emergent)", "ESI 3 (urgent)", "ESI 4 (less urgent)", "ESI 5 (non-urgent)"]


def vitals_row(vitals: dict, transport: str, gender: str) -> pd.DataFrame:
    """One-row feature frame with exactly the columns/order used in training (see ts_mcmed_shift.feats)."""
    X = pd.DataFrame([{c: vitals.get(c, np.nan) for c in V6}]).astype(float)
    for c, (lo, hi) in LIM.items():
        X.loc[(X[c] < lo) | (X[c] > hi), c] = np.nan
    X["transport"] = pd.Categorical([transport], categories=TRANSPORT).codes
    X["gender"] = pd.Categorical([gender], categories=GENDER).codes
    X["n_missing_vitals"] = X[V6].isna().sum(axis=1)
    return X


def knn_features(q: np.ndarray, E: np.ndarray, C: np.ndarray, k: int = K, tau: float = TAU):
    """Same retrieval features as training (neighbour ESI distribution, top-1 similarity, log mass). Also returns neighbours."""
    keep = np.where(C.sum(1) > 0)[0]
    sims = E[keep] @ q
    top = np.argsort(-sims)[:k]
    s, idx = sims[top], keep[top]
    w = np.exp((s - s[0]) / tau)
    num = (w[:, None] * C[idx]).sum(0)
    feats = np.r_[num / max(num.sum(), 1e-9), s[0], np.log1p((w * C[idx].sum(1)).sum())].astype(np.float32)
    return feats, idx, s


def load():
    import lightgbm as lgb
    with open(ART / "meta.pkl", "rb") as f:
        meta = pickle.load(f)
    meta["booster"] = lgb.Booster(model_file=str(ART / "model.txt"))
    return meta


def predict(art: dict, embedder, text: str, vitals: dict, transport: str, gender: str):
    from scipy import sparse
    text = (text or "").strip().lower()
    q = embedder.encode([text], normalize_embeddings=True)[0].astype(np.float32)
    rfeat, nb_idx, nb_sim = knn_features(q, art["E"], art["C"])
    X = vitals_row(vitals, transport, gender)
    T = art["tfidf"].transform([text])
    F = sparse.hstack([sparse.csr_matrix(X.to_numpy(dtype=np.float32)), T, sparse.csr_matrix(rfeat[None, :])], format="csr")
    p = art["booster"].predict(F)[0]
    return {"probs": p, "p_critical": float(p[0] + p[1]), "q": q, "nb_idx": nb_idx, "nb_sim": nb_sim, "rfeat": rfeat}


MIN_SHOW = 20  # complaints seen fewer times than this are never shown (privacy)
RANGES = {"temperature": (96.8, 100.4, "°F"), "heartrate": (50, 100, "bpm"), "resprate": (10, 22, "/min"), "o2sat": (92, 100, "%"),
          "sbp": (90, 180, "mmHg"), "dbp": (50, 110, "mmHg")}


def neighbours(art: dict, q: np.ndarray, limit: int = 8):
    """Most similar FREQUENT complaints (>= MIN_SHOW cases) with how those cases turned out; also their positions on the map."""
    mp = art["map"]
    _, ni, ns = knn_features(q, art["E"][mp["idx"]], art["C"][mp["idx"]], k=limit)
    rows = []
    for j, sim in zip(ni, ns):
        i = int(mp["idx"][j])
        n = float(art["C"][i].sum())
        rows.append({"complaint": str(art["strings"][i]), "similarity": round(float(sim), 3), "cases": int(n),
                     "critical_share": round(float(art["C"][i][:2].sum() / n), 3),
                     "mean_esi": round(float((art["C"][i] * np.arange(1, 6)).sum() / n), 2), "map_index": int(j)})
    return rows


def map_position(art: dict, q: np.ndarray, k: int = 15):
    """t-SNE has no projection for new points: place the query at the similarity-weighted centre of its closest map neighbours."""
    mp = art["map"]
    _, ni, ns = knn_features(q, art["E"][mp["idx"]], art["C"][mp["idx"]], k=k)
    w = np.exp((ns - ns[0]) / TAU)
    return ((w[:, None] * mp["xyz"][ni]).sum(0) / w.sum()).tolist()


def vital_flags(vitals: dict):
    out = []
    for k, (lo, hi, u) in RANGES.items():
        v = vitals.get(k)
        out.append({"vital": k, "value": v, "unit": u, "low": lo, "high": hi,
                    "status": "missing" if v is None else ("out" if (v < lo or v > hi) else "ok")})
    return out
