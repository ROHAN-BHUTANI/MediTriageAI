"""Imbalance-aware and safety-oriented metrics. Accuracy is reported but never primary."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (balanced_accuracy_score, cohen_kappa_score,
                             confusion_matrix, f1_score, precision_recall_fscore_support)


def ece(probs: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    conf = probs.max(1)
    pred = probs.argmax(1)
    acc = (pred == y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    out = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            out += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(out)


def brier(probs: np.ndarray, y: np.ndarray) -> float:
    onehot = np.eye(probs.shape[1])[y]
    return float(((probs - onehot) ** 2).sum(1).mean())


def triage_metrics(y: np.ndarray, pred: np.ndarray, probs: np.ndarray | None = None) -> dict:
    k = 5
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=range(k), zero_division=0)
    under = pred > y            # predicted LESS urgent than truth (dangerous direction)
    over = pred < y
    crit = y <= 1               # S1/S2
    m = {
        "n": int(len(y)),
        "accuracy": float((pred == y).mean()),
        "macro_f1": float(f1_score(y, pred, average="macro", labels=range(k), zero_division=0)),
        "weighted_f1": float(f1_score(y, pred, average="weighted", labels=range(k), zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "qwk": float(cohen_kappa_score(y, pred, weights="quadratic")),
        "within_one_acc": float((np.abs(pred - y) <= 1).mean()),
        "per_class_precision": p.round(4).tolist(),
        "per_class_recall": r.round(4).tolist(),
        "per_class_f1": f.round(4).tolist(),
        "support": s.tolist(),
        "under_triage_rate": float(under.mean()),
        "over_triage_rate": float(over.mean()),
        "severe_under_triage_rate": float((pred - y >= 2).mean()),
        "critical_under_triage_rate": float((pred[crit] > 1).mean()) if crit.any() else float("nan"),
        "critical_flag_rate": float((pred <= 1).mean()),
        "confusion": confusion_matrix(y, pred, labels=range(k)).tolist(),
    }
    if probs is not None:
        m["ece"] = ece(probs, y)
        m["brier"] = brier(probs, y)
    return m


def logit_adjust(probs: np.ndarray, prior: np.ndarray, tau: float) -> np.ndarray:
    """Post-hoc prior correction: p_k / prior_k**tau, renormalised (Menon et al. 2021)."""
    adj = probs / np.power(prior, tau)[None, :]
    return adj / adj.sum(1, keepdims=True)


def bootstrap_ci(y, pred, fn, n_boot=500, seed=0):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        vals.append(fn(y[i], pred[i]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)
