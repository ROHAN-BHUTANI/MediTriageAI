"""Ordinal-quantile triage rule + Conformal Risk Control (CRC) for under-triage.

Idea
----
Given class probabilities p(x) over ordered acuity levels S1<...<S5 (S1 most urgent),
the cumulative curve F_k(x) = P(Y <= k | x). The one-parameter decision rule

    yhat_lam(x) = min{ k : F_k(x) >= lam }          lam in (0, 1]

is monotone: lowering lam can only move predictions towards MORE urgent levels.
Hence any loss that only penalises under-triage (yhat > y) is non-increasing as lam
decreases, which is exactly the monotonicity CRC needs (Angelopoulos et al., 2022).

Two guarantees, both distribution-free and finite-sample (exchangeable calibration/test):

1. marginal:        E[ (yhat - y)_+ / 4 ]                      <= alpha
2. class-critical:  P( yhat > S2 | Y = S1 ) <= alpha_1 and
                    P( yhat > S2 | Y = S2 ) <= alpha_2   (i.e. critical patients are
                    flagged as critical with probability >= 1 - alpha_c)

Calibration data must be disjoint from model-fitting data and from the test set.
"""
from __future__ import annotations

import numpy as np

LAM_GRID = np.concatenate([np.linspace(1.0, 0.5, 251), np.linspace(0.5, 0.0005, 400)[1:]])


def ordinal_quantile(probs: np.ndarray, lam: float) -> np.ndarray:
    cum = np.cumsum(probs, axis=1)
    cum[:, -1] = np.inf  # numerical safety: last class always reachable
    return (cum >= lam).argmax(axis=1)


def _under_loss(y, pred):
    return np.clip(pred - y, 0, None) / 4.0


def crc_marginal(probs_cal, y_cal, alpha: float, grid=LAM_GRID):
    """Largest lam (least over-triage) with CRC-corrected under-triage risk <= alpha."""
    n = len(y_cal)
    chosen = grid[-1]
    for lam in grid:  # descending lam
        risk = _under_loss(y_cal, ordinal_quantile(probs_cal, lam)).mean()
        if n / (n + 1) * risk + 1.0 / (n + 1) <= alpha:
            return float(lam)
    return float(chosen)


def crc_critical(probs_cal, y_cal, alpha_s1: float, alpha_s2: float, grid=LAM_GRID):
    """Class-conditional CRC so that S1 and S2 patients are flagged (yhat<=S2) w.p. >= 1-alpha_c."""
    lams = []
    for cls, alpha in ((0, alpha_s1), (1, alpha_s2)):
        m = y_cal == cls
        n = int(m.sum())
        found = grid[-1]
        for lam in grid:
            miss = (ordinal_quantile(probs_cal[m], lam) > 1).mean()
            if n / (n + 1) * miss + 1.0 / (n + 1) <= alpha:
                found = lam
                break
        lams.append(float(found))
    return float(min(lams)), lams


def crc_critical_grouped(probs_cal, y_cal, g_cal, alpha_s1, alpha_s2, min_crit=300):
    """Mondrian (group-conditional) CRC: one lambda per group (e.g. arrival mode).

    Groups with fewer than `min_crit` critical calibration patients fall back to the pooled
    lambda (the finite-sample correction would otherwise make the group's lambda degenerate).
    Returns {group: lam}, pooled_lam.
    """
    pooled, _ = crc_critical(probs_cal, y_cal, alpha_s1, alpha_s2)
    lams = {}
    for g in np.unique(g_cal):
        m = g_cal == g
        if (y_cal[m] <= 1).sum() >= min_crit:
            lams[str(g)] = crc_critical(probs_cal[m], y_cal[m], alpha_s1, alpha_s2)[0]
        else:
            lams[str(g)] = pooled
    return lams, pooled


def predict_grouped(probs, g, lams):
    pred = np.empty(len(probs), dtype=int)
    for gv, lam in lams.items():
        m = g == gv
        if m.any():
            pred[m] = ordinal_quantile(probs[m], lam)
    return pred


def coverage_experiment(probs, y, groups, alpha, n_rep=200, cal_frac=0.5, seed=0, mode="critical"):
    """Repeated patient-grouped calibration/test splits to verify the guarantee empirically.

    Returns arrays of realised test risks (one per repetition).
    """
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    out_risk, out_flag, out_over = [], [], []
    for _ in range(n_rep):
        rng.shuffle(uniq)
        cal_g = set(uniq[: int(len(uniq) * cal_frac)].tolist())
        in_cal = np.fromiter((g in cal_g for g in groups), bool, count=len(groups))
        c, t = np.where(in_cal)[0], np.where(~in_cal)[0]
        if mode == "marginal":
            lam = crc_marginal(probs[c], y[c], alpha)
            pred = ordinal_quantile(probs[t], lam)
            out_risk.append(_under_loss(y[t], pred).mean())
        else:
            lam, _ = crc_critical(probs[c], y[c], alpha, alpha)
            pred = ordinal_quantile(probs[t], lam)
            crit = y[t] <= 1
            out_risk.append((pred[crit] > 1).mean())
        out_flag.append((pred <= 1).mean())
        out_over.append((pred < y[t]).mean())
    return np.array(out_risk), np.array(out_flag), np.array(out_over)


def tradeoff_curve(probs, y, grid=None):
    """Critical-miss rate vs. fraction of patients flagged critical across lam."""
    grid = LAM_GRID[::8] if grid is None else grid
    rows = []
    crit = y <= 1
    for lam in grid:
        pred = ordinal_quantile(probs, lam)
        rows.append({
            "lam": float(lam),
            "critical_miss": float((pred[crit] > 1).mean()),
            "flag_rate": float((pred <= 1).mean()),
            "under_triage_loss": float(_under_loss(y, pred).mean()),
            "exact_acc": float((pred == y).mean()),
        })
    return rows
