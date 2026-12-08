"""ALC-FS v6.2 cluster-aware rules (isolated; imports the preserved v6.1 module, modifies nothing).

M0 = v6.1 ALC-FS, M1 = design-effect adjusted (heuristic, no finite-sample guarantee),
M2 = one critical visit per cluster (single subsample, Dunn-Wasserman-Ramdas style). See reports/v62/.
"""
import functools
import math

import numpy as np
from scipy import stats

from triagesafe.alc_fs_v61 import pac_rank as _pac_rank

pac_rank = functools.lru_cache(maxsize=None)(_pac_rank)


def _thr(sorted_scores, r):
    return -np.inf if r == 0 else float(sorted_scores[r - 1])


def m0_threshold(crit_scores, alpha, delta):
    s = np.sort(np.asarray(crit_scores, float))
    return _thr(s, pac_rank(len(s), alpha, delta))


def normal_score_icc(scores, groups):
    """ANOVA ICC of normal scores (rank/(n+1) -> probit). Returns 0.0 if undefined (<2 groups or no within-group df)."""
    x = np.asarray(scores, float)
    g = np.asarray(groups)
    n = len(x)
    if n < 3:
        return 0.0
    z = stats.norm.ppf((stats.rankdata(x) ) / (n + 1))
    _, inv = np.unique(g, return_inverse=True)
    k = inv.max() + 1
    if k < 2 or n - k < 1:
        return 0.0
    nc = np.bincount(inv).astype(float)
    mc = np.bincount(inv, weights=z) / nc
    gm = z.mean()
    msb = (nc * (mc - gm) ** 2).sum() / (k - 1)
    msw = ((z - mc[inv]) ** 2).sum() / (n - k)
    n0 = (n - (nc ** 2).sum() / n) / (k - 1)
    den = msb + (n0 - 1) * msw
    if den <= 0:
        return 0.0
    return float(min(1.0, max(0.0, (msb - msw) / den)))


def m1_threshold(crit_scores, crit_groups, n_clusters, alpha, delta, rho=None):
    """Design-effect adjusted rank. n_clusters = number of calibration clusters drawn (K), including those with no critical visit."""
    s = np.asarray(crit_scores, float)
    n = len(s)
    if n < 2 or n_clusters < 2:
        return -np.inf
    if rho is None:
        rho = normal_score_icc(s, crit_groups)
    deff = 1.0 + (n / n_clusters - 1.0) * rho
    deff = max(deff, 1.0)
    n_eff = int(math.floor(n / deff + 1e-12))
    r_eff = pac_rank(n_eff, alpha, delta) if n_eff >= 1 else 0
    if r_eff == 0:
        return -np.inf
    r = max(1, int(math.floor(r_eff * (n + 1) / (n_eff + 1))))
    return _thr(np.sort(s), r)


def m2_threshold(crit_scores, crit_groups, alpha, delta, rng):
    """One uniformly drawn critical visit per cluster, then M0."""
    s = np.asarray(crit_scores, float)
    g = np.asarray(crit_groups)
    if len(s) == 0:
        return -np.inf
    order = rng.permutation(len(s))
    _, first = np.unique(g[order], return_index=True)
    return m0_threshold(s[order][first], alpha, delta)


def platt_fit(logit_s, y, iters=25):
    """Logistic regression y ~ a + b*logit_s by Newton with tiny ridge; returns (a, b)."""
    x = np.asarray(logit_s, float)
    yy = np.asarray(y, float)
    w = np.array([0.0, 1.0])
    X = np.column_stack([np.ones_like(x), x])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ w))
        g = X.T @ (p - yy) + 1e-6 * w
        H = (X * (p * (1 - p))[:, None]).T @ X + 1e-6 * np.eye(2)
        step = np.linalg.solve(H, g)
        w = w - step
        if np.abs(step).max() < 1e-9:
            break
    return float(w[0]), float(w[1])
