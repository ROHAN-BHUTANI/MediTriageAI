"""ALC-FS: adaptive local calibration with finite-sample safety (provisional research name).

Target: critical under-triage risk  R(t) = P(S < t | critical)  for the rule "flag if score >= t".
Calibration data: scores of n labelled critical visits drawn exchangeably with future critical visits
of the target site. With the r-th smallest calibration critical score as threshold, for continuous
scores R(t) ~ Beta(r, n - r + 1) exactly, so P(R <= alpha) = P(Bin(n, alpha) >= r).
Ties only make the rule conservative. No other distributional assumption is used.
"""
import math

import numpy as np
from scipy import stats


def cp_upper(k, n, delta):
    """One-sided Clopper-Pearson upper bound U(k, n, delta) = BetaInv(1 - delta; k + 1, n - k)."""
    if n <= 0:
        return 1.0
    if k >= n:
        return 1.0
    return float(stats.beta.ppf(1 - delta, k + 1, n - k))


def n_min(alpha, delta, k=0):
    """Smallest n with U(k, n, delta) <= alpha (k observed misses). For k = 0: ceil(ln delta / ln(1 - alpha))."""
    if k == 0:
        return int(math.ceil(math.log(delta) / math.log(1 - alpha) - 1e-12))
    n = k + 1
    while cp_upper(k, n, delta) > alpha:
        n += 1
    return n


def pac_rank(n, alpha, delta):
    """Largest r in 1..n with P(Bin(n, alpha) >= r) >= 1 - delta; 0 if even r = 1 fails (defer / flag everyone)."""
    r = 0
    for cand in range(1, n + 1):
        if stats.binom.sf(cand - 1, n, alpha) >= 1 - delta:
            r = cand
        else:
            break
    return r


def pac_threshold(crit_scores, alpha, delta):
    """Exact training-conditional rule: P(R(t) <= alpha) >= 1 - delta. Returns -inf (flag everyone) if n is too small."""
    s = np.sort(np.asarray(crit_scores, float))
    r = pac_rank(len(s), alpha, delta)
    return -np.inf if r == 0 else float(s[r - 1])


def marginal_threshold(crit_scores, alpha):
    """Split-conformal risk control (marginal): E[R] <= alpha via (k + 1) / (n + 1) <= alpha. Not a high-probability bound."""
    s = np.sort(np.asarray(crit_scores, float))
    k = int(math.floor(alpha * (len(s) + 1) - 1e-12)) - 1
    return -np.inf if k < 0 else float(s[k])


def naive_threshold(crit_scores, alpha):
    """Empirical alpha-quantile of calibration critical scores, no correction."""
    s = np.sort(np.asarray(crit_scores, float))
    k = int(math.floor(alpha * len(s) + 1e-12))
    return float(s[min(k, len(s) - 1)])


def visits_needed(alpha, delta, prevalence, gamma=0.1):
    """Smallest number of random visits m such that, with probability >= 1 - gamma, at least n_min(alpha, delta)
    of them are critical (binomial planning; assumes visits are exchangeable draws from the target site)."""
    need = n_min(alpha, delta)
    m = need
    while stats.binom.sf(need - 1, m, prevalence) < 1 - gamma:
        m += 1
    return need, m
