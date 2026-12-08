"""ALC-FS v6.1: identical to triagesafe.alc_fs except marginal_threshold, which is corrected.

Audit finding (reports/research/audit_v1): alc_fs.marginal_threshold used floor(alpha*(n+1) - 1e-12), which allows one fewer
calibration miss than the stated rule (k + 1)/(n + 1) <= alpha whenever alpha*(n+1) is an integer (n = 19, 39, 59, ... for alpha = 0.05).
The error only made the marginal baseline more conservative; the ALC-FS rule and the naive rule are unchanged.
The original module is preserved unmodified.
"""
import math

import numpy as np

from triagesafe.alc_fs import *  # noqa: F401,F403
from triagesafe.alc_fs import cp_upper, n_min, naive_threshold, pac_rank, pac_threshold, visits_needed  # noqa: F401


def marginal_threshold(crit_scores, alpha):
    """Split-conformal risk control (marginal): E[R] <= alpha via (k + 1) / (n + 1) <= alpha (equality allowed)."""
    s = np.sort(np.asarray(crit_scores, float))
    k = int(math.floor(alpha * (len(s) + 1) + 1e-12)) - 1
    return -np.inf if k < 0 else float(s[k])
