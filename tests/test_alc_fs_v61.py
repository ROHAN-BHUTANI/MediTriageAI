"""Regression tests for the audit finding in triagesafe.alc_fs.marginal_threshold (fixed in alc_fs_v61)."""
import math

import numpy as np
import pytest
from scipy import stats

from triagesafe import alc_fs as A
from triagesafe import alc_fs_v61 as V


@pytest.mark.parametrize("n", [19, 39, 59, 99, 119])
def test_marginal_allows_equality_when_alpha_times_n_plus_1_is_integer(n):
    s = np.sort(np.random.default_rng(n).random(n))
    r = round(0.05 * (n + 1))  # (k + 1)/(n + 1) <= alpha with equality at k + 1 = r
    assert V.marginal_threshold(s, 0.05) == s[r - 1]


def test_marginal_unchanged_when_not_an_integer_case():
    for n in (20, 45, 72, 100, 250):
        s = np.random.default_rng(n).random(n)
        assert V.marginal_threshold(s, 0.05) == A.marginal_threshold(s, 0.05)


def test_other_rules_are_the_same_objects():
    assert V.pac_threshold is A.pac_threshold and V.naive_threshold is A.naive_threshold


def test_marginal_simulated_attainment_matches_exact_at_integer_case():
    n, a, reps = 99, 0.05, 6000
    r = round(a * (n + 1))
    exact = stats.binom.sf(r - 1, n, a)
    rng = np.random.default_rng(1)
    hit = np.mean([V.marginal_threshold(rng.random(n), a) <= a for _ in range(reps)])  # miss(t) = t for U(0,1)
    assert abs(hit - exact) < 3 * math.sqrt(exact * (1 - exact) / reps)
