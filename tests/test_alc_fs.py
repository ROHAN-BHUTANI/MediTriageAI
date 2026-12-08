import math

import numpy as np
import pytest
from scipy import stats

from triagesafe import alc_fs as A


def test_cp_zero_events_closed_form():
    for n in (10, 45, 200):
        for d in (0.05, 0.1):
            assert A.cp_upper(0, n, d) == pytest.approx(1 - d ** (1 / n), rel=1e-9)


def test_cp_edge_cases():
    assert A.cp_upper(0, 0, 0.1) == 1.0
    assert A.cp_upper(5, 5, 0.1) == 1.0
    assert 0 < A.cp_upper(1, 100, 0.1) < 1


def test_n_min_known_values():
    assert A.n_min(0.05, 0.10) == 45
    assert A.n_min(0.05, 0.05) == 59
    assert A.n_min(0.10, 0.10) == 22
    for a, d in ((0.05, 0.1), (0.1, 0.05), (0.02, 0.1)):
        n = A.n_min(a, d)
        assert A.cp_upper(0, n, d) <= a + 1e-12
        assert A.cp_upper(0, n - 1, d) > a


def test_n_min_with_events_monotone():
    assert A.n_min(0.05, 0.1, k=1) > A.n_min(0.05, 0.1, k=0)
    n = A.n_min(0.05, 0.1, k=2)
    assert A.cp_upper(2, n, 0.1) <= 0.05 < A.cp_upper(2, n - 1, 0.1)


def test_pac_rank_matches_cp_bound():
    # threshold = r-th smallest score has r-1 observed misses; rank r is allowed iff U(r-1, n, delta) <= alpha
    for n in (45, 80, 150, 400):
        r = A.pac_rank(n, 0.05, 0.1)
        assert r >= 1
        assert A.cp_upper(r - 1, n, 0.1) <= 0.05 + 1e-9
        assert A.cp_upper(r, n, 0.1) > 0.05


def test_too_few_samples_flags_everyone():
    assert A.pac_rank(44, 0.05, 0.1) == 0
    assert A.pac_rank(45, 0.05, 0.1) == 1
    assert A.pac_threshold(np.random.default_rng(0).random(44), 0.05, 0.1) == -np.inf
    assert A.pac_threshold([], 0.05, 0.1) == -np.inf


def test_threshold_uses_only_critical_scores_and_is_order_invariant():
    s = np.random.default_rng(1).random(300)
    t = A.pac_threshold(s, 0.05, 0.1)
    assert t == A.pac_threshold(s[::-1].copy(), 0.05, 0.1)
    assert A.marginal_threshold(s, 0.05) == A.marginal_threshold(s[::-1].copy(), 0.05)


def _attain(rule, n, alpha, reps=4000, seed=0, discrete=False):
    """Population: critical scores ~ U(0,1) (miss(t) = t). Returns (P(R <= alpha), mean R)."""
    rng = np.random.default_rng(seed)
    risks = []
    for _ in range(reps):
        s = rng.random(n)
        if discrete:
            s = np.floor(s * 20) / 20
        t = rule(s)
        risks.append(0.0 if t == -np.inf else (t if not discrete else min(max(t, 0.0), 1.0)))
    risks = np.array(risks)
    return float((risks <= alpha).mean()), float(risks.mean())


@pytest.mark.parametrize("n", [45, 60, 100, 250])
@pytest.mark.parametrize("delta", [0.1, 0.05])
def test_pac_rule_attains_confidence_in_simulation(n, delta):
    if n < A.n_min(0.05, delta):
        pytest.skip("below the planning size")
    p, _ = _attain(lambda s: A.pac_threshold(s, 0.05, delta), n, 0.05)
    se = math.sqrt(delta * (1 - delta) / 4000)
    assert p >= 1 - delta - 3 * se


def test_pac_rule_conservative_with_ties():
    p, _ = _attain(lambda s: A.pac_threshold(s, 0.05, 0.1), 100, 0.05, discrete=True)
    assert p >= 0.9 - 0.02


def test_marginal_rule_controls_mean_but_not_high_probability():
    p, mean_r = _attain(lambda s: A.marginal_threshold(s, 0.05), 100, 0.05)
    assert mean_r <= 0.05 + 0.003
    assert p < 0.7  # roughly a coin flip: the average guarantee does not protect the deployed model


def test_naive_rule_fails_often_at_small_n():
    p, _ = _attain(lambda s: A.naive_threshold(s, 0.05), 50, 0.05)
    assert p < 0.6


def test_cp_interval_coverage_in_simulation():
    rng = np.random.default_rng(3)
    p, n, d, reps = 0.05, 120, 0.1, 6000
    k = rng.binomial(n, p, reps)
    cover = np.mean([A.cp_upper(int(ki), n, d) >= p for ki in k])
    assert cover >= 1 - d - 3 * math.sqrt(d * (1 - d) / reps)


def test_visits_needed_planning():
    need, m = A.visits_needed(0.05, 0.1, 0.19)
    assert need == 45
    assert m > need / 0.19  # more than the expected count: needs slack for random prevalence
    assert stats.binom.sf(need - 1, m, 0.19) >= 0.9 > stats.binom.sf(need - 1, m - 1, 0.19)
    assert A.visits_needed(0.05, 0.1, 0.39)[1] < m


def test_deterministic_given_seed():
    a = A.pac_threshold(np.random.default_rng(7).random(200), 0.05, 0.1)
    b = A.pac_threshold(np.random.default_rng(7).random(200), 0.05, 0.1)
    assert a == b
