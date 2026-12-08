import numpy as np
from scipy import stats

from triagesafe.alc_fs_v61 import pac_threshold
from triagesafe.v62.alc_fs_c import (m0_threshold, m1_threshold, m2_threshold, normal_score_icc, platt_fit)


def test_m0_equals_v61():
    rng = np.random.default_rng(1)
    for n in (10, 45, 46, 200):
        s = rng.random(n)
        assert m0_threshold(s, .05, .1) == pac_threshold(s, .05, .1)


def test_m1_reduces_to_m0_without_clustering():
    rng = np.random.default_rng(2)
    s = rng.random(300)
    g = np.arange(300)  # singleton clusters: rho irrelevant, n/K = 1 -> DEFF = 1
    assert m1_threshold(s, g, 300, .05, .1) == m0_threshold(s, .05, .1)
    assert m1_threshold(s, g % 5, 5, .05, .1, rho=0.0) == m0_threshold(s, .05, .1)


def test_m1_more_conservative_with_rho():
    rng = np.random.default_rng(3)
    s = rng.random(200)
    g = np.repeat(np.arange(10), 20)
    lo = m1_threshold(s, g, 10, .05, .1, rho=0.0)
    hi = m1_threshold(s, g, 10, .05, .1, rho=0.3)
    assert hi <= lo


def test_m1_defers_when_neff_too_small():
    s = np.random.default_rng(4).random(60)
    g = np.repeat(np.arange(3), 20)
    assert m1_threshold(s, g, 3, .05, .1, rho=0.9) == -np.inf


def test_icc_recovers_known_value():
    rng = np.random.default_rng(5)
    k, m, tau2 = 400, 10, 0.5
    mu = rng.normal(0, np.sqrt(tau2), k)
    x = (mu[:, None] + rng.normal(0, 1, (k, m))).ravel()
    g = np.repeat(np.arange(k), m)
    assert abs(normal_score_icc(x, g) - tau2 / (tau2 + 1)) < 0.04
    assert normal_score_icc(rng.normal(size=(k * m)), g) < 0.05


def test_icc_undefined_cases():
    assert normal_score_icc([0.1, 0.2], [0, 1]) == 0.0
    assert normal_score_icc(np.arange(10.), np.zeros(10)) == 0.0


def test_m2_uses_one_per_cluster_and_is_deterministic():
    s = np.random.default_rng(6).random(500)
    g = np.repeat(np.arange(100), 5)
    a = m2_threshold(s, g, .05, .1, np.random.default_rng(7))
    b = m2_threshold(s, g, .05, .1, np.random.default_rng(7))
    assert a == b
    assert m2_threshold(s[:5], g[:5], .05, .1, np.random.default_rng(0)) == -np.inf  # 1 cluster -> n=1 < n_min


def test_platt_recovers_logistic():
    rng = np.random.default_rng(8)
    x = rng.normal(size=20000)
    y = rng.random(20000) < 1 / (1 + np.exp(-(0.5 + 1.5 * x)))
    a, b = platt_fit(x, y)
    assert abs(a - .5) < .06 and abs(b - 1.5) < .08


def test_m0_exact_guarantee_iid():
    rng = np.random.default_rng(9)
    n, alpha, delta, reps = 100, .05, .1, 4000
    hit = 0
    for _ in range(reps):
        t = m0_threshold(rng.random(n), alpha, delta)
        hit += (t <= alpha) if np.isfinite(t) else 1  # uniform scores: R(t) = t
    assert hit / reps >= 1 - delta - 3 * np.sqrt(delta * (1 - delta) / reps)
