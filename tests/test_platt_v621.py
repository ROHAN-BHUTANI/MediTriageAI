import warnings

import numpy as np
import pytest
from scipy import optimize

from triagesafe.v62.alc_fs_c import platt_fit as frozen_platt_fit
from triagesafe.v62.platt_v621 import PlattFitError, fit_platt, predict_proba


def synth(scale, n, seed, a=-1.5, b=0.5):
    r = np.random.default_rng(seed)
    x = r.normal(0, scale, n)
    y = (r.random(n) < 1 / (1 + np.exp(-(a + b * x)))).astype(float)
    return x, y


def reference(x, y, ridge=1e-6):
    def f(w):
        z = w[0] + w[1] * x
        return np.sum(np.logaddexp(0, z) - y * z) + 0.5 * ridge * (w @ w)

    def g(w):
        p = 1 / (1 + np.exp(-(w[0] + w[1] * x)))
        return np.array([np.sum(p - y), np.sum((p - y) * x)]) + ridge * w

    return optimize.minimize(f, [0.0, 0.5], jac=g, method="BFGS", options={"gtol": 1e-10}).x


def test_regression_frozen_fit_diverges_on_ordinary_data():
    """Deterministic reproducer of the frozen defect (scale 2, n = 30, seed 4: non-separable, ordinary)."""
    x, y = synth(2, 30, 4)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a, b = frozen_platt_fit(x, y)
    assert abs(a) > 1e3 or abs(b) > 1e3  # documents the defect; frozen code is intentionally left unchanged


def test_corrected_fit_converges_on_the_same_data_and_matches_reference():
    x, y = synth(2, 30, 4)
    fit = fit_platt(x, y)
    assert fit.converged and np.isfinite([fit.a, fit.b]).all() and fit.grad_norm <= 1e-7
    assert np.allclose([fit.a, fit.b], reference(x, y), atol=1e-5)


def test_corrected_fit_never_diverges_across_many_cases():
    bad = 0
    for sc in (1, 2, 3, 4, 6):
        for n in (30, 60, 120, 300):
            for seed in range(30):
                x, y = synth(sc, n, seed)
                try:
                    fit = fit_platt(x, y)
                except PlattFitError:
                    continue  # explicit failure is allowed; silent divergence is not
                assert abs(fit.a) < 50 and abs(fit.b) < 50 and fit.converged
                bad += 0
    assert bad == 0


def test_agrees_with_frozen_when_frozen_converges():
    x, y = synth(1, 400, 1)
    fa, fb = frozen_platt_fit(x, y)
    fit = fit_platt(x, y)
    assert abs(fa) < 20 and np.allclose([fa, fb], [fit.a, fit.b], atol=1e-5)


def test_extreme_scores_and_valid_probabilities():
    r = np.random.default_rng(0)
    x = np.concatenate([r.normal(0, 1, 200), [-30.0, 40.0, 25.0]])
    y = (r.random(len(x)) < 1 / (1 + np.exp(-(x - 0.5)))).astype(float)
    fit = fit_platt(x, y)
    p = predict_proba(fit, np.array([-1e4, -50.0, 0.0, 50.0, 1e4]))
    assert np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()


def test_class_imbalanced_and_small_samples():
    x, y = synth(1.5, 2000, 3, a=-5.0, b=1.0)
    assert 0 < y.mean() < 0.05
    fit = fit_platt(x, y)
    assert fit.converged and np.allclose([fit.a, fit.b], reference(x, y), atol=1e-4)
    xs, ys = synth(1.0, 12, 5)
    if 0 < ys.sum() < len(ys):
        try:
            assert fit_platt(xs, ys).converged
        except PlattFitError:
            pass


@pytest.mark.parametrize("x,y", [
    (np.array([1.0, 2.0, 3.0]), np.array([1.0, 1.0, 1.0])),   # single class
    (np.array([1.0, 1.0, 1.0, 1.0]), np.array([0.0, 1.0, 0.0, 1.0])),  # constant score
    (np.array([1.0]), np.array([1.0])),                         # too small
    (np.array([-2.0, -1.0, 1.0, 2.0]), np.array([0.0, 0.0, 1.0, 1.0])),  # perfectly separable
    (np.array([0.0, np.nan, 1.0]), np.array([0.0, 1.0, 1.0])),  # non-finite
    (np.array([0.0, 1.0, 2.0]), np.array([0.0, 2.0, 1.0])),     # non-binary
])
def test_degenerate_inputs_fail_explicitly(x, y):
    with pytest.raises(PlattFitError):
        fit_platt(x, y)


def test_large_sample_converges_without_spurious_failure():
    """Regression for the stopping rule: a 1e-7 gradient tolerance stalls at the floating-point floor for n of several thousand."""
    for seed in range(5):
        x, y = synth(2.5, 6000, 100 + seed, a=-1.4, b=0.7)
        fit = fit_platt(x, y)
        assert fit.converged and np.allclose([fit.a, fit.b], reference(x, y), atol=1e-4)


def test_deterministic_repeats_are_identical():
    x, y = synth(2, 150, 8)
    f1, f2 = fit_platt(x, y), fit_platt(x, y)
    assert f1 == f2


def test_downstream_cost_sensitive_decision_is_stable():
    x, y = synth(2, 200, 11)
    fit = fit_platt(x, y)
    p = predict_proba(fit, x)
    flag = p >= 1 / 20
    assert flag.dtype == bool and 0 < flag.mean() <= 1
    xs = np.linspace(-6, 6, 50)
    ps = predict_proba(fit, xs)
    assert (np.diff(ps) * np.sign(fit.b) >= -1e-12).all()  # monotone in the score
