"""Corrected Platt fit for ALC-FS v6.2 (versioned; the frozen triagesafe/v62/alc_fs_c.py::platt_fit is NOT modified).

Same objective as the frozen fit: logistic NLL of y ~ sigmoid(a + b*x) plus 0.5*ridge*(a^2 + b^2), ridge = 1e-6.
Differences (root cause of the frozen defect: undamped Newton steps from the start (0, 1), no check that the loss decreases,
so on ordinary non-separable data the iteration can overshoot, flip the slope sign and diverge to coefficients ~1e7):
  * start at the null model (a = logit(prevalence), b = 0);
  * damped Newton with Armijo backtracking (the loss must decrease);
  * stable sigmoid / log-loss (scipy.special.expit, np.logaddexp);
  * explicit convergence test on the gradient; PlattFitError (never a silent fallback) for invalid input,
    perfectly separable data, singular Hessian or non-convergence.
No finite-sample statistical guarantee is attached to the fitted probabilities or to any decision rule built from them.
"""
from dataclasses import dataclass

import numpy as np
from scipy.special import expit

RIDGE = 1e-6


class PlattFitError(ValueError):
    """Raised when a valid Platt fit cannot be obtained."""


@dataclass(frozen=True)
class PlattFit:
    a: float
    b: float
    converged: bool
    n_iter: int
    grad_norm: float
    nll: float
    n: int
    n_pos: int


def _objective(w, x, y, ridge):
    z = w[0] + w[1] * x
    return float(np.sum(np.logaddexp(0.0, z) - y * z) + 0.5 * ridge * (w @ w))


def fit_platt(x, y, ridge=RIDGE, max_iter=100, tol=1e-7):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if x.ndim != 1 or x.shape != y.shape:
        raise PlattFitError("x and y must be 1-D arrays of equal length")
    if len(x) < 2 or not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise PlattFitError("need at least 2 finite observations")
    if not np.all((y == 0) | (y == 1)):
        raise PlattFitError("y must be binary")
    n_pos = int(y.sum())
    if n_pos == 0 or n_pos == len(y):
        raise PlattFitError("single-class calibration sample")
    if np.ptp(x) == 0:
        raise PlattFitError("constant score")
    if x[y == 1].min() > x[y == 0].max() or x[y == 1].max() < x[y == 0].min():
        raise PlattFitError("perfectly separable sample: maximum-likelihood fit does not exist")
    prev = y.mean()
    w = np.array([np.log(prev / (1 - prev)), 0.0])
    f = _objective(w, x, y, ridge)
    X = np.column_stack([np.ones_like(x), x])
    for it in range(1, max_iter + 1):
        p = expit(X @ w)
        g = X.T @ (p - y) + ridge * w
        gn = float(np.abs(g).max())
        H = (X * (p * (1 - p))[:, None]).T @ X + ridge * np.eye(2)
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError as e:
            raise PlattFitError("singular Hessian") from e
        t, slope = 1.0, float(g @ step)
        # converged when the gradient is tiny or the predicted loss decrease (Newton decrement) is below 1e-12;
        # the decrement test avoids a spurious failure when sums over thousands of rows cannot reach a 1e-7 gradient
        if gn <= tol or 0.5 * slope <= 1e-12:
            return PlattFit(float(w[0]), float(w[1]), True, it - 1, gn, f, len(x), n_pos)
        for _ in range(60):
            w_new = w - t * step
            f_new = _objective(w_new, x, y, ridge)
            if f_new <= f - 1e-4 * t * slope:
                break
            t *= 0.5
        else:
            raise PlattFitError("line search failed")
        w, f = w_new, f_new
    raise PlattFitError(f"no convergence in {max_iter} iterations (grad norm {gn:.2e})")


def predict_proba(fit, x):
    p = expit(fit.a + fit.b * np.asarray(x, float))
    if not np.all(np.isfinite(p)):
        raise PlattFitError("non-finite probabilities")
    return p
