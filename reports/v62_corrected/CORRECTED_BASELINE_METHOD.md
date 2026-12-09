# Corrected baseline method (versioned: `triagesafe/v62/platt_v621.py`)

## Model and objective (unchanged from the frozen intent)
Fit p(x) = sigmoid(a + b x), x = logit(score clipped to [1e-9, 1 - 1e-9]), on **all** calibration visits (critical and not), minimising logistic negative log-likelihood + 0.5 * 1e-6 * (a^2 + b^2). This is the objective the frozen code was meant to minimise.

## Algorithm
1. Validate input: 1-D, equal length, finite, y binary, at least 2 rows, both classes present, scores not constant, **not perfectly separable** (the maximum-likelihood fit does not exist). Each violation raises `PlattFitError`.
2. Start at the null model: a = logit(prevalence), b = 0.
3. Newton direction with the exact 2x2 Hessian; **Armijo backtracking** (Armijo constant 1e-4, up to 60 halvings): a step is accepted only if the objective decreases.
4. Numerically stable evaluation: `scipy.special.expit`, `np.logaddexp`.
5. Convergence: gradient max-norm <= 1e-7, **or** Newton decrement (half of gradient-times-step) <= 1e-12; otherwise `PlattFitError` after 100 iterations. Diagnostics returned: iterations, gradient norm, loss, n, positives.
6. Probabilities from `predict_proba`; non-finite output raises.

**Amendment disclosed:** the first version used the gradient test alone; a 100-replicate DEV smoke run showed about 3% spurious "no convergence" failures at a gradient of about 3e-7, the floating-point floor for sums over thousands of rows. The decrement test was added, with a regression test (n = 6000), before any TEST run. The DEV smoke output that exposed this (my own file from this session) was deleted and regenerated with the final code. No evaluation outcome was used.

## Failure policy
A failed fit is recorded as a failure with its reason; it is **not** replaced by another rule. Summaries are computed over successful fits, failure counts are reported, and attainment with failures counted as misses is also stored (`attain_failures_as_miss`).

## Decision rules built on it (unchanged definitions)
- CAL05, the "simple calibrated classifier": flag if calibrated p >= 0.5.
- COST19, the cost-sensitive Bayes rule for a miss-to-false-flag cost ratio of 19: flag if p >= 1/20.

## What is not claimed
- No finite-sample guarantee for the fitted probabilities, CAL05 or COST19. Whether COST19 meets the target is an empirical outcome in this pool.
- The Platt map is fitted on the calibration clusters and is not adjusted for clustering; its uncertainty is ignored.
- The probabilities are calibrated for the calibration distribution only; under shift they are not.

## Same conditions as the frozen run
Same TEST partition (seed 20260901), same replicate seeds (`SeedSequence([20260902, model, K, i])`), same calibration/evaluation clusters, same metric functions (imported from the frozen runner without modification), same K, 2000 replicates; plus the shifted-evaluation run (critical-visit logit -0.5) and the 100-replicate DEV smoke run.
