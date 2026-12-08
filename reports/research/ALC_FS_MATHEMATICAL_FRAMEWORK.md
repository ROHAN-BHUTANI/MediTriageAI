# ALC-FS: mathematical framework (provisional name, not an established algorithm)

Status labels: THEORETICALLY ESTABLISHED = derived below and checked by simulation tests in `tests/test_alc_fs.py`;
EMPIRICALLY SUPPORTED = observed in `results/triagesafe/alc_fs.json`; see the results section of the paper for numbers.

## 1. Statistical target

Setting: a source-trained model gives a critical score S (here P(ESI 1) + P(ESI 2)). A visit is **critical** if its ESI is 1 or 2.
Rule: flag a visit for escalation if S >= t. For a target hospital with score distribution F among critical visits:

    R(t) = P(S < t | critical)          (critical under-triage risk; denominator = critical visits only)

This is the miss rate among critical patients. It is *not* the share of all visits that are mis-triaged, and it is *not* the usual
conformal coverage of a label set. Ordinary split-conformal **coverage** for a set predictor does not bound R(t); the bound requires
calibrating on the critical class (Conformal Risk Control with a one-sided loss, equivalently a class-conditional rank rule).

Two different guarantees can be asked for:

* **Marginal (average) guarantee:** E[R(T)] <= alpha, expectation over the calibration draw. This is what split CRC gives.
* **Training-conditional (PAC) guarantee:** P(R(T) <= alpha) >= 1 - delta over the calibration draw. This says the *deployed* threshold is safe with
  probability 1 - delta, which is what a hospital that calibrates once actually needs.

## 2. The rule and its exact guarantee (THEORETICALLY ESTABLISHED)

Calibration data: scores s_1..s_n of n labelled critical visits from the target site, exchangeable with future critical visits there.
Let s_(1) <= ... <= s_(n) and use T = s_(r) (flag if S >= T). Then R(T) = F(s_(r)-).

For continuous F, F(s_(r)) ~ Beta(r, n - r + 1) (probability integral transform and order statistics), hence

    P(R(T) <= alpha) = I_alpha(r, n - r + 1) = P(Bin(n, alpha) >= r).

* The rank is chosen as r*(n, alpha, delta) = largest r with P(Bin(n, alpha) >= r) >= 1 - delta (0 means: no safe threshold, flag everyone / defer).
* Equivalently, T = s_(k+1) with k = r - 1 observed calibration misses is allowed iff the one-sided Clopper-Pearson bound
  U(k, n, delta) = BetaInv(1 - delta; k + 1, n - k) <= alpha. The two are the same inequality (I_alpha(k+1, n-k) >= 1 - delta).
* With ties the guarantee stays valid (conservative), because P(S < s_(r)) is then at most the continuous value.
* **No threshold-search penalty:** T is a single data-driven order statistic, so no union bound over a grid is needed; the guarantee is exact, not asymptotic.
* **Minimum sample size (zero observed misses, r = 1):** U(0, n, delta) = 1 - delta^(1/n) <= alpha gives

      n_min = ceil( ln(delta) / ln(1 - alpha) ).

  Examples: alpha = 0.05, delta = 0.10 -> 45 critical calibration visits; delta = 0.05 -> 59; alpha = 0.10, delta = 0.10 -> 22.
  Below n_min the rule returns "flag everyone", which is trivially safe.
* **Marginal rule for comparison:** split CRC picks k with (k + 1)/(n + 1) <= alpha, i.e. r ~ alpha (n + 1). Then R(T) ~ Beta(r, n - r + 1) has mean r/(n + 1) <= alpha
  but P(R(T) <= alpha) is only about one half (the Beta median is near its mean). So the average guarantee holds while the individual deployed threshold exceeds the target in
  roughly half of calibration draws. Tests: `test_marginal_rule_controls_mean_but_not_high_probability`.

## 3. Sample-size planning in visits (THEORETICALLY ESTABLISHED, given exchangeable visits)

The count of critical visits among m random visits is Bin(m, pi), pi = critical prevalence at the target. Because the guarantee holds conditionally on the realised n,
planning only needs n >= n_min with probability 1 - gamma:

    m* = min { m : P(Bin(m, pi) >= n_min) >= 1 - gamma }.

(`triagesafe.alc_fs.visits_needed`.) Prevalence matters: at the same alpha and delta a site with 19% critical visits needs roughly twice as many local visits as one with 39%.

## 4. Assumptions and where they can fail

1. **Exchangeability of calibration and deployment critical visits at the target site.** A random sample of the target population in the same period satisfies it. It fails under
   temporal drift after calibration, a change in case mix, or calibrating on a convenience subset (e.g. only daytime visits).
2. **Independence across units.** Several visits of one patient, or visits within one hospital, are dependent. The proof needs independent units: sample one visit per patient (done
   for MC-MED here) or treat the cluster as the unit. Cluster-level draws on NHAMCS (hospital-year units) test the sensitivity empirically; there is no formal guarantee there.
3. **Correct critical labels.** Label noise in ESI (inter-rater variability) shifts R(t); the guarantee is about the recorded label, not the clinically true one.
4. **Fixed model.** The score function must not be trained on the calibration visits.
5. **Score ties** only add conservatism.
6. **Distribution shift handling.** The rule needs no knowledge of the shift as long as the calibration sample comes from the target. Label-free methods (importance weighting) were
   tried earlier and did not help (see paper); they are not part of the guarantee.

## 5. What is and is not novel (honest scope)

The order-statistic / binomial tolerance-bound construction is classical (Wilks tolerance limits; Vovk 2012 training-conditional conformal; Angelopoulos and Bates conformal risk
control and Learn-then-Test). The framework name ALC-FS is only a label. The contribution claimed is the **application and quantification**: the n_min planning rule in critical visits and
visits, and an empirical comparison of source, naive, marginal and PAC rules for ESI 1-2 under-triage across two independent hospitals and one national survey. A formal proof of
novelty is not claimed; five literature rounds found no ESI cross-site study using this planning rule, which is not proof of absence.
