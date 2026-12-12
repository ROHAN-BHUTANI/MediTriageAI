# Phase 6A: Calibration feasibility (existing predictions, target-dev only)

**Exploratory. No training. Target-confirm untouched.** All numbers come from the saved score files (6 seeds, ce_uw and ord_out encoders), recomputed with a read-only script (`phase6a_analysis.py`, hash 329af5f5, appended below in outline). Evaluation set for each calibration draw = the patient-disjoint remainder of target-dev (reverse: ~28k to 30k patients; forward: ~75k to 85k). 30 calibration draws per (seed, n); draws 0 to 9 are identical to Phase 5C / OALD draws, draws 10 to 29 are new. Seeds x draws = 180 runs per cell per encoder. Draws within a seed share the same dev pool, so they are not independent.

## 1. Rules evaluated (defined before looking at results; R values are an illustrative grid, NOT clinically justified)
- `fixed`: source thresholds, no calibration (n=0, full dev).
- `prev`: Phase 5C prevalence-matched cutpoints (existing method).
- `tempbias`: Phase 5C temperature + 3 biases (ce_uw only; refit per draw).
- `consR` (R = 0.7, 0.8, 0.9): choose the Medium|High cutpoint t2 as the empirical order statistic so that sample High+Critical recall >= R (m = floor((1-R) n_HC) misses allowed). t1, t3 stay at the prevalence-matched values (kept ordered).
- `cpR`: same, but require the one-sided 95% Clopper-Pearson lower bound on recall >= R. "Infeasible" = no t2 can meet this at the sample's n_HC (needs about 9 / 14 / 29 High+Critical cases with zero misses for R = 0.7 / 0.8 / 0.9).
- `critcons0.8`: the same empirical rule for Critical recall >= 0.8 on t3 (undefined if the sample has no Critical case).
Macro-F1-optimised cutpoints (Phase 5C `mf1`) were not re-run; Phase 5C already showed them to be worse than prevalence matching.

## 2. Case counts in calibration samples (30 draws x dev)
Reverse (MIMIC -> MC-MED; Critical is 0.82% of stays):
| n | Critical mean / min / p5 | draws with 0 Critical | High+Crit mean / min | share n_HC < 29 | share n_Crit < 14 |
|---|---|---|---|---|---|
| 100 | 1.0 / 0 / 0 | 0.37 | 25 / 15 | 0.77 | 1.00 |
| 300 | 3.4 / 0 / 1 | 0.03 | 69 / 53 | 0.00 | 1.00 |
| 1000 | 9.0 / 2 / 4 | 0.00 | 242 / 219 | 0.00 | 0.90 |
| 3000 | 27.0 / 21 / 21 | 0.00 | 713 / 682 | 0.00 | 0.00 |
| 10000 | 90.7 / 71 / 78 | 0.00 | 2368 / 2273 | 0.00 | 0.00 |

Forward (MC-MED -> MIMIC; Critical is 5.7% of stays):
| n | Critical mean / min / p5 | draws with 0 Critical | High+Crit mean / min | share n_HC < 29 | share n_Crit < 14 |
|---|---|---|---|---|---|
| 100 | 6.0 / 2 / 2 | 0.00 | 40 / 31 | 0.00 | 1.00 |
| 300 | 19.5 / 12 / 13 | 0.00 | 118 / 107 | 0.00 | 0.07 |
| 1000 | 63.0 / 43 / 52 | 0.00 | 391 / 356 | 0.00 | 0.00 |
| 3000 | 183 / 161 / 162 | 0.00 | 1174 / 1129 | 0.00 | 0.00 |
| 10000 | 618 / 583 / 586 | 0.00 | 3927 / 3848 | 0.00 | 0.00 |
(High-only counts are in the JSON: reverse High is about 96% of the High+Critical cases at every n.)

## 3. Pareto: macro-F1 vs high-acuity recall vs false escalation (population view on dev)
t1 and t3 prevalence-matched on full dev, t2 swept so High+Critical recall hits each target; 95% CI = patient-level bootstrap (200 resamples), mean over 6 seeds. This is a descriptive operating curve on frozen scores, not a calibrated procedure.

Reverse, ce_uw (ord_out is within 0.003 to 0.011 macro-F1; slightly worse at high recall):
| target HC recall | macro-F1 [95% CI] | HC recall | false escalation | escalation PPV |
|---|---|---|---|---|
| 0.50 | 0.486 [0.474, 0.494] | 0.500 | 0.124 | 0.558 |
| 0.60 | 0.485 [0.473, 0.493] | 0.600 | 0.186 | 0.502 |
| 0.70 | 0.473 [0.462, 0.482] | 0.700 | 0.270 | 0.447 |
| 0.80 | 0.448 [0.437, 0.457] | 0.800 | 0.386 | 0.393 |
| 0.90 | 0.393 [0.382, 0.402] | 0.900 | 0.574 | 0.329 |
| 0.95 | 0.323 [0.313, 0.331] | 0.950 | 0.747 | 0.284 |
| prevalence-matched (existing) | 0.486 [0.474, 0.494] | 0.536 | 0.145 | 0.536 |
| fixed source thresholds (held-out dev) | 0.411 | 0.620 | 0.206 | n/a |

Forward, ce_uw:
| target HC recall | macro-F1 [95% CI] | false escalation | escalation PPV |
|---|---|---|---|
| 0.50 | 0.476 [0.473, 0.479] | 0.169 | 0.654 |
| 0.60 | 0.484 [0.482, 0.488] | 0.236 | 0.620 |
| 0.70 | 0.482 [0.480, 0.486] | 0.324 | 0.581 |
| 0.80 | 0.458 [0.456, 0.462] | 0.466 | 0.524 |
| 0.90 | 0.400 [0.398, 0.404] | 0.673 | 0.462 |
| 0.95 | 0.358 [0.356, 0.362] | 0.793 | 0.435 |
| prevalence-matched | 0.485 [0.482, 0.488] | 0.247 | 0.615 (HC recall 0.615) |
| fixed source thresholds | 0.334 | 0.037 | HC recall 0.210 |

Reading the Pareto:
- Raising the floor from about 0.54 (prevalence matching) to 0.70 costs about 0.013 macro-F1 in reverse and 0.003 in forward, but raises false escalation (reverse 0.145 -> 0.270, forward 0.247 -> 0.324).
- 0.80 costs 0.04 macro-F1 and false escalation 0.386; 0.90 costs 0.093 (reverse) and 0.085 (forward) macro-F1 and pushes false escalation to 0.57 (reverse) and 0.67 (forward) (more than half of Low/Medium patients escalated).
- Fixed source thresholds are Pareto-dominated in reverse (macro-F1 0.411 at recall 0.62, versus 0.473 at 0.70). In the forward direction they are catastrophic (High+Critical recall 0.21).
- Critical recall is not constrained by these curves (0.21 reverse, 0.38 forward): constraining High+Critical recall does not constrain Critical recall.
- Net: the macro-F1-vs-safety trade-off is real and measurable, but a floor of 0.7 to 0.8 means escalating 27% to 47% of non-high-acuity patients.

## 4. Can a recall constraint be estimated and met from a calibration sample? (held-out dev remainder; mean over 6 seeds x 30 draws)
Reverse, ce_uw, High+Critical recall. "sat" = share of feasible draws whose held-out recall >= R. HC mean (p5) = held-out recall mean and 5th percentile; sd = draw-to-draw SD within seed.
| n | rule | infeasible | sat | HC recall mean (p5) | draw sd | macro-F1 | false esc. |
|---|---|---|---|---|---|---|---|
| 100 | cons0.7 | 0 | 0.38 | 0.678 (0.544) | 0.088 | 0.454 | 0.262 |
| 100 | cp0.7 | 0 | 0.98 | 0.854 (0.731) | 0.067 | 0.395 | 0.501 |
| 100 | cons0.8 | 0 | 0.44 | 0.784 (0.651) | 0.075 | 0.429 | 0.382 |
| 100 | cp0.8 | 0 | 0.96 | 0.926 (0.821) | 0.058 | 0.324 | 0.692 |
| 100 | cons0.9 | 0 | 0.52 | 0.886 (0.761) | 0.066 | 0.368 | 0.578 |
| 100 | cp0.9 | **0.77** | 0.93 | 0.962 | 0.037 | 0.281 | 0.809 |
| 300 | cons0.8 | 0 | 0.31 | 0.772 (0.686) | 0.054 | 0.444 | 0.358 |
| 300 | cp0.8 | 0 | 0.91 | 0.861 (0.787) | 0.043 | 0.405 | 0.500 |
| 1000 | cons0.7 | 0 | 0.36 | 0.690 (0.648) | 0.028 | 0.470 | 0.261 |
| 1000 | cp0.7 | 0 | 0.91 | 0.738 (0.692) | 0.030 | 0.461 | 0.312 |
| 1000 | cons0.8 | 0 | 0.32 | 0.790 (0.749) | 0.029 | 0.447 | 0.376 |
| 1000 | cp0.8 | 0 | 0.93 | 0.836 (0.797) | 0.027 | 0.428 | 0.446 |
| 3000 | cons0.8 | 0 | 0.30 | 0.790 (0.759) | 0.016 | 0.450 | 0.375 |
| 3000 | cp0.8 | 0 | 0.89 | 0.818 (0.791) | 0.015 | 0.440 | 0.414 |
| 10000 | cons0.8 | 0 | 0.21 | 0.792 (0.773) | 0.011 | 0.449 | 0.377 |
| 10000 | cp0.8 | 0 | 0.72 | 0.807 (0.788) | 0.011 | 0.444 | 0.397 |
(ord_out rows are similar: see JSON/summary; e.g. n=1000 cons0.8 sat 0.45, HC 0.797; cp0.8 sat 0.96.)

Forward, ce_uw: the empirical rule is satisfied in 56% to 62% (n=100), 59% to 66% (300), 83% to 89% (1000), 94% to 98% (3000), 99% to 100% (10000) of draws; cp rules reach 96% to 100% satisfaction at all n, with false escalation 0.40 to 0.88 and macro-F1 0.31 to 0.47 depending on n and R.

Findings:
1. **Naive empirical constraint is not a guarantee.** In reverse, `consR` held-out recall averages 0.0 to 1.2 points below R at n >= 1000 (largest at R=0.7) and meets R in only 16% to 61% of draws (21% at n=10000, R=0.8). In forward, it overshoots (satisfied 83% to 100% at n >= 1000). Direction and size of this bias depend on cohort.
2. **Likely cause (partly tested):** calibration draws take one stay per patient while the held-out set contains all stays of held-out patients (mean 1.75 stays per patient in reverse, 2.09 in forward), so evaluation is visit-weighted and calibration is patient-weighted. A quick check (reverse, ce_uw, R=0.7, n=3000/10000) gave held-out recall 0.688 on all stays vs 0.695 on one stay per patient (target 0.70): the visit-weighting explains about half the 1.2-point shortfall; the remaining ~0.5 points is unexplained and I have not isolated it. The point stands: sampling unit and exchangeability decide whether a recall bound transfers.
3. **The conservative (Clopper-Pearson) rule buys satisfaction with large cost at small n.** At n=100, cp0.8 reaches 96% satisfaction but its held-out recall is 0.93 and false escalation 0.69, with macro-F1 0.324 (below the unadapted source thresholds, 0.411). At n=100 and R=0.9, the rule is infeasible in 77% of draws (n_HC too small). At n >= 3000 the cost shrinks (cp0.8: macro-F1 0.44, false escalation 0.41) but satisfaction in reverse is still only 72% to 89% for R=0.8 and 68% to 84% for R=0.7 (nominal 95% not achieved), consistent with finding 2.
4. **Variability.** Draw-to-draw SD of held-out High+Critical recall: 0.037 to 0.088 at n=100, 0.026 to 0.062 at n=300, 0.016 to 0.033 at n=1000, 0.007 to 0.016 at n >= 3000 (reverse). Between-seed SD (different encoder training seeds, frozen per seed) is small (0.001 to 0.007 for the constrained and prevalence rules, 0.015 to 0.018 for `fixed` and `tempbias`), so most variance at small n is calibration-sample variance, not model variance. Model-training uncertainty is not otherwise characterised: only 6 trainings per encoder.
5. **Critical-recall constraint.** `critcons0.8` is undefined in 37% of reverse draws at n=100 and 3% at n=300. When defined, held-out Critical recall at n=100 averages 0.646 (target 0.8) in reverse; at n=1000, where the sample holds 9 Critical cases on average, the held-out Critical recall is 0.78 on average but the threshold is set by about 9 events; a Clopper-Pearson lower bound of 0.8 needs 14 Critical cases with no misses (29 for 0.9). 90% of draws at n=1000 and 100% at n <= 300 have fewer than 14 Critical cases in reverse; the one-sided bound is infeasible for them. Forward has at least 43 Critical cases from n=1000 and at least 12 from n=300 (7% of n=300 draws are below 14), so the bound is mostly feasible there from n=300.
6. **A High+Critical floor does not fix Critical recall.** Under `consR`, Critical recall stays at the `prev` value (e.g., 0.24 in reverse at n=1000).

## 5. Verdicts by size (reverse direction, where Critical is rare)
| n | High+Critical constraint | Critical constraint |
|---|---|---|
| 100 | not meaningfully estimable (empirical rule satisfied about 40%; conservative rule costs macro-F1 below source thresholds and is infeasible at R=0.9) | not estimable (0 to 2 cases; 37% of draws have none) |
| 300 | estimable only loosely (draw sd 0.04 to 0.06; empirical rule 31% to 47% satisfied) | not estimable (3.4 cases) |
| 1000 | estimable (draw sd about 0.03); conservative rule keeps macro-F1 0.43 to 0.46 at R=0.7 to 0.8, but satisfaction 91% to 93%, below nominal | not estimable (9 cases) |
| 3000 | estimable (sd about 0.015) | marginal (27 cases; wide interval) |
| 10000 | estimable (sd about 0.01), residual bias remains | feasible only with about 90 cases; interval still wide |
In the forward direction (higher Critical prevalence), n >= 1000 is workable for both, but a different cohort, not a transferable property.

## 6. Limits of this analysis
- Dev-internal validation on exposed cohorts; no pristine confirmation exists.
- Calibration draws are not independent (shared dev pool); satisfaction rates carry draw correlation.
- Bootstrap CIs in section 3 are conditional on frozen scores and resample dev patients only; they do not include training-seed variance (6 seeds, reported separately) nor selection of R.
- Phase 5C `results.json` CIs resample confirm patients; Phase 6A did not touch confirm.
- A single partition scheme (patient split, one stay per patient) was evaluated; I did not test alternative clustering.

## Appendix: analysis script outline
Read-only; for direction in {reverse, forward}: load dev indices (same RNG seeds as 5C/OALD), slice scores `d[key][devix]`, build draws with `default_rng(1000*dr+n)` exactly as in 5C, fit rules on the draw, evaluate on dev patients not in the draw; Pareto via patient-multinomial bootstrap (200 resamples). Script: `C:/Users/bhuta/AppData/Local/Temp/claude/592175f6df7d8586/5ab50406-f9fb-47f9-9df7-32545bde3ce1/scratchpad/phase6a_analysis.py` (outside the repo; ask if you want it copied into `experiments/`). Raw output tables: same folder, `tables.md`, `phase6a_out_reverse.json`, `phase6a_out_forward.json`.
