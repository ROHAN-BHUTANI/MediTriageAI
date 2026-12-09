# Yale ED replication protocol (FROZEN before any outcome is computed)

Frozen date: 2026-12-09. Supersedes `reports/v62_corrected/REPLICATION_PROTOCOL_DRAFT.md`, which assumed many clusters.

## Data
Yale `yaleemmlc/admissionprediction` (5v_cleandf, 560,486 visits, 3 sites A/B/C, no patient ID, no dates beyond month/day/hour-bin). Public, downloaded with user approval; raw data are not committed. Visits with missing ESI (2,457) are dropped. Critical = ESI 1-2 (same definition as the NHAMCS study; the definition and the 5% target are unreviewed research assumptions).

## What this can and cannot test
Only 3 sites exist, so the cluster-aware rules (K >= 16) are NOT testable here and are not claimed. Two tests only:
1. Within-site, visit-level (exchangeable) calibration: does the v6.1 rule attain P(R <= 0.05) >= 0.90 when calibration and test visits come from the same site and are randomly split? This is the setting where the finite-sample result should hold, so failure would indicate a bug or a violated assumption (e.g. repeat visits by the same patient, which cannot be checked without a patient ID).
2. Cross-site transfer: calibrate at one site and evaluate at another (6 ordered pairs), and calibrate on the pooled other two sites. Expectation: attainment fails when sites differ; this is a failure-mode demonstration, not a method.

## Model and splits
- Score S = P(critical) from a pooled-site HistGradientBoostingClassifier (sklearn defaults except max_iter=200, learning_rate=0.1, random_state=seed, early_stopping=False). Features: age, gender, arrivalmode, arrivalhour_bin, arrivalday, arrivalmonth, triage vitals (hr, sbp, dbp, rr, o2, o2 device, temp) and all `cc_*` columns. Site and disposition are excluded (disposition is post-triage).
- Visits are split per site, stratified by site, by seeded permutation into train 40% / calibration 30% / test 30%. Split seeds: 20261001..20261005 (5 independent splits, all reported; none dropped).
- Training sees train visits only. No threshold is tuned on test visits.

## Rules (frozen, unchanged from v6.1)
alpha = 0.05, delta = 0.10. v6.1 = `triagesafe/alc_fs.py::pac_threshold`. Baselines: `marginal_threshold` (marginal CRC), `naive_threshold` (empirical 5% quantile of calibration critical scores).

## Experiments
- Test 1: for each site and calibration size n in {45, 90, 180, 360} critical visits, 2000 replicates drawing n critical scores without replacement from that site's calibration pool; R = share of the site's test critical visits with S < t. Seeds `SeedSequence([20261002, split_seed, site_index, n])`.
- Test 2: for each ordered pair (source -> target) and for pooled-others -> target, n = 360 critical draws from the source calibration pool (2000 replicates), evaluated on the target test critical visits; plus the full-pool threshold. Same seeding scheme with a distinct tag.
- Reported: attainment = share of replicates with R <= 0.05 with Wilson 95% CI, mean R, 95th percentile R, flag rate over all test visits of the target, critical count, AUROC of S per site. Replicates resample one fixed pool, so Wilson intervals describe Monte-Carlo error only; split-to-split spread is reported across the 5 splits.

## Pre-set success / failure criteria
- Test 1 "supported" if, at every site and every n >= 45, mean attainment over the 5 splits >= 0.88 (the 0.90 target less 0.02 allowance for the finite test set) and no split below 0.80. Otherwise "not supported" and reported as such.
- Test 2 is descriptive: report attainment and miss rate; "failure demonstrated" if attainment < 0.5 for at least one pair.
- Any bug fix after seeing results is disclosed and the original output kept.

## Interpretation limits stated in advance
Empirical attainment, not a guarantee; one public three-site dataset; no patient ID so repeat-visit dependence is unchecked; not clinical validation; does not test the cluster-aware rule.
