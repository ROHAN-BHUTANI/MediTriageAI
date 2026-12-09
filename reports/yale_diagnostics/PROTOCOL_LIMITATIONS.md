# Protocol limitations (Yale)

- **Fixed test set per split:** attainment compares thresholds against one fixed test set per split, not independently resampled test sets. Attainment is therefore a property of (split, pool, test), and the 2,000 replicates are not 2,000 independent trials.
- **Few splits:** 5 frozen splits are too few; 15 total (10 post-hoc) give a standard error of about 0.035 at site C. The 10 extra are exploratory.
- **Criterion looser than target:** the pre-set pass bar was a mean >= 0.88, below the 0.90 promise, and "no split < 0.80" is a noisy minimum. The cross-site "failure" bar of 0.5 was permissive; staying above it does not show the target held.
- **Patient dependence unresolved:** Yale has no patient identifier. Visit-level random splits cannot establish patient-level separation of train/calibration/test; repeat visits could inflate similarity between pool and test, or cause leakage. Reported as unresolved. No claim of patient-level independence.
- **Site structure:** three sites are not three independent hospitals; six directed pairs are not six replications. Site C is also small (5% critical).
- **Critical definition and 5% target** are unreviewed by a clinician.
- **Not tested:** the cluster-aware rule; clinical use.
