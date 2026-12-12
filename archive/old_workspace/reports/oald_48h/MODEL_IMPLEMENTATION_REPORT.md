# Model Implementation Report
Code: `experiments/oald_v1/` (`build_outcomes.py`, `oald_train.py`, `oald_eval.py`, diagnostics). Outputs local in `results/oald_v1/` (git-ignored; MIMIC-derived, never upload).
- Encoder: two-tower concat MLP (385-d text incl. missing flag; 17-d vitals/flags/other; hidden 256; dropout 0.2); mask augmentation (vital drop 0.15, text drop 0.10); Adam lr 2e-3, batch 1024, <=15 epochs, patience 3 on source-val loss; no tuning.
- Variants: `ce_w`, `ce_uw`, `ord` (scalar latent s, ordered thresholds via softplus increments, kappa=1 source), `ord_out` (+ admission head sigmoid(alpha*s+beta), lambda 0.5, alpha>0).
- Target adaptation on frozen s: O1 (3 thresholds + kappa, N(0,4) prior on shifts/log-scale), O3 (shift+scale), O2/C3 (prevalence quantile cutpoints on s with pooled unlabeled target-dev scores), C1 (temperature+bias), BBSE.
- Identifiability: scale fixed by kappa_source=1; shift/scale vs distribution shift not identifiable without target labels (assumption, not tested).
- Training only on MC-MED; MIMIC forward passes only. 40 runs completed (4 x 10 seeds). A 20-epoch smoke run (seed 100) was discarded before the final config.
- Known limitations: one source site (site thresholds fit only at calibration), frozen MiniLM, admission-only outcomes, bootstrap resamples 1000 patient blocks (not individual patients).
