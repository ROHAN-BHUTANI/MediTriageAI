# Ablation Report (from `eval_output.json`; macro-F1 at n=1000 unless stated; 10 seeds x 10 draws)

| Ablation | Result | Reading |
|---|---|---|
| Remove outcome head (`ord` vs `ord_out`, same O1) | 0.376 vs 0.372; diff -0.004 (CI -0.005 to -0.002) | outcome supervision does not help triage F1; it raises admission AUROC 0.702 -> 0.756 |
| Remove site thresholds (`ord_out` N0 vs O1) | 0.342 -> 0.372 (+0.030, CI 0.028-0.033) | target thresholds help vs fixed source thresholds |
| Ordinal vs four-class under identical recalibration (`ord`+O1 vs `ce_w`+C1) | +0.016 (CI 0.014-0.018) | small ordinal gain |
| Threshold+scale (O1) vs shift+scale (O3) | +0.002 (CI 0.001-0.003) | negligible |
| Likelihood thresholds (O1) vs prevalence quantile cuts (O2) | -0.086 (CI -0.089 to -0.083) | decisive: simple cutpoints win |
| Class weighting (`ce_w` vs `ce_uw`) | zero-shot 0.388 vs 0.333; after C3 0.477 vs 0.482 | weighting matters only zero-shot |
| Prior shift (BBSE) | hurts 3/4 models zero-shot | not useful here; EM invalid (diagnostics) |
| Calibration sample size (100 -> 10,000) | flat (<=0.01) | no sample-size benefit beyond ~100 |
| Decision rule R2 vs R1 | O1 improves 0.376 -> 0.422, still < C3 | decision rule matters, not the likelihood fit |
Not run: multi-outcome (ICU/mortality), joint multi-site training, graph/tree/transformer variants (excluded by protocol).
