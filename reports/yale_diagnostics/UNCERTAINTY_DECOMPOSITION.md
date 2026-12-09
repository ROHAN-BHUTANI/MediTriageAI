# Uncertainty decomposition (site C, n=360)

Three layers, from `results/yale_diagnostics/site_c_diag.json`:

1. **Calibration-draw variability (within a split).** sd of the test miss rate across the 2,000 draws is 0.005-0.011 and the threshold sd is 0.007-0.014 on the score scale. Draws with replacement (sensitivity only, not a valid substitute) give slightly lower attainment (0.845 vs 0.881), as expected from added variance.
2. **Test-set sampling.** Binomial SE of the miss rate about 0.0065 (about 1,100 test critical visits). Bootstrapping the test set lowers mean attainment 0.881 -> 0.856 and shows the 0.90 boundary is within noise.
3. **Split-level variability (pool and test realization).** The dominant layer. Between-split sd of attainment is 0.136 (range 0.52-0.996) while pool-relative attainment is 0.955 +/- 0.004. Test-vs-pool 5% quantile gap correlates 0.83 with attainment.

Consequence: the Wilson intervals reported in the primary analysis describe layer 1 only. Layers 2 and 3 are not in them. The honest uncertainty is the between-split spread: 15 splits give 0.881 with SE about 0.035.
