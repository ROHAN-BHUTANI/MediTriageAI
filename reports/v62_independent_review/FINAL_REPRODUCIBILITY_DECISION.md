# Final reproducibility decision

**PARTIALLY REPRODUCIBLE**

Baseline: branch `training-pipeline`, commit `2f0997f`, working tree clean for tracked files; untracked items unchanged (`data/mimic_derived/`, `results/triagesafe/baselines_dev_quick.json`, `reports/prepush/`) plus this review folder. Nothing was amended, committed or pushed; frozen code, results and reports were not edited.

## What withstands independent scrutiny
| Item | Status |
|---|---|
| Order-statistic rules (v6.1/M0, M1, M2, marginal CRC, naive quantile): per-replicate risk and flag rate replayed by independent code | Reproduced exactly (difference 0.0) in 120 replicates per cell, K = 8, 32, 64, both models |
| Primary endpoint (attainment, Wilson CIs) recomputed from raw arrays | Reproduced (earlier audit: difference 4e-7) |
| Paired M1-vs-M0 analysis (rerun of committed script with redirected output; independent McNemar, t and bootstrap checks) | Reproduced; but McNemar is uninformative because M1 dominates M0 by construction |
| Calibration/evaluation separation, split disjointness | Verified |
| Conclusion that v6.1 undershoots 0.90 under hospital-year clustering and M1 (heuristic) raises attainment at a 2-4 point workload cost, one dataset | Supported, with the sensitivity caveat that attainment moves 3-6 points with a 2x change in the ICC estimate and model A sits at the edge of the criterion |
| Literature: Dunn et al. (JASA), Vovk (Machine Learning), Learn then Test, four arXiv preprints | Content verified from arXiv text; publisher metadata for the first two checked via Crossref; LTT venue unconfirmed |

## What does not withstand scrutiny
1. **Platt-based baselines (CAL05, COST19) and Platt Brier/ECE are wrong in the frozen record.** The frozen Newton fit diverges in 1-27% of replicates (up to 27% at K=4, 16% at K=32 for model C). Corrected values differ materially (for example COST19 at K=32, C: attainment 0.84 → 1.00, flag 0.88 → 0.96; Platt ECE 0.127 → 0.040). This affects `V62_BASELINE_COMPARISON.md`, the "calibrated: no" line in `V62_RESEARCH_DECISION.md`, and the baseline fields of three result JSONs. It does not affect the M0/M1 comparison.
2. **Korn and Graubard (1998) could not be accessed** (HTTP 403, not in Crossref): the precedent claimed for M1's effective-sample-size adjustment is UNVERIFIED.
3. The synthetic experiment, the shifted-evaluation run, the metrics formulas and the NHAMCS score file were not independently re-implemented or regenerated.
4. The statements that randomised exact binomial rules are classical and that no triage-specific prior work exists were not verified (no systematic search).

## Decision on the v6.2 research decision
**Unchanged: PROMISING BUT INSUFFICIENT EVIDENCE.** The independent evidence does not show the core conclusion to be wrong; it adds three reasons for caution (the baseline defect, ICC sensitivity, and the verified prior art for the rank rule and for hierarchical calibration), none of which supports an upgrade. The corrected baselines also show that a locally recalibrated cost-sensitive threshold meets the target in this pool at a higher workload, so the claim of a workload advantage for M1 over other practical rules is not established beyond v6.1.

## Recommended follow-ups (not done, not authorised)
1. Fix `platt_fit` (step control or a robust optimiser) in a new versioned file, rerun the baselines, and issue corrected baseline and decision documents as a new commit that supersedes the faulty fields; keep the frozen artefacts for provenance.
2. Obtain Korn and Graubard (1998) through a library or browser session and re-check the M1 description.
3. Build an estimation-aware variant only after the above, and replicate on an authorised second source.

## Files created by this review (untracked)
`reports/v62_independent_review/`: five reports, `verify_v62_independent.py`, `verify_platt_defect.py`, `verification_results.json`, `platt_defect_results.json`, `paired_tests_rerun.json`, `run_log.txt`.
