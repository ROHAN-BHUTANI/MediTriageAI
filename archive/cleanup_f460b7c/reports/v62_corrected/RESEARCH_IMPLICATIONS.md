# Research implications of the Platt correction

## Conclusions that remain valid (not touched by the defect)
- All order-statistic results: v6.1 attains only 0.86 (C) and 0.79 (A) at K = 32; the design-effect rule M1 attains 0.93 and 0.89; M2 defers below about 45 clusters; marginal and naive rules are far below target. These never used the Platt fit.
- The paired M1-vs-v6.1 analysis (M1 dominates by construction; cost +2.3 to +3.9 flag-rate points).
- The synthetic clustered study and the shifted-evaluation results of the order-statistic rules.
- The ICC sensitivity finding (attainment moves 3-6 points when the ICC estimate halves or grows by half).
- The v6.2 decision: **PROMISING BUT INSUFFICIENT EVIDENCE**. Nothing in the corrected results supports an upgrade, and nothing refutes the existing conclusion.

## Conclusions to withdraw or revise
1. **"Calibrated: no" (V62_RESEARCH_DECISION)** is withdrawn. The raw score is poorly calibrated (ECE 0.27 at C, K = 32), but locally recalibrated Platt probabilities have ECE about 0.04 and Brier 0.139 (raw 0.229). The frozen 0.127 and 0.210 came from diverged fits.
2. **Platt/cost-sensitive baseline rows** in `V62_BASELINE_COMPARISON.md` are replaced by the corrected table: COST19 at C, K = 32 attains 1.00 (not 0.84) and flags 96% (not 88%); CAL05 flags 5% (not 12%) and still attains 0.
3. The statement that the simple calibrated classifier has sensitivity 0.14 is nearly right (corrected about 0.13), but its flag rate and Platt metrics were wrong.
4. The shifted-run baseline numbers (for example COST19 0.81 at C, K = 32) are replaced (0.97).
5. Any implication that the cost-sensitive baseline fails to meet the target is withdrawn: after correction it meets it for K >= 16 in this pool.

## What the correction changes about the research story
- A recalibrated cost-sensitive threshold (flag if p >= 0.05) is a strong, simple competitor for **attainment**: 0.96-1.00 at K >= 16, sensitivity 0.99. It pays with workload: 95-97% of visits flagged versus 88-91% for M1 and 84-88% for v6.1, a gap of +3.5 to +8 points against M1.
- So M1 is not the only way to reach the target here, and it is not dominated either: it flags fewer visits but attains less (0.93-0.94 vs 0.98-1.00). The efficient frontier between these rules was not mapped (no matched-workload comparison was run).
- Still true: all rules that meet the target flag most visits at NHAMCS, the model is weak, and no finite-sample guarantee applies to COST19 or to M1.

## Implications for novelty and readiness
No new novelty is gained. The honest contribution remains an empirical, single-dataset comparison with verified prior art for the rank rule, hierarchical calibration and effective-sample-size ideas (Korn and Graubard still unverified). A manuscript that reports baselines must use the corrected table.

## What this does not establish
No finite-sample guarantee for the corrected baseline; no proof for the design-effect heuristic; no second-site, temporal or clinical validation; not publication-ready.
