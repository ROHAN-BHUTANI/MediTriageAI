# v6.2 research decision

**PROMISING BUT INSUFFICIENT EVIDENCE**

## Answer to the final question
Does the extension give a statistically credible improvement in triage safety and decision efficiency over v6.1, while calibrated, reproducible and robust under shift?

- **Safety: partly yes.** On cluster-disjoint evaluation of NHAMCS hospital-years, v6.1 attains the 0.90 target in only 0.86 (model C, K = 32; Wilson 0.84-0.87) and 0.79 (model A) of draws. The design-effect variant (M1) reaches 0.93 (0.91-0.94) for model C and meets the pre-specified criterion, but only 0.89 for model A (K = 32), so the criterion is met for one of two models.
- **Efficiency: no.** The safety gain costs 2.4-3.9 more points of visits flagged, M1 never lowers workload, and every safe rule flags 84-100% of visits.
- **Calibrated: no.** The raw score has ECE 0.27 on held-out clusters; Platt scaling halves it but a calibrated 0.5 cutoff has sensitivity 0.14.
- **Reproducible: yes within this repository** (seeded, manifests, exact replay by a second implementation).
- **Robust under shift: no.** A -0.5 logit shift of critical visits breaks every rule (M1 0.38 at K = 32). Not claimed.

## Why not a stronger label
1. **Novelty is low.** Subsampling (Dunn et al.), effective-sample-size Clopper-Pearson (Korn and Graubard), training-conditional validity (Vovk) and Learn-then-Test are existing tools. M1 is a heuristic combination without a proof.
2. **Evidence is one dataset.** One national survey with ESI-like labels, one cluster pool; MC-MED was not used (credentialed data, no authorization given in this brief), so there is no second hospital replication, no temporal test, no subgroup analysis.
3. **A post-hoc design amendment** (restricting K) was made after a DEV smoke run.
4. **No guarantee.** Validity is empirical and sensitive to the estimated intraclass correlation at small K.

## Why not a lower label
The v6.1 shortfall is established out of sample with a pre-registered criterion, the proposed correction restores attainment on the primary model in real and simulated data, the price is quantified, and the implementation was independently replayed with zero discrepancy. This is a defensible, modest, applied finding.

## Comparison with v6.1
Better on validity under hospital-year clustering (0.93 vs 0.86 at K = 32, model C), worse on workload (+2.4 points), identical in assumptions otherwise. It is a corrected operating rule, not a new method.

## What is needed to upgrade
1. Authorised second real source (for example MC-MED via its own approval) and cluster-level replication.
2. Temporal and new-hospital splits with a field to define them.
3. Either a proof or a conservative, estimation-aware variant (for example a confidence upper bound on the ICC) that meets the criterion for both models; a cluster-bootstrap or Dunn et al. repeated-subsampling arm at matched workload.
4. A literature search beyond screening grade to settle novelty.
5. Clinician review of the critical definition and the 5% target; the model should also be improved before workload claims are meaningful.
6. A v6.2 manuscript, regenerated tables and a result-to-paper audit (not done).

No commit or push was made. Everything is untracked: `reports/v62/`, `triagesafe/v62/`, `scripts/v62/`, `tests/test_alc_fs_c.py`, `results/v62/`.
