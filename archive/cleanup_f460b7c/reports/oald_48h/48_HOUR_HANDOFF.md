# 48-Hour Handoff
## Done (all uncommitted; nothing pushed)
Inventory, cleanup (35 cache dirs), exposure audit, outcome harmonization, Stage-1 diagnostics, frozen protocol, implementation, 4x10 training, evaluation, ablations, prior-art check. All in `reports/oald_48h/`, code in `experiments/oald_v1/` (note: `experiments/` and `results/` are git-ignored).
## Bottom line
- Ranking transfers (c-index ~0.74-0.76); ~58% of the external F1 drop is threshold-recoverable, ~33% true ranking loss.
- The proposed OALD full model **failed**: macro-F1 0.372 vs 0.482 for a simple prevalence-matched cutpoint baseline (CI excludes 0), with worse under-triage. Outcome supervision raises admission AUROC (0.70 -> 0.76) but not triage F1. Per protocol, no method swap. Report as a negative result; keep the existing empirical paper.
- Defensible message: for cross-hospital triage, simple label-prevalence cutpoint recalibration recovers most of the gap; likelihood-fitted site thresholds do not beat it.
## Your decisions
1. Authorize (or not) obtaining MIMIC-IV hosp/icu tables to harmonize ICU/mortality.
2. Whether to run a pre-declared follow-up where thresholds are fit to maximize macro-F1 (post-hoc w.r.t. this protocol; label it exploratory).
3. Approve fixing the QA-MoE citation in `07` and the "sealed MIMIC test" wording in docs/memory.
4. Run `python -m pytest -q` (post-cleanup check unconfirmed). Archive review of `scratch/`, `pod_upload/`, etc.
5. Before submission read full texts of CRS-Triage (arXiv 2608.03862), Research Square rs-9161309, Jung 2026; TIER-MoE unverified.
