# Phase 6A feasibility report: safety-constrained cross-hospital calibration

Read-only audit, 2026-12-10. No training, no downloads, no installs, no commits. Exploratory throughout (see `DATA_AND_PARTITION_AUDIT.md`).

## Executive verdict
- **Technically feasible, scientifically weak.** A High+Critical recall floor can be imposed with a one-parameter threshold change on frozen scores. The cost is measurable, but this is a standard operating-point choice (Neyman-Pearson / CRC), already implemented in this repository's `triagesafe/crc.py`.
- **Statistically defensible only at n >= ~1000 for High+Critical recall; not at n <= 300; never for Critical recall in MC-MED below ~3000.** The empirical rule misses its own target in most draws; the conservative rule meets it only by escalating far more patients.
- **No clinically justified R_min exists**, so the constraint cannot be preregistered.
- **Novelty is low.** Recommendation: **NO-GO as a method/novelty direction**; a narrow descriptive analysis can be folded into the existing diagnostic write-up (see `PHASE6A_FINAL_DECISION.md`).

## Research question
Can cross-hospital calibration raise four-class ED triage macro-F1 while constraining High+Critical sensitivity (and severe under-triage)? Formulation: max over thresholds of macro-F1 subject to Recall_{High+Critical} >= R_min.

## Data and artifacts
- Existing score files for both transfer directions (MIMIC -> MC-MED, 6 seeds; MC-MED -> MIMIC, 6 seeds used), `ce_uw` and `ord_out` encoders. Target-dev only was used; target-confirm and all sealed/exposed test partitions were not used.
- Per-draw predictions were never saved, so draws were regenerated deterministically from the saved scores. Details and hashes: `DATA_AND_PARTITION_AUDIT.md`.

## Metric definitions (summary)
Severe under-triage = 1 - High+Critical recall (true High/Critical predicted Low/Medium). False escalation = true Low/Medium predicted High/Critical, over true Low/Medium. Critical recall is a different constraint on a different threshold. See `SAFETY_METRIC_AUDIT.md`.

## Feasibility findings (numbers are held-out dev; mean over 6 seeds x 30 draws)
1. **Trade-off is smooth and quantifiable (reverse, ce_uw):** High+Critical recall floor 0.54 (prevalence matching, existing) -> 0.70 / 0.80 / 0.90 changes macro-F1 0.486 -> 0.473 / 0.448 / 0.393 and false escalation 0.145 -> 0.27 / 0.39 / 0.57. Forward: macro-F1 0.485 -> 0.482 / 0.458 / 0.400, false escalation 0.247 -> 0.32 / 0.47 / 0.67.
2. **Unadapted source thresholds are unsafe or dominated:** reverse macro-F1 0.411 at recall 0.62; forward recall 0.21.
3. **Prevalence matching alone lowers high-acuity recall** in reverse (0.62 -> 0.54), as seen in Phase 5C.
4. **Naive empirical constraint:** reverse, satisfied in 16% to 61% of draws at n >= 1000 (n=100: 38% to 52%); forward 83% to 100% at n >= 1000. Bias direction differs between cohorts.
5. **Conservative CP constraint:** satisfied 91% to 99% at n=1000, 68% to 97% at n >= 3000 in reverse; at n=100 it costs macro-F1 (0.32 at R=0.8, below unadapted 0.41) and is infeasible in 77% of draws at R=0.9.
6. **Critical recall:** 0 Critical in 37% of n=100 draws and 3% of n=300 draws (reverse); mean 9 Critical at n=1000. No reliable Critical constraint below ~3000 (27 cases) in MC-MED.
7. A High+Critical floor leaves Critical recall unchanged (0.24 reverse at n=1000).

## False-escalation constraint
Measurable: its denominator (true Low/Medium) has 5,141 to 35,122 stays in reverse dev and 12,624 to 96,230 in forward dev; its estimation error is small (patient-bootstrap CI width about 0.01 on population curves). It is statistically easy to *estimate*, but the trade-off with recall is steep (see Pareto), and there is no justified ceiling. Defensible only as a reported co-metric, not as a second hard constraint (two simultaneous constraints are often jointly infeasible at the High+Critical floors of interest: e.g., recall 0.9 implies false escalation >= 0.57 here).

## Statistical limitations
- Draws share a dev pool (not independent); 6 trainings per encoder; bootstrap is conditional on frozen scores and resamples patients; seed variance is reported separately (small relative to calibration variance).
- Calibration used one stay per patient; evaluation is visit-weighted: a documented ~1 point recall shift in reverse (partly explained).
- Source ESI is nurse-assigned and noisy; no outcome-based safety anchor beyond admission.
- Phase 5C artifacts lack per-draw outputs and confusion matrices.

## Novelty (summary)
Low. Same formulation exists in-repo (`triagesafe/crc.py`) and in general methods (CRC, LTT, NP classification). CRS-Triage (arXiv 2608.03862) is UNVERIFIED and overlaps selective triage on the same two datasets. See `NOVELTY_AND_PRIOR_ART_AUDIT.md`.

## Go/no-go
**NO-GO** for a new safety-constrained calibration method or paper line. **Conditional use:** report the Pareto and sample-size analysis as a limitation/diagnostic section of the existing study. See `PHASE6A_FINAL_DECISION.md`.
