# Phase 6A final decision

## Decision: **NO-GO** for developing safety-constrained cross-hospital calibration as a new method or novelty claim.
(A narrow CONDITIONAL use is allowed: include the descriptive trade-off and sample-size analysis in the existing diagnostic write-up. No new training.)

## Evidence for the decision
1. **No justified constraint level.** The repo has no clinically or regulatorily justified R_min. The 0.7/0.8/0.9 grid was an illustration. A constraint that cannot be preregistered cannot be tested confirmatorily.
2. **Constraint is a standard operating-point choice with a steep price.** Reverse (MIMIC -> MC-MED, dev, exploratory): floor 0.7 / 0.8 / 0.9 -> macro-F1 0.473 / 0.448 / 0.393 and false escalation 0.27 / 0.39 / 0.57 (prevalence matching: 0.486, 0.145 at recall 0.54). Forward: 0.482 / 0.458 / 0.400 and 0.32 / 0.47 / 0.67.
3. **Small-n failure.** At n=100 (MC-MED) the empirical rule is met in 38% to 52% of draws; the conservative rule meets it but gives macro-F1 0.32 at R=0.8 (below unadapted 0.411), and is infeasible in 77% of draws at R=0.9. At n=300 empirical satisfaction is 31% to 47% for R=0.7 to 0.9.
4. **Critical recall unsupportable.** 37% of n=100 and 3% of n=300 samples contain no Critical case; n=1000 averages 9; a 95% lower bound of 0.8 needs 14 cases with zero misses.
5. **Even at large n the guarantee does not transfer cleanly.** Reverse, n >= 3000: conservative rule satisfied 68% to 97%, not the nominal 95%; sampling-unit mismatch (patient vs visit) explains about half of a ~1 point shift.
6. **Novelty is low.** The repo's `triagesafe/crc.py` already implements CRC for under-triage with a class-conditional guarantee; CRC, LTT and NP classification cover the method; CRS-Triage (arXiv 2608.03862) is an unread nearest competitor.
7. **No pristine data.** Every local cohort partition is exposed; Yale/NHAMCS lack patient IDs. Further results would be exploratory again.

## What the next phase would require (if a safety line were pursued anyway)
- A **justified, preregistered R_min** (and ceiling on false escalation) from clinical stakeholders or published ED-triage guidance, plus a clinically agreed definition of under-triage.
- A **calibration-size rule** driven by the rarest constrained class (at least ~30 Critical cases per draw for R=0.9 with a zero-miss bound; ~3,000 stays in MC-MED-like prevalence), or a pooling/hierarchical approach (not evaluated here).
- **A new independent patient-identified cohort** (or an explicitly new partition not touched by any earlier phase) for confirmation, with patient-level clustering and visit-vs-patient sampling matched between calibration and evaluation.
- **Full-text prior-art check** of CRS-Triage (arXiv 2608.03862), rs-9161309 and CRC/NP-classification triage papers before any novelty claim.
- Explicit authorization from you for any additional data access (for example MIMIC outcome tables) or training.

## Do additional data, approvals, or a new cohort become necessary?
- For any confirmatory claim: **yes, a new independent cohort**.
- For clinical thresholds: **yes, clinical input** (not obtainable from existing data).
- For a descriptive write-up of the findings above: **no**.

## Recommended single next action
Fold the Phase 6A trade-off (Pareto) and sample-size findings, and the Phase 5C/OALD negative result, into the existing diagnostic paper as an exploratory analysis with the stated limitations, rather than starting a new modelling phase. Ask me for it explicitly; I will not start it automatically.

## Verification record (filled at the end of the phase)
See the final response and `git status` below in the session; protected-file hashes were compared to the baseline taken at the start.
