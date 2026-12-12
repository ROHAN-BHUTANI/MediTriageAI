# Phase 6A: Novelty and prior-art audit

**Verification status.** No web verification was done in this phase. Entries come from (a) the project's own earlier prior-art table (`reports/oald_48h/NOVELTY_AND_LIMITATIONS.md`, abstract-level, produced by a subagent; several items UNVERIFIED) and (b) widely known methods that I cite from memory without re-checking titles, venues or numbers. Everything marked UNVERIFIED must be read at full text before any claim is made.

## 1. Project's own prior work (verified locally, code read)
- `triagesafe/crc.py` (hash 3db32d2a158f567b) already implements an ordinal-quantile triage rule with **Conformal Risk Control for under-triage**, including a class-conditional guarantee that critical (ESI 1) and ESI 2 patients are flagged with probability >= 1 - alpha_c, calibrated on held-out data, applied to LightGBM/XLM-R probabilities (`scripts/ts_conformal.py`, alpha grid 0.01 to 0.10). This is the same formulation as "maximise a utility subject to a recall constraint on high-acuity patients", already built in this repository, in-domain (NHAMCS/MIMIC text triage). Any Phase 6A proposal that presents the constraint idea as new would contradict the repo's own work.
- Phase 5C and OALD already showed the cutpoint-only adaptation story (prevalence-matched cutpoints beat the target ordinal channel).

## 2. Related methods
| topic | what is established | overlap with the proposal | status |
|---|---|---|---|
| Conformal Risk Control (Angelopoulos et al., 2022, arXiv 2208.02814) | distribution-free finite-sample control of monotone losses, including false-negative-style risks | direct: a recall/under-triage constraint on a threshold is a CRC special case | from memory, not re-verified |
| Learn then Test (Angelopoulos et al., 2021, arXiv 2110.01052) | risk-controlling threshold selection with multiple-testing correction | direct | from memory |
| Neyman-Pearson classification (Rigollet and Tong, 2011; Tong et al., 2016) | maximise power subject to a type-I (or type-II) error bound, with high-probability order-statistic thresholds | direct: my `cpR` rule is exactly the order-statistic/Clopper-Pearson construction | from memory |
| Selective prediction / reject option (Geifman and El-Yaniv, 2017) and learning to defer (Madras et al., 2018) | abstain or defer to bound risk | adjacent (deferral rather than thresholding) | from memory |
| Cost-sensitive thresholding (Elkan, 2001) and decision-curve style operating-point choice | thresholds from cost ratios | direct for the macro-F1/safety trade-off | from memory |
| Temperature/bias recalibration (Guo et al., 2017) and label-shift correction (Saerens et al., 2002; BBSE, Lipton et al., 2018) | standard cross-site recalibration | direct for the "cross-hospital calibration" half | from memory |
| Conformal under distribution shift (e.g., weighted conformal, Tibshirani et al., 2019) | validity under covariate shift with known density ratios | adjacent: in this project the calibration comes from labelled target data, so plain exchangeability is the relevant assumption | from memory |
| CRS-Triage, arXiv 2608.03862 | selective triage on MIMIC-IV-ED and MC-MED; QWK, under/over-triage, ECE | **nearest competitor; full text not read** | UNVERIFIED (abstract-level only) |
| Research Square rs-9161309 | possibly MIMIC-IV-ED vs MC-MED cross-site | unknown | UNVERIFIED (not opened) |
| Jung et al., Int J Med Inform 2026 (PMID 42691868) | ESI-free outcome-derived acuity on MIMIC-IV-ED | partial | medium confidence, abstract-level |
| Eicu/cross-hospital recalibration (PMC9931319), Mistry et al. 2018 ESI inter-rater variability | recalibration across hospitals is routine; ESI labels are noisy | background | abstract-level |
| ED triage under-/over-triage evaluation literature | exists, with varying definitions | not searched in this phase | UNVERIFIED |

## 3. What this phase's evidence adds
- A cohort-specific, empirical statement of cost: High+Critical recall floors of 0.7, 0.8, 0.9 cost about 0.013, 0.04, 0.09 macro-F1 and raise false escalation to 0.27, 0.39, 0.57 in MIMIC -> MC-MED (dev, exploratory); in the forward direction 0.003, 0.03, 0.085 and 0.32, 0.47, 0.67.
- Small-sample failure modes of the naive empirical rule (satisfied in 16% to 61% of draws at n >= 1000 in reverse) and of the conservative rule (infeasible, or macro-F1 below unadapted thresholds, at n = 100).
- A sampling-unit pitfall (one stay per patient in calibration vs visit-weighted evaluation) that shifted held-out recall by about 1 point.
These are useful empirical diagnostics. None is a new method, theorem or guarantee.

## 4. Claims
**Defensible**
- "Prevalence-matched cutpoints improve macro-F1 but can reduce High+Critical recall relative to unadapted source thresholds" (Phase 5C, reverse direction; exploratory).
- "Enforcing a High+Critical recall floor is a point on a macro-F1/false-escalation Pareto curve whose cost we quantify in two exploratory cohorts."
- "With about 9 Critical cases at n=1000 in MC-MED, Critical recall cannot be controlled; calibration size must be set by the count of the rarest constrained class."
- "A one-sided order-statistic (Clopper-Pearson) bound needs at least ln(0.05)/ln(R) constrained cases even with zero misses (9, 14, 29 for R = 0.7, 0.8, 0.9)." (Arithmetic, verifiable.)

**Indefensible**
- Novelty of safety-constrained threshold selection, of recall-constrained triage, of conformal/risk-controlled triage (the repo's own `crc.py` and the cited general methods already cover it).
- Any "clinically safe" threshold, R_min or guarantee (no clinically justified R_min exists in the repo; labels are nurse-assigned ESI; calibration data are exposed cohorts).
- Any claim of external validity or pristine confirmation.
- Any claim that CRS-Triage or rs-9161309 do not overlap (not read).

## 5. Residual research gap, if any
The only gap I can state without further reading is narrow and empirical: how many labelled target patients are needed to *validate* (not just set) a high-acuity recall floor when the rarest constrained class has prevalence below 1%, and how patient-vs-visit sampling affects transfer. This is a sample-size / evaluation-methodology question, probably already partly covered by NP-classification and conformal-sample-size results. It needs a literature check (including CRS-Triage full text) before it could be called a gap.
