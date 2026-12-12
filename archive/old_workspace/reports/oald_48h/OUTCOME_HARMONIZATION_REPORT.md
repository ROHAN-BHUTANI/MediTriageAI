# Outcome Harmonization Report (Stage 2)

Aggregates only. Row-level outcome arrays stay local in `results/oald_v1/outcomes.npz` (git-ignored). Built by `experiments/oald_v1/build_outcomes.py`; row alignment to the existing cohorts is asserted in code (MC-MED by MRN order, MIMIC by subject_id order).

## What is available locally
| Outcome | MC-MED (`visits.csv`) | MIMIC-IV-ED (raw zip `ed/edstays`) | Comparable? |
|---|---|---|---|
| ED admission (admitted vs discharged) | `ED_dispo` in {Inpatient, Observation, ICU} vs Discharge | `disposition` ADMITTED vs HOME | **Yes, with caveat** (see below) |
| ICU admission | `ED_dispo == ICU` (2.1%) | not present locally (needs MIMIC-IV `icustays`, not downloaded) | **No** |
| In-hospital death | `DC_dispo == Expired` (0.64%) | not present locally (needs `hosp/admissions`) | **No** |
| ED death | n/a (folded into DC_dispo) | `EXPIRED` (177 in train+val, 0.05%) | **No** (too rare, different definition) |

## Verified aggregates (train+val for MIMIC, full eligible set for MC-MED)
- MC-MED n = 105,834; admit rate 40.7% (strict Inpatient+ICU 26.9%); ICU 2.13%; death 0.64%.
- MIMIC n = 355,363; evaluable (HOME or ADMITTED) = 334,770; admit rate 39.0%.
- MIMIC dispositions: HOME 57.5%, ADMITTED 36.7%, TRANSFER 1.7%, LWBS 1.5%, ELOPED 1.4%, OTHER 0.8%, LAMA 0.4%, EXPIRED 0.05%.
- P(admit | urgency class Low, Med, High, Crit):
  - MC-MED 0.047, 0.365, 0.659, 0.935
  - MIMIC 0.021, 0.285, 0.576, 0.745
- Both monotone in the label, so the outcome carries label-consistent acuity information in both sites. The *level* differs by site (e.g. MC-MED Critical -> 94% admitted vs 75% MIMIC), which is exactly the site-offset (`beta[j,d]`) the model allows.
- MC-MED ICU rate by class: 0.1%, 0.6%, 5.7%, 51.5%.

## Caveats (must travel with any result)
- Admission is a **resource-use proxy, not severity**; it depends on bed capacity, local admission policy and observation-unit practice. MC-MED counts Observation as admit; MIMIC ED `ADMITTED` may or may not include observation stays (unverified). Sensitivity analysis: MC-MED strict definition (Inpatient+ICU only).
- Disposition is **post-triage information**. It is used only as a training target, never as an input. The triage ESI label is assigned before disposition, so no direct leakage, but outcome heads trained on admission may learn complaint-to-admission shortcuts; ablation C tests whether they help external discrimination.
- MIMIC rows with TRANSFER/LWBS/ELOPED/LAMA/OTHER/EXPIRED get a missing outcome mask (excluded from outcome loss only; kept for ordinal loss).
- Different eras and health systems (MC-MED: Stanford 2020-2022; MIMIC: BIDMC 2011-2019).

## Stop-condition check ("outcomes not comparable")
- **Not triggered for admission** (single, defensible, shared outcome). **Triggered for ICU and mortality**: not comparable without MIMIC-IV hosp/icu tables, which are not local and need separate authorization to obtain (they are part of the same credentialed MIMIC-IV project; the user must decide).
- Consequence: H3 is tested with a **single binary outcome head (admission)**. The multi-outcome version of the proposal is **not testable** with current data. State this limit in all reports.
