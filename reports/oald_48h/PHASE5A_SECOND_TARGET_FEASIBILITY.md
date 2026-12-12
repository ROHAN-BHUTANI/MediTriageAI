# Phase 5A — Second-Target Feasibility Audit (read-only; no training, download, deletion, commit)

Evidence: local files `data/external_yale/{download,extracted,slim}` (slim = my earlier derived subset of the released RData, 560,486 x 216), the released R scripts (`Scripts/R/20_cleanmerged.R`, README), and my frozen Yale protocol. Aggregates only. The released RData itself (972 columns) was not re-opened this phase; claims about its extra columns come from the R scripts and are marked.

## Verdict
**Yale FAILS the patient-disjointness criterion (item 2). Per your rule: no patient-level independence claim; stop before training.** It can still support a *zero-shot, visit-level* external evaluation of source models with explicit limitations, but not the planned few-shot calibration/evaluation protocol with patient-disjoint splits or patient-clustered uncertainty.

## Checklist
| # | Question | Finding |
|---|---|---|
| 1 | Available lawfully / locally | Yes. Public GitHub/Zenodo release (v1.0, cited paper required); already downloaded locally (96 MB zip). No credentialed access needed. |
| 2 | Patient identifier retained | **No.** `20_cleanmerged.R` sets `pat_mrn_id` and `pat_enc_csn_id` to NULL; slim data has no ID column. Repeat visits cannot be linked. The R scripts show `n_edvisits` (prior visits in 1 year) is kept in the full frame (script-level evidence, not re-verified in the RData): it flags that a visit is a repeat but cannot say whose. Time is month/day/hour-bin only (no year), so no temporal split either. |
| 3 | ESI, triage vitals, CC, admission | ESI 1-5 (2,457 missing, 0.4%); triage vitals hr/sbp/dbp/rr/o2/o2-device/temp (mean of triage sets; **29-48% missing**); chief complaint only as **200 binary category flags (`cc_*`), not free text**; disposition Admit vs Discharge only. |
| 4 | Inputs restricted to triage time | Slim columns used in my protocol are triage-time (age, gender, arrival mode/time, triage vitals, cc flags); disposition is the outcome only. The full frame also holds history (meds, labs, prior visits, CCS diagnoses) — must be excluded. Triage-time restriction is feasible but must be enforced by an allow-list. |
| 5 | Three EDs distinguishable | Yes: `dep_name` A/B/C (322,283 / 166,497 / 71,706). Same health system (not independent institutions). ESI 1-2 share: A 39.3%, B 23.6%, C 5.2% (large label-practice heterogeneity, interesting for threshold shift but within one system). |
| 6 | History, exclusions, exposure | Release script keeps arrivals **from 2014-03-01**, adults (>=18), disposition in {Admit, Discharge} only (so no observation/transfer/LWBS; admission base rate 29.7% is not comparable to MIMIC 39% / MC-MED 41% definitions). Era 2014-2017, single academic system (Yale New Haven). The data underlies a public admission-prediction paper; my own earlier Yale diagnostics (ALC-FS, site-C attainment, `reports/v62_yale`) already used its ESI labels, so Yale labels are **not unseen**, though no OALD model or threshold was fit on them. |
| 7 | Genuine external test of frozen models? | **Only partly.** Our frozen encoders consume 384-d MiniLM embeddings of free-text complaints; Yale has only category flags. Using category names as pseudo-text creates an input-format shift confounded with domain shift. Vital-only or retrained models are a *separately trained experiment*, not an evaluation of the frozen models. |

## Additional data-shift flags
- ESI mix: ESI1 0.9%, ESI2 29%, ESI3 42%, ESI4-5 27% — ESI-2 share far above MIMIC/MC-MED; our class map (ESI1 -> Critical, 2 -> High) puts ~30% in High+Critical vs ~5-25% in our two sources.
- Temperature is in °F (mean 98.1); SpO2 capped at 99 (max 99); both need unit/clipping handling. Missingness 30-48% vs ~few % in MIMIC.
- No pain score; no patient age-free issue (age exists but our frozen models are age-free).

## What can and cannot be claimed
- Can (with limits): zero-shot visit-level macro-F1/Critical recall/under-triage/false escalation of frozen **vitals-only-capable** pathways or of a pseudo-text variant; label-prevalence differences across A/B/C.
- Cannot: patient-disjoint calibration vs evaluation; patient-clustered CIs (CIs would treat repeat visits as independent and be too narrow; direction of bias unknown); "external confirmation" of the OALD/recalibration finding as a clean test; comparability of admission outcome.

## If you still want Yale: conditional protocol (needs your authorization; not run)
Label every result "visit-level, repeat-visit dependence unchecked".
1. Source models: existing frozen MC-MED age-free encoders only (no new architecture). Text input = pseudo-text from `cc_*` flag names (sentence of active category names) embedded with the same frozen MiniLM; run a second variant with text masked (vitals+missingness only) to separate format shift from domain shift. Preprocessing frozen a priori: F->C, SpO2 cap flag, arrival-mode mapping.
2. Zero-shot: fixed source rule; report macro-F1, Critical recall, severe under-triage, false escalation, QWK, c-index per site A/B/C and pooled.
3. Few-shot (equal information): n = 100, 300, 1000, 3000 labeled visits drawn from a **calibration pool defined by site-stratified random halves**; evaluation on the other half. Methods fixed *before* seeing Yale: source fixed thresholds, temperature+bias, sample-only prevalence-matched cutpoints (ce_uw and ord_out scores), macro-F1-optimised cutpoints, OALD O1 (as comparators; no selection on Yale). 10 draws.
4. Uncertainty: bootstrap by visit with a sensitivity bound — repeat-visit share estimated from `n_edvisits>0` (if present) and reported; also a stricter variant restricted to visits with `n_edvisits==0` (likely first visits, not guaranteed independent). State that patient-level independence is NOT established.
5. Compare to MIMIC findings descriptively (direction/size of recalibration gain, OALD vs cutpoints); no change to MIMIC results; no model/threshold selection on Yale.
Expected value is modest: single system, label-practice differences within system, free-text absent. I recommend treating Yale as a *descriptive robustness check*, not the second confirmatory target.

## NHAMCS (secondary, brief; details marked from general knowledge unless verified in `data/nhamcs_docs`)
- Public CDC survey, visit-level, **no patient ID** (same independence limitation); complex design (weights, strata, PSU clusters) — unweighted analysis does not estimate national performance; clustering by PSU/hospital could replace patient-clustering for uncertainty but needs design variables (verify availability in the public file).
- Triage label IMMEDR (1-5) with "no triage / unknown" codes and substantial missingness; vitals present but often missing; reason-for-visit is coded (RFV classification) rather than free text; outcomes coarse (admit/ICU/death flags); multiple survey years with changing instruments.
- Value: independent institutions (many EDs) and a nationally varied label-practice, but weaker for patient-level calibration claims and for the text pathway. Also previously used in this project, so not unseen.

## Recommendation
1. Do not train or run few-shot on Yale as a confirmatory test; patient independence cannot be established.
2. Treat the OALD/recalibration conclusion as supported on one source-target pair (MC-MED -> MIMIC development cohort) only; say so.
3. Better second targets for a patient-level test need patient IDs (e.g. another credentialed ED set); none verified in our discovery audit. A cheap, honest alternative: swap direction (MIMIC -> MC-MED) with patient-disjoint splits on both sides, using existing data and no new dataset (requires your approval; it needs source retraining on MIMIC).
4. If you want Yale anyway, authorize the conditional protocol above (zero-shot first, visit-level limitations in every table).
