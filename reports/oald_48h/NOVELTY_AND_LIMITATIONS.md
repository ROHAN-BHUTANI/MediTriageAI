# Novelty and Limitations (DRAFT: prior-art section final; results-dependent claims pending `EXPERIMENT_RESULTS.md`)

Source quality: a subagent checked these. PubMed/PMC pages were blocked, so refs 1-6 are abstract-level via Europe PMC; several 2026 items are search-snippet or abstract only. Treat "UNVERIFIED" literally. Full texts still need to be read before any submission.

## Prior art table
| # | Reference | Establishes | Overlap | Confidence |
|---|---|---|---|---|
| 1 | Kansal et al., MC-MED, Sci Data 2025 (PMID 40593787) | 118,385 adult ED visits, one centre, 2020-22 | dataset only | high |
| 2 | Mistry et al., Ann Emerg Med 2018 (PMID 29174836) | ESI nurse accuracy 59.2%, alpha 0.73 across Brazil/UAE/US vignettes | partial: motivates rater/site label noise | high (abstract) |
| 3 | Cochran et al., Stat Med 2019 (PMC6684361) | binary latent health need anchored on admission/LOS decisions | partial: outcome-anchored latent, binary, single-site | high (abstract) |
| 4 | Yu et al., Sci Rep 2024 (PMID 38509133) | outcome-supervised score, train-on-one/test-on-others, 3 Korean hospitals | partial | high (abstract) |
| 5 | Jung et al., Int J Med Inform 2026 (PMID 42691868) | ESI-free outcome-derived 3-level acuity on MIMIC-IV-ED, NHAMCS check | partial-strong on outcome-defined acuity; none on site thresholds | medium |
| 6 | Sax et al., JACEP Open 2023 (PMC10337523) | hospitalization-prediction triage, 21 EDs | partial | medium |
| 7 | MIMIC-IV-ED 2.2 docs | triage acuity 1-5 "assigned by care provider"; page does not name ESI | data; cite the data dictionary | high |
| 8 | CRS-Triage, arXiv 2608.03862 | selective triage on MIMIC-IV-ED and MC-MED; QWK, under/over-triage, ECE | partial; **nearest competitor, read full text** | medium |
| 9 | DyMo, arXiv 2601.22853 | image-modality selection, not triage | none | high |
| 10 | QA-MoE, Sun & Sheng, IJCAI-26 #766 | ADNI/MIMIC LOS prediction, not triage | none | medium |
| 11 | TIER-MoE | **UNVERIFIED** (not found) | n/a | n/a |
| 12 | Levin et al. e-triage (PMID 28888332) | outcome-anchored multi-outcome triage vs ESI | partial | medium (snippet) |
| 13-14 | Vargas et al. (arXiv 1905.13392); Kook et al. (arXiv 2010.08376) | cumulative-link deep ordinal models, shared thresholds | partial | medium |
| 15 | Research Square rs-9161309 | MIMIC-IV-ED vs MC-MED cross-site; **not opened** | possibly strong; unknown | low |
| 16 | eICU generalizability (PMC9931319) | calibration slope/intercept recalibration across hospitals is standard | partial | medium |

## Classification
- **Established prior art:** latent score + cumulative-link thresholds; outcome-supervised triage; intercept/slope recalibration across sites; ESI rater inconsistency.
- **Plausible gap (unverified):** per-site thresholds and scale on a shared latent acuity in ED triage. One search found no deep-learning precedent; classical multi-rater/IRT/group-specific-cutpoint ordinal models very likely cover the statistics. **Do not claim novelty** without reading that literature.
- **Application contribution:** coupling site thresholds with an admission head and few-shot calibration for MC-MED -> MIMIC-IV-ED.
- **Unverified novelty:** TIER-MoE; full text of CRS-Triage, rs-9161309, Jung 2026.
- The earlier QA-MoE/arXiv 2604.09905/"MICCAI 0666" citations in `07` are wrong and still to be corrected.

## Limitations (final regardless of results)
- One source hospital: site thresholds are learned only at calibration, not jointly; scale/threshold vs score-shift is not identifiable without target labels (assumption).
- Admission only; ICU/mortality need MIMIC-IV hosp/icu tables (not local, needs your authorization). Admission is a resource proxy, not severity.
- MIMIC test partition not used (exposed); target results are on a development cohort (fresh patient-split half of train+val); different eras/systems; frozen MiniLM embeddings; age excluded.
- No clinical-deployment claim.
