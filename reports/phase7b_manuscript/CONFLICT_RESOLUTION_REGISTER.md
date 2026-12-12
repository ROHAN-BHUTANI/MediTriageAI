# Phase 7B: Conflict resolution register

Historical reports were **not** modified. Each entry: the conflict, the evidence examined, the resolution used in the manuscript, and its status. RESOLVED = settled by primary evidence; PARTLY = settled in part; UNRESOLVED = no definitive manuscript claim made. IDs G1-G18 follow `reports/phase7a_paper_consolidation/MASTER_EVIDENCE_TABLE.md` section G.

## Priority 1: Phase 5C seed count (G10) — RESOLVED
- **Conflict:** `reports/oald_48h/phase5c_reverse_transfer/RESULTS_TABLES.md` line 1 says "mean over 10 seeds x 10 draws".
- **Evidence:** (a) `results.json` key `config.seeds` = `[0, 1, 2, 5, 6, 7]` (read this phase); (b) `experiments/oald_v1_reverse/rev_eval.py` line 13 `SEEDS = [0, 1, 2, 5, 6, 7]`; (c) `PROTOCOL_FROZEN.md` Addendum A (pre-declared fallback, minimum 5 seeds, same number for both encoders) and Addendum B (six complete seeds, training stopped, `ce_uw_s8` unused); (d) `PHASE5C_REPORT.md` states the header is an auto-generated string and the correct value is 6 seeds x 10 draws. Also `config.draws = 10`.
- **Resolution:** six seeds (0, 1, 2, 5, 6, 7) x ten calibration draws. The header string is a generator artefact (the script text was written for the original 10-seed plan). Manuscript Sections 4, 5.4, 6.4, 10 say six seeds.
- **Status:** RESOLVED. The historical table header remains wrong and should be corrected on the author's authorization.

## Priority 2: Age-removal effect, 0.01 versus 0.02 (G5) — RESOLVED
- **Conflict:** `reports/transfer_mimic/agefree_v1/05_FINAL_INTERPRETATION_AND_LIMITATIONS.md` says age-free minus original changes text, concat and gated models "by at most about 0.01 macro-F1"; `reports/final_research_audit/01_INDEPENDENT_EXPERIMENT_AUDIT.md` and `08_FINAL_RESEARCH_READINESS.md` say "about 0.02 at most".
- **Evidence:** Table A2 of `reports/transfer_mimic/agefree_v1/04_RESULTS_TABLES.md` (paired bootstrap, age-free minus original, identical MC-MED test visits): text +0.001 [−0.003, 0.006]; concat −0.000 [−0.009, 0.008]; gated −0.007 [−0.015, 0.000]; gated + indicators −0.015 [−0.022, −0.007]; gated + augmentation +0.001; concat + ind. + aug. −0.018 [−0.025, −0.011]; gated + ind. + aug. +0.001; vitals-only −0.045 [−0.055, −0.036]. Two models change by more than 0.01 with intervals excluding zero.
- **Resolution:** the audit value is correct: for text-containing models age removal changes macro-F1 by at most about 0.02 (largest observed 0.018); vitals-only loses 0.045. The "0.01" sentence is superseded. The manuscript states "up to about 0.02".
- **Status:** RESOLVED (primary table supports 0.02).

## Priority 3: MC-MED cohort size, 118,385 versus 106,293 (G8) — UNRESOLVED
- **Conflict:** the dataset description gives 118,385 visits; the local project cohort has 106,293.
- **Evidence:**
  - PhysioNet MC-MED v1.0.0 page, read this phase: "118,385 adult ED visits to monitored beds of the Stanford Health Care Emergency Department between 2020 and 2022, from 70,545 unique patients aged 18 or older".
  - Local `data/mc_med/visits.csv`, counted this phase (row and distinct-MRN counts only, no content opened): **106,293 rows, 61,027 distinct MRN**. Consistent with `reports/recovery/02_DATASET_FEASIBILITY.md`. The project then dropped 459 rows without ESI (`data/mm_mcmed/meta.json`: `n_raw` 106,293, `n_used` 105,834, `dropped_missing_esi` 459).
  - Differences: 12,092 visits and 9,518 patients fewer than the release description. The page mentions waveform-related removals (13,007 visits removed from certain waveform splits), a different quantity that does not equal the gap.
  - No project document records the local file's source, release version, download date or any filtering that would explain the gap. The project's builder filters are documented only for the 459 missing-ESI rows.
- **Resolution:** the manuscript reports both numbers, states which is which, makes **no** causal statement about the gap and marks it UNRESOLVED. The release description and the local file are different quantities and the difference cannot be attributed to "filtering" on this evidence. Required action: compare the local file hash and schema with a fresh PhysioNet release, or record the actual provenance.
- **Status:** UNRESOLVED. No definitive claim about cohort-construction criteria for the gap.

## Priority 4: stale "sealed MIMIC test" language (G1) — RESOLVED as to the facts; documents not edited
- **Authority:** `reports/oald_48h/MIMIC_TEST_EXPOSURE_AUDIT.md`: scored by at least 14 models, not pristine; no label-driven tuning found; some interactions unknown.
- **Stale or contradictory language found (grep this phase; none edited):**
  - `reports/final_research_audit/06_TOP_FIVE_DATASET_FEASIBILITY.md` lines 16-18 ("sealed-test rules in memory", "keep sealed test untouched")
  - `reports/final_research_audit/04_DATASET_DISCOVERY_CATALOG.md` line 59 ("remains sealed-test candidate")
  - `reports/final_research_audit/07_RESEARCH_POSITIONING_AND_NEXT_STEPS.md` lines 23 and 36 (sealed test usable once for confirmation)
  - `reports/final_research_audit/08_FINAL_RESEARCH_READINESS.md` line 23 (sealed test "could serve once as a confirmatory test")
  - `reports/transfer_mimic/agefree_v1/05_FINAL_INTERPRETATION_AND_LIMITATIONS.md` line 39 (test "remains untouched for other work")
  - `reports/final_research_audit/01_INDEPENDENT_EXPERIMENT_AUDIT.md` line 17 ("test sealed"; this one is explicitly qualified as code-inspection only)
  - `docs/BASELINE_EXPERIMENT_A.md:31`, `docs/EXPERIMENTS.md:9`, `docs/EXPERIMENT_B_PREFLIGHT.md:154`, `docs/GLOBAL_DATASET_DISCOVERY_REPORT.md:455`, `docs/PHASE2_MODEL_DATASET_COMPATIBILITY.md:258,428`, `docs/REVIEW_ROUND1.md:13-14`; `docs/REVIEW_ROUND2.md:12` already weakens the statement.
  - `reports/research/RESEARCH_STATE_AND_PROVENANCE_AUDIT.md:39` discloses a smoke run that touched the test split.
  - `reports/oald_48h/48_HOUR_HANDOFF.md` and `POST_AUDIT_AND_CONCLUSION.md` already list the stale wording as to be corrected. The user's project memory note also uses "sealed test".
- **Resolution:** the manuscript calls the partition "the MIMIC-IV-ED test partition, exposed, not used"; never "sealed", "untouched" or available for confirmation.
- **Status:** RESOLVED for the manuscript; the historical documents still carry stale language.

## Remaining items from the Phase 7A list (G2-G9, G11-G18)
| ID | Conflict | Resolution in manuscript | Status |
|---|---|---|---|
| G2 | CRS-Triage "UNVERIFIED" vs "verified on arXiv" | Cited as arXiv:2608.03862 with abstract-level description only; HTML text contains MC-MED tables; no protocol or number claims; no comparison made | PARTLY (existence, authors, abstract verified Phase 7A; full text unread) |
| G3 | rs-9161309 "possibly strong overlap" | FairED fairness benchmark (abstract read); cited as related fairness work; datasets not named in abstract | RESOLVED at abstract level |
| G4 | Learn-then-Test venue | Cited as arXiv:2110.01052 only | UNRESOLVED (venue) |
| G6 | "Gate adds nothing" vs "+0.013" | Both reported: plain gate no advantage; one matched pair +0.013, not attributable to gating | RESOLVED (different pairs) |
| G7 | Vitals-only 0.433 (with age) vs 0.387 (age-free) | Every table labels age status; cross-hospital tables use age-free only | RESOLVED |
| G9 | Prior shift "consistent with" vs recovers 0.02 | Manuscript: prevalence reweighting recovers about 0.02 of 0.14-0.19; cause unidentified | RESOLVED (audit governs) |
| G11 | Forward gap −0.110 vs −0.083 | Both given; −0.083 (equalised) is the reportable value; −0.110 inflated by pool asymmetry and a comparator picked on the evaluation half | RESOLVED |
| G12 | 40% vs 37% zero-Critical draws at n=100 | Different numbers of draws (10 vs 30); the 30-draw value used for the manuscript text, both disclosed in the traceability table | RESOLVED |
| G13 | Forward High+Critical recall 0.21 vs 0.23-0.35 | Different models (`ce_uw` fixed on development half vs age-free fusion models on train+val); never pooled | RESOLVED |
| G14 | "publication-ready" project docs; superseded draft with placeholder numbers | No number from `docs/PAPER_RESULTS_DRAFT.md`, `.planning/PROJECT.md` or unverifiable DGX history is used | RESOLVED (excluded) |
| G15 | Age unavailable in MIMIC-IV-ED | All cross-hospital models age-free; stated | RESOLVED |
| G16 | Reverse fixed-threshold macro-F1 0.411 (development remainder) vs 0.413 (evaluation half) | Different partitions; the evaluation-half value is used in Table 4, the Pareto text uses 0.411 where it refers to the development remainder | RESOLVED |
| G17 | Artifacts untracked/ignored | Stated in Limitations | OPEN (action needed) |
| G18 | Phase 6A script outside repo | Stated; no figure built from it | OPEN (action needed) |

## New items found in Phase 7B
| ID | Item | Evidence | Resolution | Status |
|---|---|---|---|---|
| N1 | MIMIC-IV-ED local count 418,084 vs release "about 425,000" | `PhysioNet MIMIC-IV-ED v2.2 page` (this phase) vs `PHASE5B...` split counts | Reported both; earlier project builder removed stays lacking ESI or complaint, exact count not re-verified | PARTLY |
| N2 | Reverse source-model training hit the 15-epoch cap in all runs | `PROTOCOL_FROZEN.md` line 32 | Stated in Limitations; not examined whether longer training would change results | OPEN (disclosed) |
| N3 | The 8 architectures are multi-task (urgency + specialist heads); the text describes them as urgency models | `scripts/mm/mm_lib.py` `Net`; `train_net` | Methods Section 4.2 states the auxiliary head; urgency results only | RESOLVED |
| N4 | Table header and text for forward Phase 3 give per-cell safety metrics only for some methods; no CIs | `POST_AUDIT_AND_CONCLUSION.md` | Cells without CI marked `[no CI]`; not filled | OPEN (possible regeneration from stored JSON) |
| N5 | OALD acronym expansion is not defined in any project document | `RESEARCH_PROTOCOL_OALD.md` ("provisional") | Not expanded in manuscript | RESOLVED |
