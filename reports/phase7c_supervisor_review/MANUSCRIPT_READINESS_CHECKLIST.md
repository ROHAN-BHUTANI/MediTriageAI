# Manuscript readiness checklist (synchronized in Phase 7E; updated in Phase 7H to Draft 1.2)

**Manuscript for supervisor review (authoritative):** `reports/phase7g_manuscript_corrections/MEDiTRIAGEAI_MANUSCRIPT_PHASE7G.md` (Phase 7G corrected copy, **Draft 1.2**). **Superseded, kept unchanged, not to be sent:** the Phase 7D copy (Draft 1.1, `reports/phase7d_manuscript_corrections/MEDiTRIAGEAI_MANUSCRIPT_CORRECTED.md`) and the original Phase 7B draft (Draft 1).

Legend: [x] done and checked; [~] partly done; [ ] not done. **The draft is suitable for preliminary supervisor review. It is not submission-ready.**

## 1. Completed manuscript corrections
- [x] P1 threshold-recovery overclaim (Phase 7D)
- [x] P2 stale 0.08 to 0.11 range (Phase 7D; 0.110 superseded; comparisons not combined)
- [x] P3 seed, partition and in-sample disclosure (Phase 7D)
- [~] Minor items P4 to P7 (Phase 7D): P4 partly resolved (the original "0.14 to 0.19" range could not be traced); P7 handled by labelling OALD a provisional name, but its expansion is **unknown**
- [x] M-1 Table 5 is descriptive and in-sample, not held-out, possibly optimistic: now stated in the abstract, Sections 5.5, 8, 9 and 11, the Table 5 caption and Limitation 17 (Phase 7G)
- [x] M-2 forward 58% and reverse about 35% described separately; explicitly not directly comparable; no shared range (Phase 7G)
- [x] M-3 site-threshold claim (H2) scoped to the forward direction; reverse OALD (0.403) did not outperform temperature+bias (0.418) or fixed thresholds (0.413); checked against Phase 5C (Phase 7G)
- [x] M-4 Critical-case scarcity scoped by dataset: shown for MC-MED (0.82%); MIMIC-IV-ED (5.7%) had at least 2 Critical cases at n=100, which does not establish reliable estimation (Phase 7G)
- [x] Phase 7F minor issues: **ten of eleven addressed** in Draft 1.2 (m1 to m8, m10, m11; m6 is a disclosure only, the missing forward intervals remain)
- [x] m9 (outdated wording in this package, including P4 to P7 called "no longer open", a stale heading, "preregistered", Draft 1.1 pointers): resolved by the Phase 7H synchronization of the four package files
- [x] Forward re-analysis disclosed as post-hoc and outside the frozen protocol (abstract, Section 5.3, Table 4, Limitation 18)
- [x] "Preregistered" replaced by "pre-specified in an internally frozen protocol" (no public registry entry found in project records)

## 2. Remaining scientific uncertainties (not resolved)
- [ ] No pristine independent confirmation cohort: every cohort and partition is exposed (the MIMIC test partition was not used and is not pristine)
- [~] Reverse-direction share of macro-F1 loss recovered: only an approximate ratio (about 35%) against a different-cohort reference; no reverse decomposition; not comparable with the forward 58%
- [ ] Size of the in-sample optimism in Table 5: not quantified
- [ ] Reason Phase 6A used six of ten forward seeds: not recorded
- [ ] Effect of the 15-epoch cap on reverse source models: unchecked
- [ ] Original "0.14 to 0.19" range: never traced
- [ ] Not re-verified in Phase 7F or 7G: Section 3.4 missingness/EMS/vocabulary figures, Section 8 SD and satisfaction ranges, derived High recall and false escalation, 1.75 / 2.09 stays per patient
- [ ] Full independent re-derivation of every number (not done)
- [ ] Author reads Draft 1.2 and accepts the wording (not yet confirmed)

## 3. Pending literature verification
- [ ] Replace every `[CITE-PENDING]` (eight groups); re-verify refs 5 to 18; check the Wilks and Clopper-Pearson titles; add the MC-MED journal paper
- [ ] Documented literature search (currently screening-grade; no systematic prior-art claim is made)
- [ ] Read CRS-Triage in full (abstract and HTML text search only; no comparison claimed)

## 4. Pending clinician review
- [ ] Clinician review of the severe-under-triage definition (1 minus High+Critical recall) and of the four-class ESI merge

## 5. Missing confidence intervals and figures
- [ ] Intervals for forward Table 4 cells (except paired OALD difference), derived High recall and false escalation, per-class precision/recall, robustness cells (authorization required to regenerate)
- [ ] Figures F1 to F10: none generated (F9 and F10 need re-inference; authorization required)

## 6. MC-MED cohort-size discrepancy
- [ ] Release description: 118,385 visits / 70,545 patients; local file: 106,293 / 61,027. **UNRESOLVED**, unexplained by any project document, disclosed in Section 3.1 and Limitation 13. Not reconciled.

## 7. Unknown OALD expansion
- [ ] The acronym "OALD" is not expanded in any project document. It is called a provisional project label. **Not guessed.**

## 8. Missing scratchpad artifacts and provenance
- [ ] The Phase 6A analysis script and its output JSONs (forward and reverse) are in a session scratchpad outside the repository and are uncommitted. Table 5 and the draw-based Critical recall values (reverse 0.244, forward 0.411, n=1000, development remainder) rest on them; the repository report text gives 0.24 / 0.21 / 0.38 without settings. Scratchpad contents can be cleared, and no copy or hash of them is recorded in the repository.
- [ ] Copy the Phase 6A script into `experiments/` and plan version control for untracked artifacts (authorization required)

## 9. Before sending to the supervisor (author decision)
- [x] Email draft updated to Draft 1.2 (still **not sent**)
- [ ] Author fills the placeholders (supervisor name, salutation, programme details) and verifies the sender line
- [ ] Author confirms what may be shared and by what channel (aggregates and text only; no patient-level data)

## 10. Priority issues (status table)
| Issue | Status |
|---|---|
| MC-MED size gap 118,385 vs 106,293 | UNRESOLVED |
| OALD acronym expansion | UNRESOLVED |
| Six-seed Phase 5C | RESOLVED |
| Age removal about 0.02 | RESOLVED |
| P1, P2, P3 | CORRECTED (Phase 7D) |
| P4 | PARTLY RESOLVED |
| M-1 to M-4 | CORRECTED (Phase 7G) |
| Phase 7F minor issues | TEN OF ELEVEN ADDRESSED; m9 resolved by Phase 7H |
| Reverse-direction share of loss recovered | PARTLY RESOLVED (approximate; no decomposition) |
| Table 5 in-sample, descriptive | DISCLOSED (not independent validation) |
| Forward re-analysis post-hoc | DISCLOSED |
| Missing CIs and figures | PENDING |
| Eight citation-pending groups; refs 5 to 18; CRS-Triage | PENDING |
| Clinician review | PENDING |
| Phase 6A artifacts outside the repo | UNRESOLVED (provenance) |
| Stale "sealed MIMIC test" wording and other known errors in historical docs | PENDING (unedited by design) |

## 11. Before any submission (not for the supervisor draft)
- [ ] Resolve or document the MC-MED provenance gap
- [ ] Complete citations and a documented literature search; read CRS-Triage in full
- [ ] Clinician review of the under-triage definition and the four-class mapping
- [ ] Generate figures; add missing intervals
- [ ] Check the 15-epoch cap effect
- [ ] Untouched confirmation cohort, or the paper stays labelled development-stage
- [ ] Author, ethics, data-use, funding and competing-interest statements
- [ ] Remove draft banners and internal file references; journal selection and formatting
- [ ] Authors' explicit approval before any commit, push or upload

## 12. Standing constraints
No commit or push without explicit authorization. Credentialed data stays local; aggregates only may be shared. No MIMIC test partition use. No new training without authorization. No email is sent or document uploaded by this package.
