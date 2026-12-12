# Phase 7F: Independent final audit of the supervisor package

Read-only audit of the Phase 7D corrected manuscript and the Phase 7C package (as synchronized in Phase 7E). No existing file was edited; this file is the only new file. No training, evaluation, experiment, partition access, commit, push or external send occurred. Findings are reported as found; no discrepancy was silently resolved and no solution is asserted where evidence is missing.

## 1. Files inspected
**Read in full:** `reports/phase7d_manuscript_corrections/MEDiTRIAGEAI_MANUSCRIPT_CORRECTED.md` (all 364 lines). Phase 7C package: all four files, via full reads (Phase 7E) plus targeted searches this phase. Phase 7D registers: `P1_P3_CORRECTION_REGISTER.md`, `REMAINING_UNRESOLVED_ISSUES.md`, `CORRECTION_TRACEABILITY.md` (checked against the manuscript by search).
**Sources re-opened this phase to verify numbers:** `reports/transfer_mimic/agefree_v1/04_RESULTS_TABLES.md` (A1, B1, C1, A2, B2, P1, P2); `reports/oald_48h/phase5c_reverse_transfer/RESULTS_TABLES.md` (n=100 to 10,000 rows; paired section earlier in 7D) and `PHASE5C_REPORT.md`; `reports/oald_48h/POST_AUDIT_AND_CONCLUSION.md` (Phase 3 to 4); `reports/final_research_audit/01_INDEPENDENT_EXPERIMENT_AUDIT.md`; `reports/recovery/04_FINAL_RESULTS_AND_ASSESSMENT.md`; `reports/phase6a_safety_calibration/CALIBRATION_FEASIBILITY.md`; `reports/oald_48h/PHASE5B_...` and `PROTOCOL_FROZEN.md` (preregistration wording); Phase 6A output JSONs and script in the session scratchpad (outside the repo; aggregates only, read-only).
**Not re-opened this phase:** the Phase 7A files and the Phase 7B registers (relied on as carried records), PhysioNet pages, the references themselves.

## 2. Preservation check
Before: 858 files hashed (results, reports, data/mm_mcmed, data/mimic_derived, docs, experiments, paper); `git status` 15 untracked entries; 0 modified tracked files; 0 stashes. After: see Section 8 (to be read with the final command output of this phase).

## 3. Audit findings by task
| # | Task | Result |
|---|---|---|
| 1 | Read entire corrected manuscript | Done. |
| 2 | Abstract vs Results | Numbers agree (see 3a). Wording issues M-1, M-2, M-4 and m4 below. |
| 3 | Numbers vs sources | **No numerical mismatch found in the sampled set** (3b). One imprecise range (m3). |
| 4 | Both directions independently | Reverse rows match `RESULTS_TABLES.md`; forward rows match `POST_AUDIT_AND_CONCLUSION.md`. Direction-specific issues: M-2, M-3, m6. |
| 5 | Six-vs-ten seed disclosure | **Verified present and accurate.** Section 5.4 (reverse six seeds, with reason), 5.5 (Experiment D six in both directions vs forward ten), Table 4 and 5 captions, Section 8 headings, Limitation 8 and 9. Matches Phase 6A script `SEEDS = [0, 1, 2, 5, 6, 7]`, `DATA_AND_PARTITION_AUDIT.md` (forward 10 seeds). The reason Phase 6A used six forward seeds is not recorded anywhere (listed as unresolved). |
| 6 | Table 5 in-sample status | **Disclosed in Section 5.5, the Table 5 caption and the Section 8 heading line**, consistent with the script (population Pareto on dev; cutpoints from full dev; evaluation on the same dev). **Not carried into the abstract, Section 9 (v), Section 11 or the Limitations list** (M-1). |
| 7 | Threshold-recovery qualification | Qualified as exploratory, label-informed, upper bound, direction-specific, with the different-cohort caveat (abstract, 6.3, 7, 9, 11). The residual problem is that the two figures are not like-for-like (M-2). |
| 8 | Critical-recall settings distinguished | **Yes** (Section 8: reverse/forward 0.244/0.411, 0.209/0.377, 0.284/0.39, each with its setting). Values re-confirmed from Phase 6A JSON and Table 4 sources. The 0.244/0.411 have no copy in a repo report (listed as unresolved). |
| 9 | Overstatement of safety, novelty, generalization | Safety: none ("not suitable for clinical use"; no deployment or prospective claim). Novelty: none claimed; one weak sentence (m7). Generalization: two overreaches (M-4, m1). |
| 10 | Limitations and exposure prominent | Exposure is prominent (banner, abstract Methods, 3.6, 5.1, 5.6, Limitations 2 and 3). Limitations list is incomplete for Table 5 and for the post-hoc forward re-analysis (M-1, m6). |
| 11 | Package vs corrected manuscript | Package references the corrected path in all four files; numbers in the package agree with the manuscript. Wording issues: m9. |
| 12 | Email is a draft | **Yes.** Header "DRAFT ONLY. NOT SENT."; `[Supervisor name]`, `[Professor / Dr. surname]`, `[Programme / enrolment details]` placeholders. No send tool was invoked in Phases 7C to 7F; this audit did not access any mailbox, so it cannot prove nothing was sent from elsewhere. The sender line carries the author's name (not a placeholder): confirm before use. |
| 13 | Unresolved issues | Section 6. |

### 3a. Abstract-to-results cross-check (all consistent)
0.073 [0.054, 0.092] and 0.171 [0.156, 0.187] (6.1; source `01_INDEPENDENT...` line 32); 0.09 to 0.19 loss (Table 3); Critical recall 0.14 to 0.44 to 0.05 to 0.09 (Tables 1, 3); 0.65 to 0.77 (B1); 0.333 to 0.481 and 0.413 to 0.484 (Table 4); 0.083, 0.081, 0.079, 0.066, 0.120 (Phase 5C paired section; POST line 33); 0.611 to 0.539 (Table 4); 0.013, 0.04, 0.09 and 0.27, 0.39, 0.57 (Table 5, reverse); 1.0 Critical case at n=100 (CF); 0.702 to 0.756 (POST line 39).

### 3b. Numbers re-verified this phase against sources
Table 1 (all 8 rows, all three CIs) vs A1; Table 2 (5 rows) vs P2; Table 3 (all 8 rows) vs B1/C1; Table 4 reverse (all rows) vs 5C `RESULTS_TABLES.md` and forward (all rows) vs POST Phase 3; **Table 5 (all 7 rows, three metrics, both directions) compared programmatically with the Phase 6A JSON: 0 mismatches**; reverse n-sweep 0.475/0.481/0.484/0.488/0.490 and forward 0.468/0.481/0.481; paired differences; 0.615 (`results.json`/`RESULTS_TABLES.md`) and the 0.071/0.202 = 35% arithmetic; forward decomposition shares 58/33/9; augmentation +0.018 to +0.021; AUROC 0.814 to 0.748; robustness cells (0.439, 0.477/0.472, 0.376, 0.433, 0.50); class counts, prevalences and split sums; seed range 0.004 to 0.015.
**Not re-verified this phase (carried from Phase 7B tracing only):** Section 3.4 missingness, EMS and vocabulary figures; DERIVED High recall and false escalation; Section 8 draw-SD ranges and satisfaction rates; 1.75/2.09 stays per patient and the 0.688/0.695 check; ECE values other than those noted; reference details; PhysioNet descriptions.

## 4. Material errors
**None found that changes a reported number or reverses a conclusion.** Four moderate wording/disclosure issues should be fixed or consciously accepted before the draft leaves the author's hands, and several minor ones follow.

### Moderate
- **M-1. Table 5 in-sample status is not carried to the claims that rest on it.** The abstract ("lowered macro-F1 by about 0.013, 0.04 and 0.09 and raised false escalation to about 0.27, 0.39 and 0.57"), Section 9 (v) and Section 11 ("imposing a recall floor was costly in false escalations") use Table 5 numbers with no in-sample qualifier, and the Limitations list does not mention it. Effect: a reader of the abstract alone would take these as held-out. (The in-sample bias for a one-threshold sweep on about 28k to 85k development patients is probably small, but the manuscript does not quantify it and this audit did not.)
- **M-2. The 58% and "roughly one third" are different kinds of quantity.** Forward 58% is an oracle-cutpoint upper bound for the concatenation model measured from its argmax baseline. Reverse 35% is a realised prevalence-rule gain for `ce_uw`, divided by a gap to a different-cohort, different-prevalence reference. Placing them side by side ("to different extents in the two directions") and the Section 7 sentence that the ratio "shows that the forward figure does not generalise" imply a comparison the evidence does not support. The qualifiers disclose the ingredients but not that the comparison itself is not like-for-like. Also, forward adaptation experiments used `ce_uw`, a different model family from the decomposition's concatenation model.
- **M-3. Section 6.6, H2 is direction-ambiguous.** "Site thresholds help only against fixed thresholds and temperature-and-bias" holds in the forward direction (OALD 0.372 vs 0.333/0.342 and 0.361; POST: +0.03, +0.01). In the reverse direction OALD (0.403) was below both temperature+bias (0.418) and fixed thresholds (0.413) (Table 4). Section 6.4 reports the numbers correctly; 6.6 does not say the statement is forward-only.
- **M-4. Critical-class estimation claim over-generalises.** Abstract Conclusions and Section 11 say Critical behaviour "could not be estimated from small calibration samples". The evidence is for MC-MED (0.82% Critical). In MIMIC-IV-ED, n=100 samples contained at least 2 Critical cases (mean 6.0; CF section 2), which Section 8 acknowledges but the abstract and conclusion do not.

### Minor
- **m1.** Section 7 says "Both hospital pairs and both directions"; there is one hospital pair.
- **m2.** "Preregistered" is used (abstract-level claims, 5.1, 5.4, 6.4, Limitation 3, Q6 of the questions file). Project documents record a frozen internal protocol with code hashes; a search of `reports/oald_48h` found no external registry entry. Suggest "pre-specified in a frozen internal protocol" to avoid implying public preregistration.
- **m3.** Section 6.2 gives ECE "0.085 to 0.098 ... for fusion models"; B1 shows 0.069 and 0.071 for the two augmented gated models (range 0.069 to 0.098).
- **m4.** Abstract: "computed from about 100 labelled stays" is followed by n=1000 values; the n=100 values (0.475 reverse, 0.468 forward) are only in Section 6.4.
- **m5.** Section 5.5 lists R = 0.7, 0.8, 0.9; Table 5 also reports 0.5, 0.6 and 0.95.
- **m6.** The forward numbers in Table 4 come from a post-hoc exploratory diagnostic "outside the frozen protocol" (POST heading); the table says "Phase 3 re-analysis" (internal jargon) but does not say post-hoc. Forward safety columns have no intervals.
- **m7.** Section 8: a safety-constrained method was not pursued "because the repository's own earlier work and the general methods in Section 2 already cover the construction". This is a prior-coverage assertion without a systematic literature search; not supported at that strength.
- **m8.** Section 7: the gap "between recalibrated (0.48) and in-domain (0.56)" being "consistent with ranking limitation" applies to the forward comparison only; the reverse in-domain reference is the 0.615 different-cohort value.
- **m9. Package wording.** Summary line 7 says P4 to P7 are "no longer open", but the same file records P4 partly resolved and the OALD expansion (P7) unresolved; the heading "the seven priority items" now heads a ten-row table; Q6 repeats "preregistered".
- **m10.** Section 9 (i) says a gradient-boosted model "approaches" the fusion margin; the comparison was on with-age models only (stated in 6.1, not in 9).
- **m11.** Section 6.2 "about the same in-domain" for augmentation: in-domain differences were −0.002, +0.013, −0.008 (audit); the +0.013 case is disclosed in 6.1.

## 5. Verdicts
| Dimension | Verdict | Basis |
|---|---|---|
| Scientific coherence | **PASS WITH LIMITATIONS** | Question, design and conclusions are coherent and restrained; no new-algorithm, clinical or prospective claim; negative result stated plainly. Limitations: M-2, M-3, M-4, m1, m8. |
| Numerical traceability | **PASS WITH LIMITATIONS** | Every sampled number matches its source, Table 5 exactly; traceability file exists. Limitations: a subset not re-verified in 7F; draw-based Critical recall (0.244/0.411) and all Table 5 numbers rely on analysis outputs outside the repo; m3. |
| Methodological transparency | **PASS WITH LIMITATIONS** | Seeds, partitions, exposure, in-sample status, defects in the first forward analysis and the six-seed fallback are disclosed. Limitations: M-1, m2, m6; reason for six forward seeds in Phase 6A unrecorded. |
| Literature readiness | **FAIL** (not a bar to a supervisor read) | Eight `[CITE-PENDING]` groups; refs 5 to 18 not re-verified this phase and two titles unchecked; CRS-Triage unread beyond abstract and HTML search; no documented search; no systematic prior-art statement. The draft marks these openly, so supervisor review is still sensible. |
| Supervisor-review readiness | **PASS WITH LIMITATIONS** | Suitable for preliminary feedback. Fix or knowingly accept M-1 to M-4 and tell the supervisor about the unresolved items. |
| Journal-submission readiness | **FAIL** | MC-MED size gap unresolved; citations incomplete; clinician review pending; CIs and figures missing; all cohorts exposed (no confirmation cohort); statements, authorship and formatting not done; artifacts uncommitted. |

## 6. Remaining unresolved issues (no solutions invented)
1. MC-MED release 118,385 / 70,545 vs local 106,293 / 61,027: unexplained.
2. OALD acronym expansion: not recorded.
3. Reverse-direction share of macro-F1 loss recovered: only a crude, non-like-for-like ratio exists; no reverse decomposition.
4. Why Phase 6A used six of ten forward seeds: not recorded.
5. Whether the in-sample bias in Table 5 is material: not quantified.
6. Critical-recall 0.244 and 0.411: only in scratchpad JSON, not in a repo report; the repo report text gives 0.24/0.21/0.38 without settings.
7. Eight pending citation groups; refs 5 to 18 re-verification; Wilks and Clopper-Pearson titles; Scientific Data MC-MED paper; documented literature search; CRS-Triage full read.
8. Clinician review of the severe-under-triage definition and the four-class ESI merge.
9. Missing intervals (forward Phase 3 cells, derived High recall and false escalation, per-class P/R, robustness cells).
10. Figures F1 to F10 (none generated).
11. Reverse source models hit the 15-epoch cap (effect unchecked).
12. "0.14 to 0.19" original range: never traced (replaced, not reconciled).
13. Historical reports' known errors left unedited (10-seeds header; 0.01 age sentence; stale "sealed" wording).
14. No pristine confirmation cohort exists; every partition is exposed.
15. Phase 6A script and outputs are outside the repo; nothing is committed.

## 7. Final recommendation
**Proceed to preliminary supervisor review of the Phase 7D corrected manuscript (Draft 1.1), with conditions.** No error requiring a new experiment was found, and the three Phase 7C problems (P1 to P3) were corrected as claimed. Before sending, the author should decide whether to correct M-1 to M-4 (wording and disclosure only; no new analysis needed) and m9 in the package, or send as is and list them in the email. The draft must still be described as exploratory, not submission-ready, and the supervisor should be told about items 1, 7, 8, 9, 10 and 14 above. Do not submit anywhere until the literature, cohort-size, clinician-review and confirmation-cohort items are resolved. Any edit to the manuscript or package needs your explicit instruction; none was made here.

## 8. Final verification (this phase)
See the closing command output recorded in the final response: hashes of the 858 pre-existing files re-checked against the Phase 7F baseline; `git status`; stash count. Only `reports/phase7f_final_audit/FINAL_SUPERVISOR_PACKAGE_AUDIT.md` is new.
