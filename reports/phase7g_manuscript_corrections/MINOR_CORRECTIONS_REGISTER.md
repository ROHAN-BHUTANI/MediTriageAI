# Phase 7G: minor corrections register

Scope: the eleven minor findings (m1 to m11) of the Phase 7F audit, plus the header version label. Only issues that could be resolved from existing evidence were corrected. Nothing that needs new evidence was resolved.

## Status of the eleven minor items

| 7F item | Status | Edit id(s) | Note |
|---|---|---|---|
| m1 | Corrected | m1 |  |
| m2 | Corrected (7 places + 1 in abstract) | m2-a to m2-g | Term used: 'pre-specified in an internally frozen protocol'. No search outside project records was done; the claim of 'no public registry entry found' is limited to the 7F search of `reports/oald_48h`. |
| m3 | Corrected | m3 | Source Table B1 gives a complete range 0.069 to 0.098 for the six fusion models. |
| m4 | Corrected | m4 |  |
| m5 | Corrected | M1-c |  |
| m6 | Corrected (disclosure) | m6-a to m6-d, M1-k (Limitation 18) | Intervals for forward cells remain absent; that is listed as unresolved, not fixed. |
| m7 | Corrected (wording) | m7 | Reason now tied to Phase 6A decision items 1 and 6. No systematic prior-art search was done and none is claimed. |
| m8 | Corrected | M2-d |  |
| m9 | **Not applied (package files are existing files; no instruction to edit them in 7G)** | - | Proposed replacement wording is below. |
| m10 | Corrected | m10 |  |
| m11 | Corrected | m11 |  |

## Edits (original, new, reason, source, verification)

#### H0: Header banner
- **Original wording (Phase 7D):**

> **DRAFT 1.1 (Phase 7D corrected copy of Draft 1; corrections P1 to P3 and minor items are logged in `P1_P3_CORRECTION_REGISTER.md`; the original Draft 1 is unchanged). For supervisor review. Not submission-ready.**

- **New wording (Phase 7G):**

> **DRAFT 1.2 (Phase 7G corrected copy of Draft 1.1; corrections M-1 to M-4 and minor items are logged in `M1_M4_CORRECTION_REGISTER.md` and `MINOR_CORRECTIONS_REGISTER.md`; Draft 1.1 (Phase 7D) and the original Draft 1 are unchanged). For supervisor review. Not submission-ready.**

- **Reason:** Version label so the copy cannot be mistaken for Draft 1.1.
- **Source report:** Phase 7G instruction
- **Verification status:** Text only; no number involved.

#### m1: Section 7, Degradation paragraph
- **Original wording (Phase 7D):**

> Both hospital pairs and both directions show the same qualitative pattern.

- **New wording (Phase 7G):**

> Both transfer directions between the two hospitals (a single hospital pair) show the same qualitative pattern.

- **Reason:** Only one hospital pair exists (7F m1).
- **Source report:** Sections 3 and 5
- **Verification status:** Text only.

#### m2-a: Abstract, Results
- **Original wording (Phase 7D):**

> (the preregistered primary comparison, cross-entropy-encoder cutpoints versus OALD;

- **New wording (Phase 7G):**

> (the primary comparison pre-specified in an internally frozen protocol, cross-entropy-encoder cutpoints versus OALD;

- **Reason:** 'Preregistered' implies public registration; project records show an internal frozen protocol (7F m2).
- **Source report:** `reports/oald_48h` PROTOCOL_FROZEN.md and Phase 5B/5C reports; 7F search found no external registry entry
- **Verification status:** Text only.

#### m2-b: Section 5.1
- **Original wording (Phase 7D):**

> One hypothesis was preregistered in a frozen protocol (reverse direction, Section 5.4).

- **New wording (Phase 7G):**

> One hypothesis was pre-specified in an internally frozen protocol (reverse direction, Section 5.4); no entry in a public registry was found in the project records.

- **Reason:** As m2-a.
- **Source report:** As m2-a
- **Verification status:** Text only. The registry statement is limited to what 7F searched (project records).

#### m2-c: Section 5.4
- **Original wording (Phase 7D):**

> one primary hypothesis was preregistered: prevalence-matched

- **New wording (Phase 7G):**

> one primary hypothesis was pre-specified in it: prevalence-matched

- **Reason:** As m2-a.
- **Source report:** As m2-a
- **Verification status:** Text only.

#### m2-d: Section 6.4, paired differences
- **Original wording (Phase 7D):**

> reverse, preregistered primary (

- **New wording (Phase 7G):**

> reverse, internally protocol-frozen primary (

- **Reason:** As m2-a.
- **Source report:** As m2-a
- **Verification status:** Text only.

#### m2-e: Section 6.4, statistical status
- **Original wording (Phase 7D):**

> Only the reverse primary comparison was preregistered;

- **New wording (Phase 7G):**

> Only the reverse primary comparison was pre-specified in the internal frozen protocol;

- **Reason:** As m2-a.
- **Source report:** As m2-a
- **Verification status:** Text only.

#### m2-f: Section 6.6
- **Original wording (Phase 7D):**

> (preregistered primary: 

- **New wording (Phase 7G):**

> (internally protocol-frozen primary: 

- **Reason:** As m2-a.
- **Source report:** As m2-a
- **Verification status:** Text only.

#### m2-g: Section 10, Limitation 3
- **Original wording (Phase 7D):**

> only one hypothesis was preregistered.

- **New wording (Phase 7G):**

> only one hypothesis was pre-specified, in an internally frozen protocol (no public registration).

- **Reason:** As m2-a.
- **Source report:** As m2-a
- **Verification status:** Text only.

#### m3: Section 6.2, calibration
- **Original wording (Phase 7D):**

> (expected calibration error 0.085 to 0.098 versus 0.03 to 0.04 in-domain for fusion models, uncorrected by design)

- **New wording (Phase 7G):**

> (expected calibration error 0.069 to 0.098 versus 0.03 to 0.04 in-domain for fusion models, uncorrected by design)

- **Reason:** Range excluded the augmented gated models (0.069, 0.071).
- **Source report:** `reports/transfer_mimic/agefree_v1/04_RESULTS_TABLES.md` Table B1 ECE column (lines 24 to 29)
- **Verification status:** VERIFIED: fusion-model ECE values are 0.098, 0.085, 0.092, 0.069, 0.095, 0.071; range 0.069 to 0.098. The in-domain '0.03 to 0.04' was not re-verified (carried from 7B).

#### m4: Abstract, Results
- **Original wording (Phase 7D):**

> Prevalence-matched cutpoints computed from about 100 labelled stays raised macro-F1 in both directions (MC-MED to MIMIC: 0.333 to 0.481 with the cross-entropy encoder at n=1000; MIMIC to MC-MED: 0.413 to 0.484, also at n=1000), and were

- **New wording (Phase 7G):**

> Prevalence-matched cutpoints computed from labelled target stays raised macro-F1 in both directions (MC-MED to MIMIC: 0.333 to 0.481 with the cross-entropy encoder at n=1000; MIMIC to MC-MED: 0.413 to 0.484, also at n=1000; at n=100 the corresponding values were 0.468 and 0.475), and were

- **Reason:** Abstract said 'about 100 stays' but quoted n=1000 values (7F m4).
- **Source report:** Forward n=100: `POST_AUDIT_AND_CONCLUSION.md` line 29 (ce_uw 0.468). Reverse n=100: Phase 5C `RESULTS_TABLES.md` line 14 (ce_uw prev 0.475)
- **Verification status:** VERIFIED: 0.468 (forward ce_uw, n=100) and 0.475 (reverse ce_uw, n=100). Both already appear in Section 6.4 of 7D.

#### m6-a: Abstract, Methods
- **Original wording (Phase 7D):**

> 100 to 10,000 labelled target stays, and patient-level bootstrap intervals conditional on the trained encoders. All target cohorts

- **New wording (Phase 7G):**

> 100 to 10,000 labelled target stays, and patient-level bootstrap intervals conditional on the trained encoders. The forward-direction comparison reported here is a post-hoc, exploratory equalised-information re-analysis outside the frozen protocol. All target cohorts

- **Reason:** Forward numbers come from a post-hoc re-analysis (7F m6).
- **Source report:** `POST_AUDIT_AND_CONCLUSION.md` heading; Section 5.3
- **Verification status:** Text only.

#### m6-b: Section 5.3 (last sentence)
- **Original wording (Phase 7D):**

> which we treat as the reportable version.

- **New wording (Phase 7G):**

> which we treat as the reportable version. That re-analysis is post-hoc and exploratory and lies outside the frozen protocol.

- **Reason:** As m6-a.
- **Source report:** As m6-a
- **Verification status:** Text only.

#### m6-c: Table 4, forward block header
- **Original wording (Phase 7D):**

> (10 seeds × 10 draws; Phase 3 re-analysis; evaluation half)

- **New wording (Phase 7G):**

> (10 seeds × 10 draws; post-hoc equalised-information re-analysis, outside the frozen protocol; evaluation half)

- **Reason:** Replace internal jargon ('Phase 3') and disclose the post-hoc status.
- **Source report:** As m6-a
- **Verification status:** Text only.

#### m6-d: Section 6.4, note below Table 4
- **Original wording (Phase 7D):**

> intervals for the forward Phase 3 cells other than

- **New wording (Phase 7G):**

> intervals for the forward post-hoc re-analysis cells other than

- **Reason:** Remove jargon.
- **Source report:** As m6-a
- **Verification status:** Text only.

#### m7: Section 8, 'Why no recall floor is recommended' (last sentence)
- **Original wording (Phase 7D):**

> A safety-constrained calibration method was considered and not pursued, because the repository's own earlier work and the general methods in Section 2 already cover the construction.

- **New wording (Phase 7G):**

> A safety-constrained calibration method was considered and not pursued as a method contribution: no clinically justified constraint level exists, and the repository's own earlier work already implements a conformal risk-control construction for under-triage (`triagesafe/crc.py`). We make no broader prior-art claim, because the literature search was not systematic (Section 2).

- **Reason:** 7F m7: 'general methods in Section 2 already cover the construction' was an unsupported prior-coverage assertion.
- **Source report:** `reports/phase6a_safety_calibration/PHASE6A_FINAL_DECISION.md` items 1 and 6
- **Verification status:** Decision doc item 1 (no justified constraint) and item 6 (repo `triagesafe/crc.py` implements CRC for under-triage). The existence of `crc.py` was recorded in Phase 6A; not re-opened in 7G.

#### m10: Section 9, item (i)
- **Original wording (Phase 7D):**

> by a margin that a gradient-boosted model on the same features approaches;

- **New wording (Phase 7G):**

> by a margin that a gradient-boosted model on the same features approaches (this comparison was made with the with-age models only; Section 6.1);

- **Reason:** 7F m10.
- **Source report:** Section 6.1
- **Verification status:** Text only; matches 6.1 statement.

#### m11: Section 6.2, augmentation
- **Original wording (Phase 7D):**

> and about the same in-domain; this is one external dataset

- **New wording (Phase 7G):**

> and differed by between −0.008 and +0.013 in-domain (the +0.013 pair is discussed in Section 6.1); this is one external dataset

- **Reason:** 'About the same' hid a +0.013 pair (7F m11).
- **Source report:** `reports/final_research_audit/01_INDEPENDENT_EXPERIMENT_AUDIT.md` line 34 (in-domain effect -0.002, +0.013, -0.008)
- **Verification status:** VERIFIED: the three in-domain differences are -0.002, +0.013, -0.008.


## m9: supervisor package wording (NOT applied; proposal only)
The four Phase 7C files are existing files and the Phase 7G brief does not authorise editing them (Phase 7E did, for that phase only). Proposed replacements, to be applied only on your explicit instruction:

1. `SUPERVISOR_REVIEW_SUMMARY.md` line 7. Current: "...and the four minor ones (P4 to P7) have been addressed in the corrected manuscript (Section 5 below). They are no longer open." Proposed: "...and the four minor ones (P4 to P7) have been addressed in the corrected manuscript (Section 5 below), except that P4 is only partly resolved (the original '0.14 to 0.19' range could not be traced) and the OALD acronym expansion (P7) is still unknown."
2. `SUPERVISOR_REVIEW_SUMMARY.md` line 38. Current heading: "4. Issue status (the seven priority items)". Proposed: "4. Issue status (the priority items)" (the table now has ten rows, per 7F).
3. `SUPERVISOR_FEEDBACK_QUESTIONS.md` Q6. Current: "...6 seeds instead of the preregistered 10..." Proposed: "...6 seeds instead of the 10 seeds specified in the internally frozen protocol...".
4. `SUPERVISOR_REVIEW_SUMMARY.md` lines 21 and 31: "preregistered primary" and "preregistered reverse comparison" -> "internally protocol-frozen primary" / "reverse comparison pre-specified in the internal frozen protocol".
5. All four package files still point to the Phase 7D manuscript. If the Phase 7G copy becomes the version sent to the supervisor, those pointers and the changed wording of M-1 to M-4 (for example the abstract and Section 7) need a synchronisation pass like Phase 7E. This is a decision for you.
