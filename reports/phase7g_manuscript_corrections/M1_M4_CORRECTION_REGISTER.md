# Phase 7G: M-1 to M-4 correction register

New manuscript: `MEDiTRIAGEAI_MANUSCRIPT_PHASE7G.md` (Draft 1.2). Starting file: `reports/phase7d_manuscript_corrections/MEDiTRIAGEAI_MANUSCRIPT_CORRECTED.md` (Draft 1.1, unchanged, hash `935A0C20A189E7898DC6040784E7D83238ADCFF3E596F16D75F477B3F52255EC`). Audit source: `reports/phase7f_final_audit/FINAL_SUPERVISOR_PACKAGE_AUDIT.md`. Wording and disclosure changes only. No result, confidence interval or analysis was added, removed or recomputed. Each edit was applied by exact-string replacement that had to match exactly once in Draft 1.1.


## M-1: Table 5 in-sample status carried to every statement that rests on it

#### M1-a: Abstract, Results (recall-floor sentence)
- **Original wording (Phase 7D):**

> Imposing a High+Critical recall floor of 0.70, 0.80 and 0.90 lowered macro-F1 by about 0.013, 0.04 and 0.09 and raised false escalation to about 0.27, 0.39 and 0.57 in that direction.

- **New wording (Phase 7G):**

> In a descriptive, in-sample analysis (cutpoints set and evaluated on the same development half, six seeds; not independent held-out validation and possibly optimistic), imposing a High+Critical recall floor of 0.70, 0.80 and 0.90 lowered macro-F1 by about 0.013, 0.04 and 0.09 and raised false escalation to about 0.27, 0.39 and 0.57 in that direction.

- **Reason:** Abstract used Table 5 numbers without the in-sample qualifier (7F M-1).
- **Source report:** Table 5 (reverse columns); Phase 6A output JSON; `reports/phase6a_safety_calibration/PHASE6A_FINAL_DECISION.md` item 2; Section 5.5
- **Verification status:** Numbers 0.013/0.04/0.09 and 0.27/0.39/0.57 unchanged; they match Table 5 reverse rows (checked programmatically in 7F: 0 mismatches). 'Six seeds' matches Section 5.5 and the Phase 6A script SEEDS.

#### M1-b: Section 5.5 (end of first paragraph)
- **Original wording (Phase 7D):**

> This analysis did not examine the evaluation halves.

- **New wording (Phase 7G):**

> This analysis did not examine the evaluation halves. The population operating curves of Table 5 are descriptive and in-sample: cutpoints were set and evaluated on the same development half, so they are not independent held-out validation and may be optimistic; the size of any such optimism was not quantified.

- **Reason:** Keep the full methodological explanation in 5.5 and add the explicit 'not held-out, possibly optimistic, unquantified' statement (7F M-1, unresolved item 5).
- **Source report:** Section 5.5 item (iii); Phase 6A script (population Pareto on development half)
- **Verification status:** Text only; no new number.

#### M1-c: Section 5.5 (R grid)
- **Original wording (Phase 7D):**

> evaluated rules that set the Medium-to-High cutpoint so that sample High+Critical recall reaches an illustrative floor R (0.7, 0.8, 0.9),

- **New wording (Phase 7G):**

> evaluated rules that set the Medium-to-High cutpoint so that sample High+Critical recall reaches an illustrative floor R (Table 5 reports R = 0.5, 0.6, 0.7, 0.8, 0.9 and 0.95; the estimation analyses of Section 8 are described for 0.7, 0.8 and 0.9),

- **Reason:** Minor m5: text listed only three R values while Table 5 has six.
- **Source report:** Table 5 row labels; `PHASE6A_FINAL_DECISION.md` items 2 and 3
- **Verification status:** R values match Table 5 row labels. 'Described for 0.7, 0.8, 0.9' matches Section 8 text (CP counts 9, 14, 29) and the Phase 6A decision note (R=0.7 to 0.9).

#### M1-d: Table 5 caption
- **Original wording (Phase 7D):**

> cutpoints set and evaluated on the same development half, so descriptive and in-sample; bootstrap CI

- **New wording (Phase 7G):**

> cutpoints set and evaluated on the same development half, so descriptive and in-sample, not held-out validation and possibly optimistic; bootstrap CI

- **Reason:** Make the caption state the consequence, not only the mechanism.
- **Source report:** Section 5.5
- **Verification status:** Text only.

#### M1-e: Section 8, trade-off heading line
- **Original wording (Phase 7D):**

> **Trade-off with a recall floor (descriptive, target-development half, six seeds in both directions, frozen scores; see Section 5.5 for how this differs from Table 4).**

- **New wording (Phase 7G):**

> **Trade-off with a recall floor (descriptive and in-sample, target-development half, six seeds in both directions, frozen scores; not held-out validation and possibly optimistic; see Section 5.5 for how this differs from Table 4).**

- **Reason:** Heading already said 'descriptive'; add 'in-sample' and the consequence.
- **Source report:** Section 5.5
- **Verification status:** Text only.

#### M1-f: Section 8, paragraph after Table 5 (first sentence)
- **Original wording (Phase 7D):**

> Raising the floor from the prevalence-matched value to 0.70 cost about

- **New wording (Phase 7G):**

> In this descriptive, in-sample analysis, raising the floor from the prevalence-matched value to 0.70 cost about

- **Reason:** The cost figures (0.013, 0.003, 0.04, 0.027, 0.09, 27% to 47%) come from Table 5.
- **Source report:** Table 5
- **Verification status:** Text only; numbers unchanged.

#### M1-g: Section 8, paragraph after Table 5 (last sentences)
- **Original wording (Phase 7D):**

> These curves are operating points on frozen scores, not a calibrated procedure, and bootstrap bands resample development patients only.

- **New wording (Phase 7G):**

> These curves are operating points on frozen scores, not a calibrated procedure; bootstrap bands resample development patients only, and, being in-sample, the curves are not held-out estimates and may be optimistic.

- **Reason:** Cover the remaining Table 5 statements in the paragraph (fixed-threshold comparison).
- **Source report:** Section 5.5; Table 5 caption
- **Verification status:** Text only.

#### M1-h: Section 8, Critical-recall settings
- **Original wording (Phase 7D):**

> reverse 0.209 and forward 0.377 on the full-development-half population curves of Table 5;

- **New wording (Phase 7G):**

> reverse 0.209 and forward 0.377 on the full-development-half population curves of Table 5 (in-sample);

- **Reason:** Table 5-derived values should carry the status wherever they appear.
- **Source report:** Phase 6A output JSON
- **Verification status:** Numbers unchanged (0.209, 0.377 as in 7D and 7F).

#### M1-i: Section 9, item (v)
- **Original wording (Phase 7D):**

> (v) an explicit recall floor can be bought but at a steep false-escalation cost, and it cannot be estimated for the rarest class from small samples.

- **New wording (Phase 7G):**

> (v) in a descriptive, in-sample analysis (Table 5; cutpoints set and evaluated on the same development half, so not held-out validation and possibly optimistic), an explicit recall floor could be reached but at a steep false-escalation cost, and in MC-MED it could not be estimated for the rarest class (Critical) from small samples (Section 8).

- **Reason:** M-1 (in-sample status) and M-4 (scope to MC-MED) in one rewrite of the same sentence.
- **Source report:** Section 8; Table 5
- **Verification status:** Text only; no new number.

#### M1-j: Section 11, Conclusion (also M-4)
- **Original wording (Phase 7D):**

> and imposing a recall floor was costly in false escalations and could not be estimated for Critical cases from small samples.

- **New wording (Phase 7G):**

> and, in a descriptive in-sample analysis (cutpoints set and evaluated on the same development half; not held-out validation and possibly optimistic), imposing a recall floor was costly in false escalations; in MC-MED, where Critical stays are rare (0.82%), Critical-specific behaviour could not be estimated from small calibration samples.

- **Reason:** M-1 and M-4 in the conclusion.
- **Source report:** Section 8; Phase 6A `DATA_AND_PARTITION_AUDIT.md` line 34
- **Verification status:** 0.82% matches Section 3.1 and Phase 6A CALIBRATION_FEASIBILITY (reverse: Critical is 0.82%).

#### M1-k: Section 10, Limitations (new items 17 and 18)
- **Original wording (Phase 7D):**

> mean these models must not be used to triage patients or to rule out critical illness.

- **New wording (Phase 7G):**

> mean these models must not be used to triage patients or to rule out critical illness.
17. **Table 5 is descriptive and in-sample.** The recall-floor operating curves (Table 5, and the abstract, Section 8, Section 9 and Section 11 statements that rest on them) set cutpoints and are evaluated on the same development half. They are not independent held-out validation and may be optimistic; the size of the optimism was not quantified. Any High+Critical floor result is therefore an operating-point description on frozen scores, not an estimate of deployable performance.
18. **Post-hoc forward re-analysis.** The forward-direction cells of Table 4 come from an equalised-information re-analysis run after the first forward analysis was found to give some rules extra information (Section 5.3). It lies outside the frozen protocol, is post-hoc and exploratory, and several of its cells have no confidence interval.

- **Reason:** 7F: Limitations list did not mention Table 5 (M-1) or the post-hoc nature of the forward re-analysis (m6). Appended as 17 and 18 so existing limitation numbers (referenced elsewhere) stay stable.
- **Source report:** Section 5.3, 5.5; `reports/oald_48h/POST_AUDIT_AND_CONCLUSION.md` heading (post-hoc diagnostic outside the frozen protocol)
- **Verification status:** Text only; no new number.


## M-2: threshold-recovery estimates described separately, not as a like-for-like comparison

#### M2-a: Abstract, Conclusions
- **Original wording (Phase 7D):**

> moving thresholds recovered part of the macro-F1 lost across hospitals, to different extents in the two directions: about 58% in the MC-MED to MIMIC direction by a label-using decomposition for one model (an upper bound), and roughly one third in the MIMIC to MC-MED direction by an approximate ratio against a different-cohort reference value (the MIMIC source-validation partition). Both are exploratory, label-informed estimates, not label-free, prospective or guaranteed calibration performance.

- **New wording (Phase 7G):**

> moving thresholds recovered part of the macro-F1 lost across hospitals. Two separately constructed estimates are reported and must not be read as a direct comparison. (a) MC-MED to MIMIC: a label-using decomposition for the concatenation model suggests that about 58% of its macro-F1 loss is recoverable by re-choosing cutpoints (an oracle-cutpoint upper bound). (b) MIMIC to MC-MED: the realised gain of prevalence-matched cutpoints (`ce_uw`) is roughly one third of the gap to a reference value from a different cohort (the MIMIC source-validation partition; an approximate ratio, not a decomposition). They differ in model, method and reference value, and no shared range or general conclusion is drawn from them. Both are exploratory, label-informed estimates, not label-free, prospective or guaranteed calibration performance.

- **Reason:** 7F M-2: the two figures are not like-for-like; abstract placed them side by side ('to different extents').
- **Source report:** Section 6.3; Section 7; `reports/oald_48h/phase5c_reverse_transfer/RESULTS_TABLES.md` (0.615, 0.413, 0.484); 7F audit 3b
- **Verification status:** Figures 58% and ~35% unchanged. Arithmetic re-checked: (0.484-0.413)/(0.615-0.413) = 0.071/0.202 = 35.1%. Forward shares 0.109/0.189 = 57.7%.

#### M2-b: Section 6.3 (last sentence of first block)
- **Original wording (Phase 7D):**

> These are upper bounds that use target labels, for one model family.

- **New wording (Phase 7G):**

> These are upper bounds that use target labels, for one model family. This decomposition was run only in the forward direction; the reverse estimate in Section 7 is a different kind of quantity and the two are not comparable.

- **Reason:** Cross-reference so the decomposition is not read as direction-general.
- **Source report:** Section 7
- **Verification status:** Text only.

#### M2-c: Section 7, reverse paragraph (end)
- **Original wording (Phase 7D):**

> it is given only to show that the forward figure does not generalise to the reverse direction. Neither estimate should be read as a label-free calibration guarantee.

- **New wording (Phase 7G):**

> it is given only as a rough descriptive indication for the reverse direction. **The forward figure (about 58%) and the reverse figure (about 35%) are different kinds of quantity and must not be read as a direct comparison.** They differ in the model (concatenation versus `ce_uw`), in the method (a label-informed oracle-cutpoint upper bound versus the realised gain of a prevalence-matched rule) and in the reference value (the same model's MC-MED test macro-F1, 0.559, versus the MIMIC source-validation macro-F1 of `ce_uw`, 0.615); in both cases the reference comes from a different cohort with a different class mix from the target. No shared range or general conclusion about the threshold share of the loss is drawn from the two figures. Neither estimate should be read as a label-free calibration guarantee.

- **Reason:** 7F M-2: the sentence 'shows that the forward figure does not generalise' is not supported by a non-like-for-like ratio.
- **Source report:** Section 6.2 (0.559 to 0.370; prevalence 0.85% versus 5.7%); `RESULTS_TABLES.md` (0.615)
- **Verification status:** 0.559 and 0.615 appear in 7D (Table 1, Section 7). Class-mix difference between MC-MED and MIMIC is in Section 6.2.

#### M2-d: Section 7 (ranking limitation sentence; also m8)
- **Original wording (Phase 7D):**

> The remaining gap between recalibrated performance (about 0.48) and in-domain performance (0.56) is consistent with ranking limitation.

- **New wording (Phase 7G):**

> In the forward direction, the remaining gap between recalibrated performance (about 0.48) and in-domain performance (0.56) is consistent with ranking limitation; no corresponding statement is made for the reverse direction, whose in-domain reference (0.615) comes from a different cohort.

- **Reason:** 7F m8: the 0.48 vs 0.56 comparison is forward only.
- **Source report:** Table 4; Table 1
- **Verification status:** 0.481 forward prevalence rule; 0.559 concatenation in-domain; unchanged.

#### M2-e: Section 9, item (iii)
- **Original wording (Phase 7D):**

> the share of loss this represents differs by direction (about 58% forward by an exploratory, label-using, one-model upper bound; roughly one third reverse by an approximate ratio, see Section 7);

- **New wording (Phase 7G):**

> two separately constructed estimates of the share of loss this represents are reported (about 58% forward, an exploratory, label-using, one-model oracle-cutpoint upper bound; roughly one third reverse, an approximate realised-gain ratio against a different-cohort reference); they are not comparable like for like and no common range is drawn (Section 7);

- **Reason:** 7F M-2.
- **Source report:** Section 7
- **Verification status:** Figures unchanged.

#### M2-f: Section 11, Conclusion
- **Original wording (Phase 7D):**

> (about 58% forward by an exploratory label-using decomposition for one model, an upper bound; roughly one third reverse by an approximate ratio against a different-cohort reference)

- **New wording (Phase 7G):**

> (two separately constructed, non-comparable estimates: about 58% forward, an exploratory label-using oracle-cutpoint upper bound for one model; roughly one third reverse, an approximate realised-gain ratio against a different-cohort reference)

- **Reason:** 7F M-2.
- **Source report:** Section 7
- **Verification status:** Figures unchanged.


## M-3: OALD site-threshold claim scoped to the forward direction

#### M3-a: Section 6.6, H2
- **Original wording (Phase 7D):**

> H2 (site thresholds help) only against fixed thresholds and temperature-and-bias;

- **New wording (Phase 7G):**

> H2 (site-specific thresholds help) was supported only in the MC-MED to MIMIC direction and only against fixed thresholds and temperature-and-bias (forward OALD 0.372 versus 0.333 and 0.342 for fixed source thresholds and 0.361 for temperature-and-bias); in the MIMIC to MC-MED direction OALD (0.403) did not outperform temperature-and-bias (0.418) or fixed source thresholds (0.413), so no consistent advantage across the two directions is shown;

- **Reason:** 7F M-3: the statement was true forward only.
- **Source report:** Reverse: `reports/oald_48h/phase5c_reverse_transfer/PHASE5C_REPORT.md` lines 23, 24, 28 and `RESULTS_TABLES.md` lines 7, 33, 36. Forward: `POST_AUDIT_AND_CONCLUSION.md` Phase 3 table; Table 4
- **Verification status:** VERIFIED against Phase 5C before editing: n=1000 rows fixed 0.413 [0.408,0.418]; ce_uw temp+bias 0.418 [0.409,0.427]; ord_out OALD 0.403 [0.392,0.412]. Forward values equal Table 4 (0.372; 0.333/0.342; 0.361). Wording says 'did not outperform' (point estimates), not a significance claim; the OALD and fixed-threshold intervals overlap.

#### M3-b: Section 6.4, paired differences (last sentence)
- **Original wording (Phase 7D):**

> Reverse-direction OALD (0.403) was close to no adaptation (0.413);

- **New wording (Phase 7G):**

> Reverse-direction OALD (0.403) was close to no adaptation (0.413) and below temperature-and-bias (0.418);

- **Reason:** Make 6.4 consistent with the corrected 6.6.
- **Source report:** Phase 5C `RESULTS_TABLES.md` lines 33, 36
- **Verification status:** Verified as for M3-a.


## M-4: Critical-case scarcity claim scoped by dataset

#### M4-a: Abstract, Conclusions
- **Original wording (Phase 7D):**

> and Critical-class behaviour could not be estimated from small calibration samples.

- **New wording (Phase 7G):**

> and, in MC-MED (0.82% Critical), Critical-class behaviour could not be estimated from small calibration samples; in MIMIC-IV-ED (5.7% Critical) small samples did contain Critical cases, which does not by itself establish reliable estimation or a safety guarantee.

- **Reason:** 7F M-4: the scarcity claim is shown for MC-MED, not identically for MIMIC-IV-ED.
- **Source report:** `reports/phase6a_safety_calibration/DATA_AND_PARTITION_AUDIT.md` lines 34 and 41; `CALIBRATION_FEASIBILITY.md` lines 15 and 24; `PHASE6A_FINAL_DECISION.md` item 4
- **Verification status:** 0.82% and 5.7% match Section 3 and Phase 6A. 'At n=100: 37% zero-Critical (MC-MED); min 2 Critical (MIMIC)' verified in DATA_AND_PARTITION_AUDIT lines 34 and 41. No new statistic added.

#### M4-b: Section 8, Critical-case scarcity (last sentences)
- **Original wording (Phase 7D):**

> In MIMIC-IV-ED (Critical 5.7%) all classes were present at every size (at least 2 Critical cases at n = 100); this is a property of that cohort, not a transferable result.

- **New wording (Phase 7G):**

> The two cohorts differ in Critical prevalence (MC-MED 0.82%, MIMIC-IV-ED 5.7%), and calibration samples are drawn from the target hospital, so the scarcity described above was shown with MC-MED as the target (MIMIC to MC-MED direction) and not identically in both directions. With MIMIC-IV-ED as the target (MC-MED to MIMIC direction) all classes were present at every size (at least 2 Critical cases at n = 100); this is a property of that cohort, not a transferable result, and having at least two Critical cases does not establish reliable Critical-specific estimation or a dependable safety guarantee.

- **Reason:** 7F M-4; user instruction to distinguish the two datasets and to state that a few Critical cases do not establish reliable estimation.
- **Source report:** `DATA_AND_PARTITION_AUDIT.md` line 41 ('all 4 classes are present at every n (n=100: min 2 Critical)'); `CALIBRATION_FEASIBILITY.md` lines 15 and 24 (reverse target Critical 0.82%, forward 5.7%)
- **Verification status:** Direction/target mapping re-read in Sections 5.3 and 5.4 (calibration samples are drawn from the target development half). No new number.

#### M4-c: Section 10, Limitation 7
- **Original wording (Phase 7D):**

> 7. **Small Critical-class calibration samples.** In MC-MED, Critical-specific conclusions at n ≤ 300 are unsupported and guarantee-style statements need thousands of stays.

- **New wording (Phase 7G):**

> 7. **Small Critical-class calibration samples.** In MC-MED, Critical-specific conclusions at n ≤ 300 are unsupported and guarantee-style statements need thousands of stays. In MIMIC-IV-ED (Critical 5.7%) small samples did contain Critical cases (at least 2 at n = 100), which does not establish reliable Critical-specific estimation or a dependable safety guarantee there.

- **Reason:** Scope the limitation by dataset (M-4).
- **Source report:** Phase 6A DATA_AND_PARTITION_AUDIT line 41
- **Verification status:** No new number; 'at least 2' already in 7D Section 8.


## Edits that touch more than one correction
M1-i and M1-j fix M-1 and M-4 in the same sentence. M2-d also corrects minor item m8. M1-c is minor item m5 and sits in Section 5.5 next to M-1.
