# Questions for the supervisor

**Manuscript these questions refer to:** `reports/phase7g_manuscript_corrections/MEDiTRIAGEAI_MANUSCRIPT_PHASE7G.md` (Phase 7G corrected copy, **Draft 1.2**; exploratory, not submission-ready). Superseded and not for review: the Phase 7D copy (Draft 1.1) and the original Phase 7B draft (both kept unchanged).

Grouped by what the answer changes. Please answer the ones in bold first.

## A. Framing and contribution
1. **Is "exploratory two-site diagnostic study" an acceptable framing, given there is no new algorithm and the one hypothesis tested (OALD) is a negative result?** Would you rather it be written as a negative-results / evaluation-practice paper?
2. Is the main contribution (macro-F1 recovery is not safety recovery; the Critical class could not be estimated from small samples in MC-MED; simple prevalence-matched cutpoints are hard to beat) strong enough, or does it need an additional analysis to be worth a paper?
3. Which venue type is realistic for this scope (clinical informatics workshop, ML-for-health journal, data-science conference)? Is a preprint appropriate before any venue decision?
4. Should OALD stay in the main text, move to an appendix, or be shortened? It is currently a long part of Sections 4 and 6.

## B. Methodology
5. **Both cohorts and all partitions are exposed. Is it acceptable to call this development-stage work, or do you want a genuinely untouched confirmation cohort before any submission?** If yes, what source (for example another credentialed dataset) would you accept, and should this need new data-access approval?
6. The reverse experiment used 6 seeds instead of the 10 seeds specified in the internally frozen protocol (compute limit; fallback declared before results). Is that adequate, or should it be rerun or reported only as a limitation?
7. Reverse source models all stopped at the 15-epoch cap. Is a check or retraining required before the results are trusted?
8. Intervals exclude encoder-retraining variance and have no multiplicity control. What uncertainty reporting do you expect for an exploratory paper?
9. The strongest rule (prevalence-matched cutpoints) uses target class counts, so it is not label-free. Is the manuscript's description clear enough, and is the comparison fair?
10. Is the age-free restriction (needed because MIMIC-IV-ED lacks age) a serious limitation for clinical relevance?

## C. Interpretation
11. **Severe under-triage is defined as 1 − High+Critical recall, a project definition. Do you know a clinician who can review it, or a standard definition we should adopt?** A clinician review is outstanding.
12. The four-class ESI merge (4 and 5 → Low) is a project choice. Should the five-class version be reported instead or as well?
13. Are the cautious explanations in Sections 7 and 9 (threshold vs ranking; why OALD underperformed) acceptable as hypotheses, or should some be removed because they are untested?
14. Is the "recall floor" analysis (illustrative 0.7/0.8/0.9, no clinical justification) worth keeping, or does it invite over-reading?

## D. Data and ethics
15. **The local MC-MED file has 106,293 visits but the release describes 118,385. Do you know of a version or filter that explains this, or should the author re-download and re-verify (needs your approval because it is new data handling)?** The corrected manuscript still marks this UNRESOLVED.
16. Is the data-use statement sufficient for two credentialed PhysioNet datasets (no patient-level data in the manuscript), and who must sign off at the university?
17. Which author list, affiliations, funding and ethics wording does the university expect?

## E. Literature and process
18. Eight citation groups are pending and CRS-Triage (which reports MC-MED results) was not read in full. How thorough a literature search is expected (databases, dates), and may it be documented as a short appendix?
19. Should the authors' own earlier manuscript (`paper/triagesafe.tex`) be cited, and how should it be distinguished from this one?
20. Several historical project reports contain known errors (a "10 seeds" header; an age-removal sentence; stale "sealed test" wording). Do you want them corrected in place, or left as historical records with this manuscript's register as the authority?
21. Do you want the figures (F1–F10 specs exist, none generated) before or after your first read? Two need re-inference from saved checkpoints.

## F. Added in Phase 7E (about the corrected manuscript)
22. **Table 5 (the recall-floor operating curves) is in-sample and descriptive: cutpoints are set and evaluated on the same target-development half (six seeds, both directions).** Is that acceptable as a descriptive illustration, or should the table be rebuilt on held-out data, or moved to a supplement? It is not presented as independent validation.
23. The share of cross-hospital macro-F1 loss recovered by threshold movement is about 58% forward (label-using decomposition, one model, an upper bound) and roughly one third reverse (a crude ratio against a different-cohort reference; no reverse decomposition exists). Draft 1.2 reports them separately and states that they are not directly comparable; is reporting both acceptable on that basis, or should the reverse estimate be dropped until a decomposition is run (new analysis, needs your authorization)?
24. Critical recall is quoted in three settings of the same model (n=1000 draws on the development remainder; Table 5 in-sample curves; Table 4 evaluation half). Is the distinction clear enough for a reader?
25. Tables 4 and 5 differ in seeds (forward ten vs six), partition and cutpoint source. Should Table 5 be re-run on the same ten forward seeds for consistency (new compute; needs your authorization)?

## F2. Added in Phase 7H (about Draft 1.2)
26. Reverse-direction OALD (0.403) did not outperform temperature+bias (0.418) or fixed source thresholds (0.413); in the forward direction it did, by small margins. Draft 1.2 says so and claims no consistent advantage. Is OALD still worth keeping in the main text as a reported negative result?
27. The forward-direction results (Table 4, forward block) come from a post-hoc, exploratory equalised-information re-analysis outside the frozen protocol, run after the first forward analysis was found to give some rules extra information. Is that acceptable as the reportable version, or should the forward experiment be repeated under a new frozen protocol (new compute; needs your authorization)?
28. The Critical-case scarcity finding holds for MC-MED (0.82% Critical) and is not shown identically for MIMIC-IV-ED (5.7%, at least 2 Critical cases at n=100). Should the dataset-specific wording stay as it is, or do you want an extra analysis of Critical-rule performance by Critical count in MIMIC-IV-ED (new analysis; needs your authorization)?

## G. What I would like from you
A go/no-go on the framing (Q1), the exposure question (Q5), the MC-MED discrepancy (Q15), and the clinician review (Q11). The others can follow.
