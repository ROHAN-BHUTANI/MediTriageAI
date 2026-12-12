# Supervisor email: DRAFT ONLY. NOT SENT.

*Before sending, the author should fill the bracketed fields, choose the channel, and decide what to attach. The manuscript to send is the Phase 7G corrected copy (Draft 1.2): `reports/phase7g_manuscript_corrections/MEDiTRIAGEAI_MANUSCRIPT_PHASE7G.md`. Earlier copies (Draft 1.1 in Phase 7D, Draft 1 in Phase 7B) are superseded and should not be attached. Attach only the manuscript and review summary (aggregate results, no patient-level data). Nothing has been sent, uploaded or shared. Supervisor name and programme details are placeholders. **Author: please verify the sender line ("Rohan Bhutani") before use; it is unchanged from the earlier draft.***

**To:** [Supervisor name]
**Subject:** Request for feedback on an exploratory manuscript draft: cross-hospital transfer of ED triage models

Dear [Professor / Dr. surname],

I hope you are well. I would be grateful for your feedback on an early draft (Draft 1.2) of a research manuscript from my triage project. I want to be clear that this is **exploratory and not ready for submission**.

**What the draft is.** An exploratory, retrospective two-site study using MC-MED (Stanford) and MIMIC-IV-ED (BIDMC). It looks at (1) whether fusing complaint text and triage vitals helps within a hospital, (2) how much performance is lost when a model is moved to the other hospital, (3) how much simple threshold recalibration with a small labelled sample recovers, and (4) what recalibration does to high-acuity recall and false escalation. It proposes no new algorithm. One hypothesis I tested (a hospital-specific ordinal model with an admission head) did not beat simpler comparators, and the draft reports that as a negative result. In the reverse direction it also did not outperform temperature-and-bias recalibration or the fixed source thresholds; I make no claim of a consistent advantage in either direction.

**Main observations (all exploratory).** Fusion helps within a hospital but much of the gain does not carry across. Prevalence-matched cutpoints from labelled target stays gave the largest macro-F1 recovery of the rules I compared, but they recovered only part of the loss. I report two separately constructed estimates of the share recovered (about 58% in one direction, by a label-using, one-model upper bound; roughly one third in the other, by an approximate ratio against a reference value from a different cohort); they are not directly comparable. That recovery did not restore high-acuity sensitivity, and in one direction it fell. A recall floor is possible but costly in false escalation. For the rarest class (Critical), small calibration samples were too few in MC-MED; the finding differs by dataset and having a few Critical cases in MIMIC-IV-ED does not make estimation reliable.

**Important caveats.** All cohorts and partitions had been used in earlier project work, so none of the results is pristine external validation and no confirmation cohort exists. The draft makes no claim of clinical readiness, prospective validation or broad generalisability. The recall-floor operating curves (Table 5) are descriptive and in-sample, not independent validation, and may be optimistic. The forward-direction comparison is a post-hoc, exploratory re-analysis outside my frozen protocol, and the one pre-specified hypothesis is pre-specified only in an internal protocol, not a public registry. Open points: the local MC-MED file has fewer visits than the release description (unexplained, flagged in the draft); eight citation groups are pending and one related preprint (CRS-Triage) has not been read in full; the under-triage definition has not been reviewed by a clinician; some confidence intervals and all figures are missing; and one analysis script sits outside the repository. An earlier review of the draft found wording and disclosure issues that I corrected in this version and logged in correction registers.

**Where I would value your guidance.**
1. Whether the framing (exploratory diagnostic study with a negative result) is appropriate.
2. Whether the methodology and the handling of exposed cohorts are sound, and whether an untouched confirmation cohort is needed.
3. Whether my interpretation of the results is suitably cautious.
4. Whether the work is suitable for publication, and in what venue or form.

I have attached the manuscript draft (Draft 1.2), a short summary and a list of specific questions. [The manuscript contains aggregate results only; no patient-level data from the credentialed datasets is included.]

Thank you for your time. I am happy to walk you through it whenever convenient.

Kind regards,
Rohan Bhutani
[Programme / enrolment details if required]

*Suggested attachments (author to choose): `MEDiTRIAGEAI_MANUSCRIPT_PHASE7G.md` from `reports/phase7g_manuscript_corrections/` (or a PDF made by the author), `SUPERVISOR_REVIEW_SUMMARY.md`, `SUPERVISOR_FEEDBACK_QUESTIONS.md`; optionally `M1_M4_CORRECTION_REGISTER.md` and `MINOR_CORRECTIONS_REGISTER.md` from the Phase 7G folder. Do not attach the superseded Phase 7B or Phase 7D drafts.*
