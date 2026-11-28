# Simulated peer review - Round 1 (senior reviewer, harsh but fair)

**Paper:** TriageSafe: Distribution-Free Under-Triage Control and Language-Robust ESI Prediction on MIMIC-IV-ED
**Reviewer stance:** IEEE-journal-level (e.g. JBHI / Access) referee. Written BEFORE the upgrade work, to define what must change.
**Recommendation (current state): Major revision / reject-and-resubmit.** Suitable today only for a workshop or student venue.

## Summary of claims
A text+vitals XLM-R model with an imbalance-aware ordinal loss, a conformal-risk-control (CRC) layer bounding the rate at which
critical (ESI 1-2) patients are not flagged, and a synthetic Hindi/Hinglish robustness test.

## Strengths
- Clinically meaningful framing: under-triage, not accuracy.
- Honest protocol: patient-grouped splits, sealed test, no post-triage leakage, ablations with seeds.
- The guarantee is empirically checked on a sealed test set (observed miss rate stays at or below alpha on average).

## Major weaknesses (must fix)
1. **Single site, single era.** All evidence is MIMIC-IV-ED. CRC assumes exchangeability; the clinically relevant question is what happens
   at a *different hospital*. No external validation.  -> add MC-MED (Stanford, 2020-22) and study the guarantee under site shift.
2. **Novelty is thin as stated.** CRC, logit adjustment and Mondrian calibration are off-the-shelf. The contribution must be an *insight or
   protocol*, not a recombination. -> make shift-robust guarantee + label-efficient recalibration the central finding.
3. **The operating point is impractical.** Meeting a 5% critical-miss target flags ~73% of patients at ~52% precision. A reviewer will ask who
   benefits. -> report workload/benefit trade-off, compare against simple baselines (threshold on P(critical), cost-sensitive GBM),
   and improve the discriminator (critical AUROC).
4. **Weak baselines and no significance.** No bootstrap CIs, no paired tests, tabular baseline is untuned, no published-number comparison under a
   comparable protocol.  -> tuned GBM, ensemble, bootstrap CIs, paired bootstrap.
5. **Labels are noisy and this is not quantified.** ESI is assigned by nurses; guarantees are w.r.t. those labels. -> state inter-rater
   reliability from the literature, discuss the accuracy ceiling, and run a label-noise sensitivity analysis.
6. **Multilingual claim is overreaching.** The Hindi/Hinglish test is a lexicon rendering of English complaints, not patient speech; much of the
   gain may be lexicon matching. Native review of the lexicon is pending. -> keep as a *robustness stress test*, never as "Hindi triage".
7. **Headline model is a single run with no CI**; ablations use a 100k subsample, which weakens comparability to the headline.

## Minor
- Report calibration (ECE, reliability diagram), per-class results, confusion matrix, QWK with CIs.
- Specify exact feature list, class counts, hyper-parameters, seeds, hardware, runtime for reproducibility.
- Related work must be accurate and verified (several references are unchecked preprints).
- Abstract should state concrete numbers; keywords/index terms required in IEEE format.
- Ethics: credentialed data, no clinical validation, not a medical device; fairness audit only descriptive.

## Questions to the authors
- Does the guarantee survive a change of hospital? How many labelled local visits restore it?
- What is the clinical value of 73% flagging? Compare to the status-quo triage under-triage rate.
- How much of the XLM-R gain over TF-IDF+GBM is real once the GBM is tuned and given the same history features?

## Required experiments for acceptance
1. External validation on MC-MED + CRC under shift + recalibration curve (n = 100 ... 5,000 local labels).
2. Tuned GBM, XLM-R, and an ensemble; bootstrap 95% CIs; paired tests.
3. Label-noise sensitivity (flip rates consistent with literature inter-rater agreement).
4. Workload/benefit analysis and baselines for the safety layer.
5. Fresh, accurate related work with every reference verified.
