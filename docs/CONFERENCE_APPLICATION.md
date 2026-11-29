# Conference application text (generic; adapt to the venue's form and word limits)

**Title:** TriageSafe: Retrieval-Augmented Emergency Severity Prediction with Conformal Under-Triage Control Across Hospitals

**Keywords:** emergency triage; Emergency Severity Index; under-triage; conformal risk control; retrieval-augmented prediction; sentence embeddings; distribution shift; external validation; MIMIC-IV-ED; MC-MED

**Short abstract (about 150 words):**
Emergency triage models are usually judged by accuracy, but the dangerous error is under-triage: giving a critical patient (ESI 1-2) a less urgent level. We study a conformal threshold that controls the rate of missed critical patients, and ask what happens at a different hospital. Using two US emergency departments (MIMIC-IV-ED and MC-MED, over 100,000 external visits), we propose a retrieval-augmented model that embeds the chief complaint, retrieves similar past cases and feeds their ESI distribution to a gradient-boosted model; the index can be extended with a new hospital's labels without retraining. Performance drops across hospitals, a threshold calibrated on one site overshoots its miss-rate target at the other, and retrieval gives small but consistent gains that are larger at the new hospital. We report paired bootstrap intervals, matched-miss baselines, shift diagnostics and negative results. Labels are noisy and nothing here is clinically validated.

**Contributions (3 bullets):**
1. A two-hospital study of an ESI under-triage threshold, with shift diagnostics and matched-miss baselines.
2. A retrieval-augmented triage model whose index can be extended at deployment; paired-bootstrap gains over the same model without retrieval.
3. A measurement of when the finite-sample conformal correction matters, plus a leakage-checked protocol and reported negative results.

**Ethics / data statement:** MIMIC-IV-ED and MC-MED are PhysioNet credentialed datasets used under their data use agreements. No patient-level data, embeddings or predictions are released; only aggregate results. The work is a research prototype, not a medical device, with no clinical or prospective validation.

**Code availability:** repository ROHAN-BHUTANI/MediTriageAI (branch `training-pipeline`); all paper tables are generated from result files by `scripts/ts_make_tables.py`.

**Honest limitations to mention if asked:** noisy nurse-assigned labels; two US sites only; gains are modest; the Hindi/Hinglish test is synthetic and partly circular; the strict miss target flags most patients; no clinician input.
