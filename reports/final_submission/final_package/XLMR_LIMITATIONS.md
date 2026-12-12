# XLM-R Experiment: Limitations

1. **Synthetic, AI-authored data; lexicon-derived labels.** No clinician review, no native-speaker review. Performance measures agreement with the authors' rules, not clinical truth.
2. **Exposed partitions.** Dev and eval were inspected during earlier dataset review. S2 eval was scored once here, but it is not a sealed independent test.
3. **Tiny family counts** (45 train, 16 dev, 25 eval; 2–7 families behind each urgent class). Documents from one family are near-paraphrases, so the effective sample is the family count. Bootstrap CIs are wide and overlap with TF-IDF.
4. **Single seed, single configuration, no variance estimate.** The 0.088 eval macro-F1 gain over TF-IDF is not statistically established; the dev gain (0.036) is within noise.
5. **Dev lacks INSUFF/OOS.** Checkpoint selection could not consider those classes; eval macro-F1 includes them and they inflate the gap (U1–U5-only gap 0.051).
6. **Reduced fine-tuning:** embedding matrix frozen (85.7 M of about 278 M parameters trained), max length 64, three epochs, CPU-only. Results for full fine-tuning may differ.
7. **Launch incident:** two identical runs overlapped briefly; one was stopped. A clean re-run was not performed (see `XLMR_TRAINING_REPORT.md`).
8. **Under-triage remains:** 30% (eval) of truly urgent documents get U3–U5 even from XLM-R; 66 of 160 INSUFF documents are called U1. Not suitable for any triage use. The rule-based red-flag screen is still required and is itself unvalidated.
9. **No cross-language generalisation test.** All four language forms were in training; per-language scores are slices of the same families.
10. **Not integrated:** the Streamlit prototype still uses the TF-IDF baseline; the new checkpoint is not wired into any app, and the old `xlm_roberta_large` checkpoint remains untrained. H1 consistency learning, specialist prediction and larger datasets were not attempted.
11. **Different labels from the old dual-head model:** this model predicts urgency in the HX 7-class set, not the 13 departments + S1–S5 head.
12. No claims of novelty, clinical validity, deployment readiness or prospective validation.
