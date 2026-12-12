# Level 3: Strict evaluator questions

Honest answers to the hardest questions. Longer set: `../STRICT_EVALUATOR_QA.md`.

Every answer has: Spoken / Technical / Source / Follow-up. Report sections refer to `MediTriageAI_Final_Internship_Report.pdf`; code paths are relative to the repository root and were checked to exist.

## 1. The original report said 17,996 records. Where are they?
- **Spoken:** I could not find a file with that count, so I removed the claim. I do not present it as verified.
- **Technical:** Legacy CSVs total 18,372 rows (15,141 unique texts); the closest processed file has 16,030 rows (12,853 / 1,587 / 1,590). It came from 4,999 MTSamples transcriptions expanded to 19,996 raw rows.
- **Source:** `HISTORICAL_CLAIMS_AUDIT.md`; report 3.2, Table 3.1.
- **Follow-up:** Can you explain the gap? (No; I corrected the report instead of guessing.)

## 2. Are 89.9% and 88.0% real?
- **Spoken:** I cannot reproduce them, so I state them as not reproducible. The only checkpoint is untrained.
- **Technical:** A 25-step checkpoint scores 0.185 and 0.192; the step-0 checkpoint 0.035 and 0.269. A majority-class guess already gets 0.956 severity accuracy because 96% of labels are one class, so such a number would not show skill.
- **Source:** `HISTORICAL_CLAIMS_AUDIT.md`; report 3.4.
- **Follow-up:** Could a log exist elsewhere? (Possibly; I do not have one.)

## 3. You said 7 tokens; the code has 39. Explain.
- **Spoken:** The code initialises 39 variants. Only three overlap my original seven, so I corrected the report and kept the original as a proposal.
- **Technical:** Variants are spellings of canonical words such as nahin and nhi for nahi. Overlap: bhut, darad, tabiyat. Not in the code: drd, bkar, shans, shikayat.
- **Source:** `src/hinglish_perturbation.py` (`_VARIANT_TABLE`); `src/vocab_injection.py`; report 3.2.
- **Follow-up:** Which is correct for the old results? (Neither is tied to a verified result.)

## 4. Is XLM-R really better than TF-IDF?
- **Spoken:** I do not claim it. It scores higher, but the intervals overlap, there is one seed and the partitions are exposed.
- **Technical:** Eval macro-F1 0.625 versus 0.537; intervals 0.508–0.706 and 0.415–0.609. On U1–U5 only: 0.572 versus 0.521. Part of the eval gain comes from INSUFF and OOS, which dev does not contain.
- **Source:** `metrics_eval.json`; report Table 3.2 and 3.5.
- **Follow-up:** What would convince you? (Several seeds and a sealed set with non-overlapping intervals.)

## 5. You used one seed. Why should anyone trust it?
- **Spoken:** They should treat it as exploratory. One run cannot show that the difference is stable.
- **Technical:** Seed 20261214 only. CPU training took about 36 minutes per run, and the time left did not allow repeats. No variance estimate exists beyond the family bootstrap, which measures data sampling, not training randomness.
- **Source:** `XLMR_LIMITATIONS.md`; report 3.7.
- **Follow-up:** How would you fix it? (Five or more seeds with the same split.)

## 6. You ran two training processes. Does that invalidate the result?
- **Spoken:** I started two identical processes by mistake, stopped one, and the other finished. I disclose it and did not re-run cleanly.
- **Technical:** They use the same seed and settings. The risk is shared output files or CPU contention. I did not verify which process wrote which log lines, so I cannot rule out interference; a clean re-run is the proper fix.
- **Source:** `XLMR_TRAINING_REPORT.md`; report 3.7.
- **Follow-up:** Could you re-run now? (Yes, about 36 minutes, but I was told not to retrain in this phase.)

## 7. 66 of 160 INSUFF documents were predicted U1. Why?
- **Spoken:** All 66 come from three families, mostly third-person wording. My hypothesis is an authoring shortcut, but I did not test it.
- **Technical:** TF-IDF made the same mistake on 15 of 160. INSUFF text should ask for more information, so predicting the most urgent class is a real failure mode, though only three families stand behind it.
- **Source:** `metrics_eval.json`; `XLMR_EXPERIMENTAL_RESULTS.md`; report 3.7.
- **Follow-up:** How to test the hypothesis? (Rewrite those families in first person and re-score.)

## 8. The intervals overlap. What do you actually conclude?
- **Spoken:** That the data do not separate the two models. I conclude only that XLM-R is not clearly worse and that both under-triage.
- **Technical:** Wide intervals come from only 16 dev and 25 eval families. Overlap does not prove equality either; it means the test is under-powered.
- **Source:** `scripts/hx/exp_baselines_s2.py` (`cluster_boot`); report 3.5.
- **Follow-up:** Is that a negative result? (It is an inconclusive one, reported as such.)

## 9. The partitions are exposed. What does that do to your numbers?
- **Spoken:** They become development diagnostics, not an unbiased estimate. I did not tune on eval, but I had looked at it.
- **Technical:** Every family was seen in earlier dataset review, so a sealed partition does not exist in S2. Scores may be optimistic if any design choice was influenced by inspection.
- **Source:** `scripts/hx/build_splits_s2.py` (header note); `DATA_CARD.md`; report 3.7.
- **Follow-up:** What is the fix? (A new sealed set from independent authors.)

## 10. Is this clinically safe?
- **Spoken:** No. About 30% of urgent synthetic cases were rated less urgent. It is a research prototype and must not be used on patients.
- **Technical:** Safety would need clinician-defined labels, a prospective evaluation, error-cost analysis and regulatory review. The red-flag keyword screen is separate, small and unvalidated.
- **Source:** `RESEARCH_LIMITATIONS.md`; `prototype/safety.py`; report 3.7 and Chapter 5.
- **Follow-up:** What would clinical validation need? (Real patients, clinician labels, prospective study.)

## 11. Has any clinician or native speaker reviewed it?
- **Spoken:** No. The data and labels were not reviewed by clinicians or native speakers.
- **Technical:** Hindi and Romanized text quality was checked only by automated rules. Label correctness is relative to my lexicon, not to clinical practice.
- **Source:** `DATA_CARD.md`; report 3.2, 3.7.
- **Follow-up:** Could the Hindi be wrong? (Yes; I cannot exclude unnatural phrasing.)

## 12. What is novel in your work?
- **Spoken:** I do not claim novelty. My prior-art search is incomplete. The contribution is an audited methodology and an honest correction of earlier claims.
- **Technical:** Components are standard: XLM-R, TF-IDF, family-level splitting. The documented audit trail is what I can defend.
- **Source:** `FINAL_LITERATURE_REVIEW_AUDIT.md`; report Chapter 5.
- **Follow-up:** Then why is it a good project? (It shows disciplined evaluation and honest reporting.)

## 13. Why is it not deployable?
- **Spoken:** Under-triage, synthetic data, no clinical validation, no sealed test, and the fine-tuned model is not integrated.
- **Technical:** Also no authentication, database, monitoring or regulatory pathway; Track B needs local artifacts not in git.
- **Source:** `DEMO_README.md`; report 3.6, 3.7.
- **Follow-up:** What is the smallest next step? (Clean multi-seed re-run plus a sealed set.)

## 14. Is the Hindi and Hinglish output of the web app multilingual AI?
- **Spoken:** No. It is lexicon re-rendering of the English input.
- **Technical:** `render` replaces lexicon hits with Hindi or Hinglish words; the model only ever sees English. The research track is where models read the non-English text.
- **Source:** `dashboard/api.py` (the Hindi/Hinglish loop near line 90); `triagesafe/multilingual.py` (`render`); report 3.6.
- **Follow-up:** Why include it then? (As an interface demonstration only.)

## 15. Which of your results can an evaluator verify, and how?
- **Spoken:** All reported metrics are in saved JSON files and can be recomputed by the evaluation script.
- **Technical:** Checkpoint, dataset and split are identified by hash prefixes be8086677b83, b67c0ded3eb6 and 92e19162c764. `eval_xlmr.py` refuses a second evaluation run on the same output directory.
- **Source:** `results/xlmr_base_hx_urgency/metrics_*.json`, `manifest.json`; `scripts/xlmr/eval_xlmr.py`; `verify_consistency.py`.
- **Follow-up:** Is the checkpoint file in the repository? (Locally under results/; it is large and not meant for git.)
