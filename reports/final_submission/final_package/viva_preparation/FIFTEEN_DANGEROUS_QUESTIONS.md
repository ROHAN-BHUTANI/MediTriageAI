# The 15 most dangerous questions, with honest answers

1. **Where is the 17,996-row dataset?** I could not find it. I removed the claim; legacy files give 18,372 rows (15,141 unique) and the processed file 16,030.
2. **Are 89.9% and 88.0% real?** Not reproducible; the only checkpoint is untrained. I report them as unverified.
3. **Is XLM-R better than TF-IDF?** Higher scores, overlapping intervals, one seed: no claim.
4. **Why only one seed?** CPU-only, time-limited. It is exploratory and I say so.
5. **Did the duplicate process corrupt the result?** I cannot prove it did not; I disclose it and did not re-run. Re-running is the first next step.
6. **Is the data real?** No, synthetic and AI-authored with lexicon labels.
7. **Is your test set clean?** No sealed test exists; dev and eval were inspected.
8. **30% under-triage: is it safe?** No. It is not safe for any clinical use.
9. **Why predict U1 for vague text?** 66 of 160 INSUFF documents, from three families; likely third-person wording shortcut, untested.
10. **Did a clinician review it?** No clinician and no native speaker.
11. **What is novel?** I make no novelty claim; prior-art search is incomplete.
12. **Is the Hindi output real multilingual AI?** In the web app, no: lexicon re-rendering. In the research track, the models read the text as written.
13. **Does the app use your fine-tuned model?** No; its XLM-R tabs use an untrained checkpoint.
14. **Why freeze embeddings?** Memory limits on CPU; effect not measured.
15. **Could this go into a hospital?** No. It would need clinical validation, a sealed prospective evaluation, safety review and regulatory approval.
