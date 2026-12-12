# Level 3: Strict evaluator questions

Honest answers. Full longer set: `../STRICT_EVALUATOR_QA.md`.

**Your original report said 17,996 records. Where are they?** Spoken: I cannot find a file with that count. Legacy files total 18,372 rows with 15,141 unique texts, and the processed file has 16,030. I do not present 17,996 as verified. Source: `HISTORICAL_CLAIMS_AUDIT.md`. Follow-up: Can you explain the gap? (No; I removed the claim rather than guess.)

**You reported 89.9% and 88.0%. Are they real?** Spoken: I cannot reproduce them. The only checkpoint is untrained, a 25-step checkpoint scores 0.185 and 0.192, and a majority guess gets 95.6% severity accuracy anyway. I report them as not reproducible. Follow-up: Could a log exist elsewhere? (Possibly; I have none.)

**Why 39 tokens when you wrote 7?** Spoken: The code initialises 39 variants; only three overlap my original seven. I corrected the report. Source: `src/vocab_injection.py`. Follow-up: Which three? (bhut, darad, tabiyat.)

**Is XLM-R really better than TF-IDF?** Spoken: No claim. Higher point scores, overlapping intervals, one seed. Follow-up: What would convince you?  (Several seeds and a sealed test.)

**Only one seed. Why trust it?** Spoken: You should not treat it as established. It is an exploratory run. Follow-up: Why one seed? (CPU only, about 36 minutes per run, time limit.)

**You ran two training processes. Does that invalidate the result?** Spoken: I started two identical processes by mistake and stopped one; the saved log and checkpoint come from the one that finished. I did not do a clean re-run, so I disclose it. Follow-up: Could they have interfered? (They would compete for CPU, not share state; I did not verify beyond that.)

**66 of 160 INSUFF predicted U1. Explain.** Spoken: All 66 come from three families, mostly third-person wording. My hypothesis is an authoring shortcut; I did not run an ablation. This is a real failure: a vague text becomes a critical alert. Follow-up: How to test? (Rewrite those families in first person and re-score.)

**Confidence intervals overlap.** Spoken: Right. They are wide because only 16-25 families exist. I make no superiority claim. 

**The partitions are exposed.** Spoken: Yes: I inspected dev and eval while developing, so there is no sealed test set. Scores are development diagnostics. Follow-up: What is the fix? (A new sealed set from independent authors.)

**Is this clinically safe?** Spoken: No. 30% of urgent synthetic cases were rated less urgent. It is not a medical device and must not be used on patients.

**Has any clinician validated it?** Spoken: No clinician and no native speaker reviewed the data or labels.

**What is novel?** Spoken: I do not claim novelty; my prior-art search is incomplete. The contribution is the audited methodology and corrected record.

**Why is it not deployable?** Spoken: Under-triage, synthetic data, no clinical validation, no sealed test, no integration of the fine-tuned model, no authentication or monitoring.

**Hindi output in the web app: is that multilingual AI?** Spoken: No. It is lexicon re-rendering of the English input. Source: `dashboard/api.py:90`.

**Which results are verified?** Spoken: Those in `metrics_*.json`, recomputable from `scripts/xlmr/eval_xlmr.py`; checkpoint, dataset and split are identified by hash prefixes be8086677b83, b67c0ded3eb6, 92e19162c764.
