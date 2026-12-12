# Simulated peer review - Round 2 (independent reviewer agent, read-only, on paper v3)

Recommendation at v3: workshop/conference **weak reject, borderline weak accept after fixes**; journal **reject**.

## Major weaknesses (ranked)
1. "CRC (ours)" row identical to the naive threshold; finite-sample benefit never shown at small n; argmax baseline is a strawman.
2. Operating point near-trivial (flags 75-85%; ~24% of MC-MED visits are critical, so flagging a random 95% also gives 5% miss). Need matched-miss baselines (random, vitals-only, logistic regression) and PPV.
3. Index-adaptation gain is tiny (AUROC 0.782 -> 0.786), no CI; missing baseline of retraining/fine-tuning on the same local labels; "index labels 0" is already locally calibrated, not zero-shot.
4. Language claims circular (index and test share one 100-entry lexicon); title over-reaches.
5. "Significant" is trivial at this N; CIs ignore seed/training variance; effect sizes are clinically small.
6. Shift not diagnosed (prevalence, ESI mix, feature differences).
7. Sealed-test statement weakened (smoke test; many models on one test split).

## Inconsistencies to fix
Abstract mixes VAL-B and test numbers; tab_ci/tab_shift/tab_safety MC-MED columns come from different models/splits; text "near-universal flagging" vs 0.849 at n=100; empty "--" columns in the language table; XLM-R "matches" GBM; promised items (calibration-scarcity rule, label-free reweighted CRC) absent.

## Fix list (all tracked in the revision)
1 naive vs CRC across n | 2 matched-miss baselines + PPV | 3 consistent models/splits in all tables | 4 fine-tune baseline, soften adaptation claim | 5 shift diagnostics | 6 reframe language as synthetic stress test | 7 effect sizes not "significant"; seed variance | 8 clarify sealed-test usage | 9 fix bibliography | 10 clean tables/text.
