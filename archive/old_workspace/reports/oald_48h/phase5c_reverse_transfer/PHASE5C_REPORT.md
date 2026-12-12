# Phase 5C report: MIMIC-IV-ED -> MC-MED reverse transfer (protocol-frozen exploratory replication)

**Status: protocol-frozen exploratory replication, NOT pristine confirmatory external validation.**
The MC-MED cohort was already used in earlier reverse-direction shift experiments (see PROTOCOL_FROZEN.md exposure list).

## What was run
- Protocol frozen and timestamped before training (`PROTOCOL_FROZEN.md`); code hashed in `code_frozen/`.
- Source: MIMIC-IV-ED train/val only. **MIMIC test partition never loaded.**
- Target: 60,837 MC-MED patients split by patient: dev (calibration draws only) / confirm (evaluation only); zero patient overlap asserted; one stay per patient per draw.
- **6 seeds (0,1,2,5,6,7), not 10**, via the pre-declared fallback (Addendum A/B; ~85 min per run). Only edit after freezing: the `SEEDS` list. Partial `ce_uw_s8` unused.
- n in {100,300,1000,3000,10000}, 10 draws each; patient-level bootstrap (200 reps).
- Note: the header of `RESULTS_TABLES.md` says "10 seeds" (auto-generated string). Correct value is **6 seeds x 10 draws**.
- Confirm set: 52,996 stays, 30,677 patients, 436 Critical stays.

## Primary preregistered hypothesis
"At n=1000, `ce_uw` prevalence-matched cutpoints beat OALD in macro-F1."
- n=1000: +0.081 [+0.073, +0.087]; sign positive at 5/5 sizes (+0.071 to +0.097).
- **Verdict: SUPPORTED. OALD again loses to the simple baseline** (same direction as the forward direction).

## Key numbers (macro-F1, n=1000)
| method | macro-F1 | High+Crit recall | Crit recall | severe under-triage | false escal. |
|---|---|---|---|---|---|
| source thresholds, no adaptation (n=0) | 0.413 | 0.611 | 0.467 | 0.389 | 0.205 |
| ce_uw temp+bias | 0.418 | 0.338 | 0.087 | 0.662 | 0.056 |
| **ce_uw prevalence cutpoints** | **0.484** | 0.539 | 0.284 | 0.461 | 0.150 |
| ord_out prevalence cutpoints | 0.482 | 0.547 | 0.305 | 0.453 | 0.156 |
| ce_uw macro-F1 cutpoints | 0.444 | 0.588 | 0.552 | 0.412 | 0.185 |
| ord_out OALD (O1) | 0.403 | 0.326 | 0.138 | 0.674 | 0.049 |

## Findings
- OALD is worse than prevalence cutpoints on the same ordinal scores by 0.065-0.095 (CI excludes 0 at every n). The target ordinal channel adds nothing; it is actively worse.
- OALD is barely above or below no adaptation (0.403 vs 0.413 at n=1000); it also pushes severe under-triage to ~0.67.
- Ordinal training (`ord_out`) did not help ranking: c-index 0.7925 vs 0.7952 (`ce_uw`), source-val macro-F1 0.595 vs 0.615. With prevalence cutpoints the two encoders tie (0.482 vs 0.484).
- Macro-F1-optimised cutpoints are *worse* than prevalence matching (-0.04), as in the forward direction.
- Gains are flat in n: prevalence cutpoints go 0.475 -> 0.490 from n=100 to 10,000. Little label benefit beyond a few hundred.
- **Safety caveat (important):** prevalence-matching raises macro-F1 (0.413 -> 0.484) but **lowers High+Critical recall** (0.611 -> 0.539) compared with the unadapted source thresholds. Severe under-triage rises 0.389 -> 0.461. Macro-F1 gain does not equal safer triage. Macro-F1 cutpoints keep recall ~0.59 but cost macro-F1.
- Calibration (ECE) of the probability methods is fine (0.008-0.035) but Brier is not improved by OALD (0.421 vs 0.412 for temp+bias), and temp+bias collapses Critical recall (0.05-0.14).

## Critical cases per calibration sample
| n | mean | min | max | draws with 0 Critical |
|---|---|---|---|---|
| 100 | 0.7 | 0 | 2 | 40% |
| 300 | 3.2 | 0 | 5 | 10% |
| 1000 | 10.4 | 4 | 14 | 0% |
| 3000 | 28.9 | 24 | 34 | 0% |
| 10000 | 89.7 | 71 | 103 | 0% |
- Any Critical-specific conclusion at n<=300 is statistically unsupported (0-5 Critical cases). Critical-recall CIs are wide for the same reason (confirm has only 436 Critical stays).

## Limitations (state in any write-up)
- Exploratory: MC-MED previously exposed; no pristine confirmation claimed.
- 6 seeds instead of 10 (pre-declared fallback, not outcome-driven).
- Bootstrap CIs resample confirm patients only; they do not capture seed or draw variance fully, nor encoder retraining variance.
- Only admission-free age-free inputs; temperature converted F->C; harmonised label = ESI-derived 4 classes. Clinical validity not claimed.
- Fixed source thresholds are not matched to target prevalence, so the n=0 vs adapted comparison mixes calibration and prevalence effects.

## Interpretation and recommendation
- Two directions (MC-MED->MIMIC, MIMIC->MC-MED) now agree: **the OALD/target ordinal channel does not help; a prevalence-matched cutpoint on a plain cross-entropy encoder is the strongest simple adapter** and ordinal source training gives no ranking benefit.
- Do not pursue OALD as the headline method. A defensible contribution, if any, is a negative/diagnostic result: most of the external drop is threshold shift (the Stage-1 decomposition), recoverable with a few hundred label-free-ish class counts, while safety-relevant recall is not automatically recovered.
- Suggested next (needs your authorization, no training started): (1) write up the diagnostic finding with the macro-F1 vs High+Critical-recall trade-off, (2) if more work is wanted, test a recall-constrained cutpoint rule rather than macro-F1, on a pre-registered, not-yet-seen target.
- Nothing committed or pushed. No existing results overwritten.
