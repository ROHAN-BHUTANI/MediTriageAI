# Post-Audit, Exploratory Diagnostic and Research Conclusion
Original 11 deliverables, predictions, checkpoints and audit artifacts were not modified. Nothing committed or pushed.

## Phase 1 — Repository verification
- `python -m pytest -q`: **563 passed, 3 skipped, 40 warnings, exit code 0** (16 min 17 s). 0 failures. Warnings: schema-validation row-drop UserWarnings, `torch.load(weights_only=False)` FutureWarning in `meditriage/training/checkpoint.py`, a swig DeprecationWarning. Log: `results/oald_v1/pytest_full.log`.
- Git: only the same untracked research folders as at session start (+ `reports/oald_48h/`); 0 modified, 0 deleted tracked files, 0 stashes; 52 checkpoints still present (24 original, 24 age-free, 4 other); 24 age-free probs/48 runs files intact. Cleanup removed only caches.

## Phase 2 — Independent evaluation audit
| Check | Finding |
|---|---|
| Prevalence-matched baseline implementation | `quant_cuts`: class prevalence = (class counts of the n calibration stays + 1 smoothing); cutpoints = quantiles of target scores at the cumulative prevalence. |
| Prevalence/threshold fit uses calibration patients only | **Labels: yes** (only the n calibration stays). **Scores: NOT only.** The original C3/O2 took quantiles over the **unlabeled scores of all target-dev stays (~178.7k)**, i.e. extra transductive unlabeled-target information that OALD/C1 (n-sample only) did not receive. |
| Calibration vs evaluation disjoint | **Verified** by `audit_eval_integrity.py`: 85,390 dev vs 85,694 confirm patients, overlap 0; every calibration draw is one stay per patient, all from dev, 0 overlap with confirm. |
| Evaluation labels used for fitting/selection | Fitting: no. **Selection flaw:** the "best comparator" for the primary test was chosen by mean macro-F1 on target-confirm at n=1000 (an evaluation-set selection among baselines, contrary to the protocol's spirit). It is conservative toward the baseline (and the baseline family wins regardless: ce_w C3 0.477, ord O2 0.471), but it is a deviation I own. Encoders/epochs: source-val only. |
| Equivalent calibration information | **No** in the original run (pool asymmetry above). Corrected in Phase 3. |
| Zero-shot vs few-shot | Kept separate in `eval_output.json` (`zero_shot` n=0 vs `fewshot`). The BBSE and R2 variants also use the unlabeled pool (label-free, disclosed). |
| CIs | Paired patient-**block** bootstrap (1000 blocks of ~86 patients, 200 replicates), seeds x draws averaged; blocks, not individual patients, and encoder-seed variance is not resampled, so CIs are narrower than a full-uncertainty interval. Treat as conditional on the trained encoders. Differences (-0.08 to -0.11) are far beyond seed spread (SD 0.005-0.02). |
- **Leakage verdict:** no evaluation-cohort labels or statistics entered any fit. The unlabeled-pool advantage is *information asymmetry*, not label leakage. Corrected interpretation: the original -0.110 gap overstated the baseline's edge by the pool effect (measured below as ~0.003-0.010).

## Phase 3 — Controlled exploratory diagnostic (outside the frozen protocol)
`experiments/oald_v1/oald_eval_phase3_exploratory.py` -> `eval_phase3_exploratory_output.json`. Same encoders (10 seeds), same patient-disjoint draws (10 per n), **all methods receive only the n calibration stays** (no unlabeled pool), except the pool variant shown for comparison. Macro-F1 / Crit recall / severe under-triage / false escalation:

| Method (encoder) | n=100 | n=1000 | n=10000 |
|---|---|---|---|
| Fixed source thresholds (ce_uw / ord_out), n=0 | 0.333 / 0.342 | | |
| Temp+bias (ce_uw) | 0.371 | 0.361 (CR .15, UT .63, FE .11) | 0.369 |
| OALD full (ord_out O1) | 0.380 | 0.372 (CR .09, UT .59, FE .14) | 0.373 |
| Prevalence cuts, sample-only (ord_out) | 0.442 | 0.455 (CR .36, UT .39, FE .28) | 0.455 |
| Prevalence cuts, sample-only (ce_uw) | 0.468 | 0.481 (CR .39, UT .38, FE .25) | 0.481 |
| Macro-F1-optimised cuts, sample-only (ord_out) | 0.425 | 0.453 (CR .34, UT .37, FE .29) | 0.459 |
| Macro-F1-optimised cuts, sample-only (ce_uw) | 0.457 | 0.479 | 0.484 |
| Prevalence cuts with unlabeled pool (ord_out) | 0.452 | 0.458 | 0.459 |
Paired (n=1000, ord_out scores): OALD - prevalence cuts (sample-only) **-0.083 (CI -0.086, -0.080)**; OALD - macro-F1 cuts -0.081; macro-F1-optimised cuts vs prevalence cuts -0.002 (no gain; worse at n=100: -0.017); pool vs sample-only +0.003; temp+bias (ce_uw) - prevalence cuts -0.120.
**The negative result survives equalised information.** Macro-F1 optimisation adds nothing over prevalence matching.

## Phase 4 — Conclusion
1. **Why the simple baseline won:** the gap is a decision-rule effect, not an information or calibration effect. OALD's thresholds are fit by likelihood and decide by argmax of calibrated probabilities (ECE 0.017), which under-calls Critical/High (Critical recall 0.09, under-triage 0.59). Cutpoints that match class prevalence in score space place decisions where the minority classes are, which macro-F1 and safety reward. The same scores (`ord_out`) give 0.372 vs 0.455 depending only on the decision rule.
2. **Ranking vs threshold:** mainly threshold/decision-rule. Stage 1: ~58% of the external F1 drop is threshold-recoverable, ~33% ranking loss (upper bounds using labels). Phase 3 recovers 0.34 -> 0.48 with 100 labels while the c-index is unchanged. The remaining gap to in-domain (0.56) is ranking-limited.
3. **Outcome supervision:** it helped admission risk prediction (AUROC 0.702 -> 0.756, AUPRC 0.584 -> 0.651) but not triage classification (macro-F1 -0.004 to -0.010 after identical adaptation; c-index 0.744 -> 0.734; ord_out cutpoints 0.455 vs ord 0.472 at n=1000). Plausible reading: admission pulls the latent toward resource use rather than ESI. Caveat: single outcome, one site pair.
4. **Hospital-specific ordinal adaptation beyond ordinary calibration:** **no evidence of added value.** It beats fixed source thresholds (+0.03) and temperature+bias (+0.01), but not prevalence-matched cutpoints (-0.08 to -0.09, equalised information).
5. **Defensible contribution:** (a) the diagnostic decomposition showing external triage degradation is mostly a threshold/prevalence effect; (b) a ~100-label prevalence-matched recalibration recovers most of the loss and is hard to beat (including by macro-F1-optimised cutpoints and likelihood-fitted site thresholds); (c) a negative result on outcome-anchored site-threshold learning with the audit trail. Not defensible: algorithmic novelty (prior art, see `NOVELTY_AND_LIMITATIONS.md`), clinical validity, or any "pristine external confirmation" (development cohort, MIMIC test already exposed; evidence is two sites, admission-only). Note even the winning method still has high severe under-triage (~0.38) and false escalation (~0.25-0.28): not deployable.

## Recommendation (before any further training)
- Do not train further OALD variants. Optionally one cheap, label-honest follow-up without new training: report the prevalence-cutpoint recalibration with a **fully patient-level bootstrap and a second target (Yale or NHAMCS)** to test whether the finding is MIMIC-specific.
- Fix the protocol deviation: re-run the primary comparison with the comparator fixed a priori (ce_uw C3) — already effectively done in Phase 3.
- Correct stale wording (QA-MoE citation in `07`; "sealed MIMIC test") when you authorize.
