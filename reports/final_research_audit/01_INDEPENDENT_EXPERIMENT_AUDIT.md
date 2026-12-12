# 01 Independent experiment audit: age-free MC-MED -> MIMIC-IV-ED (agefree_v1)

Audit date 2026-12-10. Read-only: no training, no change to any existing checkpoint, dataset, report, result or application file; nothing committed. New files are only in `reports/final_research_audit/`. Audit code: `audit_verify_metrics.py`, `audit_verify_checkpoints.py` (outputs `*_output.json` beside them). Labels: **VERIFIED** (checked by me this session from files/code/recomputation), **REPORTED** (claim in the experiment's own reports, not independently checked), **UNRESOLVED**.

## Verdict: PASS WITH LIMITATIONS
The experiment was executed as frozen, the numbers are reproducible and correct, and no leakage was found. Some interpretive sentences in `04`/`05` need correction (section 4), and the evidence supports narrower claims than a casual reading suggests.

## A1. Protocol compliance
| Check | Result | Evidence |
|---|---|---|
| 8 architectures x 3 seeds = 24 age-free checkpoints exist | VERIFIED | `results/mm_agefree/checkpoints/` has 24 `.pt` files; names match `ARCHS` x seeds 0-2 |
| Checkpoints match manifest | VERIFIED | 24/24 sha256 prefixes in `03_...MANIFEST.md` match recomputed hashes |
| Code unchanged since freeze | VERIFIED | sha256 prefixes of all 7 frozen files (mm_lib, run_mm, build_mcmed, af_lib, train_af, prep_mimic, eval_mimic) equal the values in `01_FROZEN_PROTOCOL.md` |
| Protocol frozen before training/MIMIC use | VERIFIED (file times) | protocol 01:47:36; first age-free checkpoint 01:48; cohort file 01:56; MIMIC probabilities 02:12-02:13 (after the last checkpoint, 02:11); summary 02:15. File times are consistent with, not proof of, ordering |
| MC-MED-only training | VERIFIED (code) | `train_af.py` imports only `DataAF` (reads `data/mm_mcmed/`); no reference to MIMIC paths. Val selection uses the MC-MED validation split |
| Patient-grouped splits | VERIFIED | MRN overlap between splits 0/1, 0/2, 1/2 = 0/0/0 (recomputed from `data.npz`) |
| MIMIC train+val partitions only; test sealed | VERIFIED (code) / not provable by logs | `prep_mimic.py` loads only `train.parquet` and `val.parquet`; grep of `scripts/mm_agefree/` finds no reference to `test.parquet` or a "test" split. Access-time logs are not available, so "untouched" rests on code inspection |
| No MIMIC fine-tuning, calibration, threshold, selection | VERIFIED (code) | `eval_mimic.py` uses `net(...)[0]` -> softmax -> argmax; MIMIC vitals normalised with MC-MED train median/sd (`MimicData.med/std = D.med/std`) |
| Original 24 MC-MED checkpoints and results unchanged | PARTIALLY VERIFIED | mtimes 01:08-01:31 (before age-free work). Hash baselines for the originals were never recorded, so absence of modification since creation cannot be proven. What I could verify: every original checkpoint, re-run, reproduces its saved test probabilities (max abs diff 1.8e-7, 0 argmax disagreements) |
| Git state | VERIFIED | branch `training-pipeline`; only untracked paths listed in the task start; no tracked file modified |

Why only three checkpoints had a prior sklearn check: the earlier report does not say; it looks like a spot check. I did all of them (A2).

## A2/A3 summary (details in `02_...`)
All 72 (24 checkpoints x 3 evaluations: original MC-MED, age-free MC-MED, age-free MIMIC) metric sets recomputed with sklearn from saved probabilities and labels agree with the reported values to floating-point equality (max abs diff 0.0): macro-F1, per-class P/R/F1, confusion matrices, critical recall/precision, under-triage, AUROC, seed means and sd (ddof=1). In addition, all 24 age-free checkpoints were re-run from the weights on the MC-MED test set and on the MIMIC cohort, and all 24 original checkpoints on the MC-MED test set: the regenerated probabilities equal the saved ones (max abs diff 1.8e-7, zero argmax disagreement). So saved predictions truly come from the saved checkpoints.

## A5. Are the stated conclusions justified?
(Paired patient-level bootstrap and seed-level numbers from my own re-implementation; see 02.)

| Conclusion | Verdict | Notes |
|---|---|---|
| Fusion beats text-only and vitals-only | **Supported** | In-domain paired difference vs text +0.073 [0.054, 0.092], vs vitals +0.171 [0.156, 0.187]; every seed higher. Externally vs text only +0.022 [0.021, 0.024] (all 3 seeds higher), vs vitals +0.077. External margin is small; the tight interval is test-sample uncertainty only |
| Gated architecture has an advantage over concatenation | **Not demonstrated** | Plain gate vs concat: -0.002 [-0.010, 0.006] in-domain (no difference), +0.011 external, with overlapping seeds (0.372/0.387/0.383 vs 0.365/0.363/0.383). With indicators+augmentation: +0.013 [0.005, 0.021] in-domain and +0.012 external; seeds all above. That is a small, reproducible edge in one matched pair, not shown to be caused by gating; 3 seeds. The experiment's own wording ("not a confirmed advantage") is appropriate |
| Mask augmentation improves external performance | **Supported as exploratory** | +0.019 (gated), +0.021 (gated+ind), +0.018 (concat+ind) macro-F1 on MIMIC, each with all 3 seeds above the matched control; in-domain effect ~0 (-0.002, +0.013, -0.008). One external dataset, 3 seeds, mechanism unknown (regularisation vs missingness robustness vs shifting decisions toward High). Also lowers under-triage by ~0.05 but remains ~0.65-0.70 |
| Age removal has limited in-domain impact for text-containing models | **Mostly supported, wording too tight** | Text +0.001, concat 0.000, gated plain -0.007, gated+aug +0.001, gated+ind+aug +0.001 are within ~0.01. But gated+indicators -0.015 [-0.022, -0.007] and concat+ind+aug -0.018 [-0.025, -0.011] exclude zero. Report `05` says "at most about 0.01"; the accurate statement is "at most about 0.02" |
| External performance deteriorates substantially | **Supported** | -0.09 to -0.19 macro-F1; all-class trivial baselines are 0.198 (MC-MED) and 0.175 (MIMIC) so models remain above trivial, but gains over trivial shrink ~46% for concat (0.361 -> 0.195). The drop is not a pure "transfer penalty" because cohorts differ in prevalence and labelling |
| Critical recall and under-triage are unacceptable for autonomous triage | **Supported** | Critical recall 0.05-0.09, under-triage 0.65-0.77 at the default argmax decision rule. Caveat: this evaluates the argmax rule trained for macro-F1/weighted loss, not the score ranking; no safety-oriented operating point was tried. Also note under-triage alone is gameable (predicting everyone High gives 0.0) so it must be read with precision/over-triage |
| AUROC transfers better than default decisions | **Supported, with a metric caveat** | AUROC (High/Critical vs rest) falls 0.814 -> 0.748 (concat), -0.066; macro-F1 falls -0.19. Not commensurate scales: above-chance AUROC margin falls ~21%, above-trivial F1 margin ~46%. AUROC also degrades (0.70-0.77 externally is moderate), so ranking is not "preserved" |
| (05) "consistent with a prior/label-distribution shift" | **Overstated** | Reweighting MIMIC class priors to the MC-MED test prevalence (a label-shift assumption: class-conditional recall unchanged) raises macro-F1 only 0.348->0.369 (text), 0.370->0.393 (concat), 0.400->0.415 (proposed), leaving ~0.14-0.17 below in-domain. Prevalence alone therefore does not explain most of the drop. This test does not identify the cause either (see 03/07) |

## Overclaims and wording to fix
1. "Intervals far from zero" for the MIMIC-vs-MC-MED differences and paired MIMIC architecture comparisons with half-widths of ~0.001-0.002: these cover test-sample noise on 355k stays only and ignore training-seed variation (sd 0.004-0.015) and the 3-seed limit; direction-consistency across seeds is the relevant evidence.
2. Age removal "at most about 0.01" (see above).
3. The prior-shift sentence (see above).
4. Critical precision is not comparable across cohorts (prevalence 0.85% vs 5.7%): the positive differences in Table B2 are partly mechanical.
5. Earlier project statement "gate adds nothing over concatenation" (MC-MED phase) is not contradicted for the plain gate, but is too strong for the indicator+augmentation pair (+0.013).

## Unresolved
- Whether any MIMIC metric was seen during the first (stopped) transfer attempt: I did not find logs showing results were produced; not provable.
- Whether the original checkpoints are bit-identical to creation time (no baseline hashes).
- Whether the MIMIC test partition was opened by other project code earlier (outside this experiment).
