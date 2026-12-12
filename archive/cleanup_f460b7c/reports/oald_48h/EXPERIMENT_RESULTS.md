# Experiment Results (frozen protocol; aggregates only; `experiments/oald_v1/eval_output.json`)

Setup: 4 encoders x 10 seeds trained on MC-MED only; target = MIMIC-IV-ED train+val, fresh patient split; **target-confirm = 176,661 stays / 85,694 patients** (evaluation only). 10 calibration draws per n. CIs: paired patient-block bootstrap (1000 blocks, 200 replicates). MIMIC test partition never used. No deviations from the protocol. Decision rule R1 (argmax) primary.

## Headline: the proposed full model FAILED its primary comparison
- Primary (n=1000, macro-F1): full (`ord_out`+O1) 0.372 vs best ordinary comparator `ce_uw`+prevalence-quantile cutpoints (C3) 0.482. **Difference -0.110 (95% CI -0.113 to -0.106).** The pre-declared "best comparator" selection (highest mean at n=1000) was applied; the ordinary baseline wins at every n (-0.09 to -0.11).
- Severe under-triage at n=1000: full 0.585 vs 0.392 (C3). Critical recall 0.09 vs 0.38. So the full model is worse on safety too (stop condition "increased under-triage" met).

## Zero-shot (n=0), macro-F1 / QWK / under-triage
| Model | mF1 | QWK | under-triage | admission AUROC | c-index |
|---|---|---|---|---|---|
| ce_w | 0.388 | 0.360 | 0.69 | 0.706 | 0.749 |
| ce_uw | 0.333 | 0.284 | 0.79 | 0.706 | 0.753 |
| ord | 0.340 | 0.286 | 0.82 | 0.702 | 0.744 |
| ord_out | 0.342 | 0.280 | 0.81 | **0.756** | 0.734 |
- Zero-shot, the existing weighted four-class model beats both ordinal models (ord_out vs ce_w: -0.046, CI -0.048 to -0.044).
- BBSE prior shift hurt for 3 of 4 models (ce_w 0.368 vs 0.388).

## Few-shot adaptation, macro-F1 (mean over 10 seeds x 10 draws)
| Method | n=100 | n=1000 | n=10000 |
|---|---|---|---|
| ce_uw + C3 quantile cutpoints | 0.475 | 0.482 | 0.483 |
| ce_w + C3 | 0.471 | 0.477 | 0.478 |
| ord + O2 quantile cutpoints | 0.465 | 0.471 | 0.472 |
| ord_out + O2 | 0.452 | 0.458 | 0.459 |
| ord + O1 (likelihood-fit thresholds) | 0.390 | 0.376 | 0.379 |
| **ord_out + O1 (full)** | 0.380 | 0.372 | 0.373 |
| ce_w / ce_uw + C1 (temperature+bias) | 0.373 / 0.371 | 0.359 / 0.361 | 0.367 / 0.369 |
| ord_out + O3 | 0.369 | 0.370 | 0.370 |
- Performance is flat in n from 100 to 10,000: sample efficiency is high, but for the simple cutpoint method. More labels do not help likelihood-fit methods.
- Sensitivity rule R2 (uniform-marginal): ord+O1 0.422, ord_out+O1 0.393, ce+C1 ~0.37; still all below C3 (0.48).
- Calibration of the full model is fine (n=1000: ECE 0.017, Brier 0.537) — it is calibrated but a bad macro-F1 decision maker under R1.

## Hypotheses
- **H1** (decomposition): supported descriptively (Stage 1).
- **H2** (site thresholds help): partly. Fitting target thresholds improves over source thresholds (+0.03 to +0.05 vs `ord_out` N0, CIs exclude 0) and slightly over C1 recalibration (+0.01), **but not over ordinary prevalence-matched cutpoints (-0.09)**. Not supported against the relevant baseline.
- **H3** (outcome supervision helps external discrimination): mixed. Admission AUROC up 0.702 -> 0.756; macro-F1 after the same adaptation slightly lower (-0.004 to -0.010, CI excludes 0); zero-shot macro-F1 +0.002; ranking (c-index) of acuity *down* 0.744 -> 0.734. Not supported for triage-label discrimination.
- **H4** (full beats simpler/components): **not supported**.

## Why (hypotheses, not established): 
Likelihood-fitted thresholds produce calibrated probabilities whose argmax favours majority classes; macro-F1 rewards minority recall, and quantile cutpoints optimise exactly that. The R2 sensitivity narrows but does not close the gap. A threshold-selection objective targeting macro-F1 was not part of the frozen protocol and would be a post-hoc change.

## Caveats
Single source, single target, development cohort (not sealed test); admission only; frozen embeddings; C3 uses the calibration sample's class prevalence (a target-label statistic) and an unlabeled target pool; numbers are not clinical-deployment evidence. Reproduce: `oald_train.py`, `oald_eval.py`.
