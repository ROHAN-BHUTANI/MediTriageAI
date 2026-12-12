# OALD Research Protocol (frozen before any target-site evaluation of the new models)

Status: frozen at the time `oald_train.py` was launched. Source training uses MC-MED only. No MIMIC label has been used for any model, hyperparameter or epoch selection. Deviations must be logged in `EXPERIMENT_RESULTS.md`.

## Question
Does separating a shared latent acuity from hospital-specific label thresholds, with admission as complementary supervision, improve cross-hospital ED triage over ordinary recalibration? (Proposal name OALD is provisional, not a verified novel name.)

## Data and splits
- Source: MC-MED, existing patient-level train/val/test (73,965 / 15,902 / 15,967 visits). Source val is the only selection set.
- Target: MIMIC-IV-ED **train+val partition only** (355,363 stays, 171,084 patients). The MIMIC test partition is **not used** (previously scored by 14+ models; see exposure audit). All MIMIC numbers are therefore *development-cohort* results, not sealed-test claims.
- Fresh patient-grouped split of the target by hashing subject_id (seeded RNG, fixed): **target-dev 50%** (source of few-shot calibration samples and the unlabeled pool) and **target-confirm 50%** (evaluation only, never used to fit anything).
- Few-shot calibration samples: n in {0, 100, 300, 1000, 3000, 10000} stays, each from a different patient, drawn from target-dev; 10 independent draws per n.
- Access ledger: target-confirm labels are read only by `oald_eval.py` for final metrics, once per frozen configuration.

## Model
- Encoder: two-tower (text embedding 384 frozen MiniLM + text-missing flag; vitals z-scores + missing flags + male/arrival mode) concat MLP, hidden 256, dropout 0.2. Age excluded (age-free). Mask augmentation (vital drop 0.15, text drop 0.10) for all variants.
- Latent acuity s = w^T h. Ordinal channel for site d: P(Y>=k)=sigmoid((s - tau[d,k]) / kappa[d]), tau ordered (softplus increments).
- Identifiability: s has free affine scale; fixed by kappa[source]=1 and tau[source] learned; target (tau, kappa) estimated from calibration samples only (Gaussian prior N(0, 2^2) on Delta-tau and log kappa). With n=0 target channel = source channel. Site-dependent offsets and scale are not separable from a shift in the s distribution without target labels: this is an unverified assumption, reported as a limitation, not claimed.
- Outcome head: P(admit|x,d)=sigmoid(alpha*s+beta[d]), alpha>0 shared, beta per site. lambda_out = 0.5, trained on MC-MED only. Only admission is harmonized (ICU/mortality not comparable; see `OUTCOME_HARMONIZATION_REPORT.md`). Outcomes are supervision, not ground truth; admission is not severity.
- Loss: ordinal NLL (+ lambda_out * BCE admission). No regularizer beyond weight decay 1e-5.
- Optimiser: Adam lr 2e-3, batch 1024, <=15 epochs, early stopping (patience 3) on source-val loss of the variant's main objective. No hyperparameter search.

## Variants
Encoders (10 seeds each): `ce_w` (existing four-class, weighted), `ce_uw` (four-class unweighted), `ord` (ordinal, no outcome), `ord_out` (ordinal + admission).
Adaptation on the frozen encoder, using n labeled target stays unless noted:
- N0 none (source decision rule)
- ce: C1 multinomial recalibration (temperature + 4 biases, same Gaussian prior); C3 prevalence-quantile cutpoints on expected acuity; BBSE prior shift (label-free; source-val confusion + unlabeled target-dev pool). EM prior shift excluded (invalid; see diagnostics).
- ord: O1 target channel (tau[3], kappa) = **OALD adaptation**; O2 prevalence-quantile cutpoints; O3 temperature+single shift (kappa, one offset); BBSE.
- **Full model = `ord_out` + O1.** Site-specific ordinal without outcome = `ord` + O1. Shared-acuity with outcome without site thresholds = `ord_out` + N0.
- Limitation stated up front: with a single labeled source hospital, site thresholds can only be *learned at calibration*, not jointly during multi-site training.

## Metrics (macro-F1 primary)
Macro-F1 (primary); balanced accuracy, QWK, ordinal MAE, Critical recall, High recall, severe under-triage (true High/Critical -> Low/Medium), false escalation, multiclass Brier, top-label ECE, admission AUROC/AUPRC (valid rows), c-index of s (ranking), calibration sample efficiency (metric vs n).
Decision rule R1 (primary): argmax of the method's class probabilities. R2 (sensitivity): argmax of p / mean-predicted-p over target-dev (label-free uniform-marginal rule).

## Statistics
- 10 training seeds x 10 calibration draws. Patient-clustered bootstrap (200 replicates, resampling target-confirm patients) for paired differences; report mean difference and 95% percentile CI. Report per-seed spread. No multiple-testing correction beyond declaring the primary comparison now.
- **Primary comparison (H2/H4):** full model (`ord_out` + O1) vs best ordinary recalibration comparator of {C1 on ce_w, C1 on ce_uw, C3, O2, O3} at n=1000, macro-F1, R1. "Best" is chosen on target-dev-sampled folds? No: chosen as the comparator with the highest mean macro-F1 at n=1000 (a conservative choice favouring the baseline).
- H1: decomposition from the saved diagnostics (descriptive). H3: `ord_out` vs `ord` under identical adaptation, plus zero-shot admission AUROC on target. H4 also requires full >= each component.

## Stop / reporting rules
Report failures. Any of: ranking not transferring, no gain of O1 over ordinary calibration, outcome supervision no benefit or harmful, increased severe under-triage, seed instability (std of macro-F1 across seeds > the claimed gain) => reported as a negative result; no swap to graph/tree/transformer/synthetic approaches.
