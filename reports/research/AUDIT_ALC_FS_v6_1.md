# Independent verification and pre-commit audit: ALC-FS draft v6, corrected as v6.1

Nothing was committed or pushed. Original outputs and the v6 draft were not modified (SHA-256 manifest: `audit_v1/ORIGINALS_SHA256.txt`, re-checked at the end, 0 mismatches). All corrections are in versioned files: `triagesafe/alc_fs_v61.py`, `scripts/ts_alc_fs_v61.py`, `results/triagesafe/alc_fs_v61.json`, `paper/v6_1/`.
Status key: PASS, FAIL (defect found, fixed in v6.1 unless stated), NOT VERIFIED, BLOCKED.

## 0. Summary
* The mathematical rule is correct and the n = 45 result is exact. The reported experiment agrees with exact theory and with an independent brute-force re-implementation.
* **One real implementation defect** was found (marginal baseline off by one at some n; small, favours the baseline, not ALC-FS). Two reporting defects (NHAMCS cluster sizes mislabelled; three tables overflowing the column) and several wording/scope issues were also found and corrected in v6.1.
* The 0.84-0.86 result at NHAMCS is a genuine, explained limitation: calibration units are clustered (intraclass correlation 0.10); a permutation that removes clustering restores 0.90.
* All manuscript numbers that could be recomputed from raw scores were reproduced. The manuscript compiles (6 + 4 pages).
* No clinical review exists; the critical definition and the 5% target remain research assumptions.

## 1. Mathematical verification
**Event bounded.** For score S (critical score P(ESI 1) + P(ESI 2)) and rule "flag if S >= t", R(t) = P(S < t | critical visit), the miss rate among critical visits in the target population, a fixed number once the threshold is fixed. With calibration scores s_(1) <= ... <= s_(n) from n critical visits and T = s_(r): for continuous F, F(s_(r)) ~ Beta(r, n - r + 1), so P(R(T) <= alpha) = I_alpha(r, n - r + 1) = P(Bin(n, alpha) >= r).
**Independent derivation.** PASS. Verified (a) Beta/binomial identity to 1.6e-15 over 90 (n, r, alpha) triples; (b) an independent Monte Carlo of uniform order statistics (400,000 draws): n=45, r=1 gives 0.8999 vs exact 0.9006; n=44 gives 0.8950 vs 0.8953; n=100, r=3 gives 0.8824 vs 0.8817; n=300, r=12 gives 0.8229 vs 0.8220.
**n = 45.** PASS. 1 - 0.95^45 = 0.90056 >= 0.90; 1 - 0.95^44 = 0.89533 < 0.90; U(0,45,0.1) = 0.04988 <= 0.05 < U(0,44,0.1) = 0.05099. The closed form ceil(ln delta / ln(1 - alpha)), the brute-force minimum n, and the Clopper-Pearson bound BetaInv(1 - delta; 1, n) agree on all 20 (alpha, delta) grid points.
**What the 45 observations are.** 45 independent critical visits (ESI 1-2) from the target site, not 45 visits. Using the smallest of the 45 scores as the threshold means zero calibration misses by construction; the guarantee is about the miss rate on future critical visits, not about the 45 observed. In random visits this is about 220 (MC-MED) to 280 (NHAMCS) visits at 24% / 19% critical prevalence.
**Conditional or unconditional?** The probability is over the random calibration sample, for the deployed model (fixed, not trained on calibration data). It holds conditionally on the realised n (as long as the units are independent draws), hence also averaged over n; for n < n_min the rule returns "flag everyone" (risk 0). It is **not** conditional on patient features or subgroup, **not** a statement about a particular calibration set (that set either works or not), and **not** a per-hospital guarantee inside a pooled sample.
**Assumptions required.** (1) Calibration units are independent draws from the same population as deployment critical visits (exchangeability). (2) The model is fixed independently of the calibration visits. (3) Labels are the recorded ESI labels (label noise changes R, not the proof). (4) No drift after calibration. (5) alpha, delta chosen before looking at the calibration data. Continuous scores give equality; ties only make the rule conservative.
**Edge cases.** PASS: k = 0, 1, 2, 3 observed misses need n >= 45, 77, 105, 132 for U <= 0.05 at delta = 0.10; n = 0 and n = 44 give r = 0 (flag everyone); n = 45 gives r = 1; the rank grows slowly (r = 2 at 100, 10 at 300, 41 at 1000); alpha = delta = 0.5, n = 1 gives r = 1 (equality boundary handled). Twelve discrete (tied) distributions: exact attainment >= the continuous bound in all 12.
**Threshold selection and evaluation.** PASS. The threshold is a single order statistic of the calibration critical scores (no grid search, hence no multiplicity). Evaluation uses only visits outside the draw (verified by brute-force masks).
**Not claimed.** Safety for an arbitrary hospital or deployment distribution; clinical safety; guarantees under drift, subgroup, or clustered units.

## 2. Implementation verification
* `tests/test_alc_fs.py`: 20 pass, 1 skip; new `tests/test_alc_fs_v61.py`: 8 pass; full repository suite earlier: 529 passed, 3 skipped.
* An independent re-implementation of all rules (no import of the original module) was used for the reproduction below.
* **FAIL (D1): `marginal_threshold` used floor(alpha(n+1) - 1e-12).** The stated rule (k + 1)/(n + 1) <= alpha allows equality; the tolerance had the wrong sign, so for n = 19, 39, 59, ... (alpha = 0.05) it allowed one fewer miss (n = 19: flagged everyone instead of using the minimum score). Effect: the marginal baseline was slightly more conservative than defined; 116 marginal entries changed by at most 0.03 (largest at 100 visits: 0.867 to 0.838 at NHAMCS); naive and ALC-FS entries are unchanged to machine precision. Conclusions unchanged. Existing tests missed it because none used an integer alpha(n+1). Corrected in `alc_fs_v61.py` and re-run (`alc_fs_v61.json`, same seeds); regression test added.

## 3. Experiment reproduction
**Exact theory vs the reported simulation (48 cells).** Naive, ALC-FS: all within |z| < 2.0. Marginal: two cells at 100 visits had |z| = 3.1 and 4.95 (the defect above). After correction: 24 cells, max |z| = 1.96.
**Independent brute-force reproduction** (new RNG seed, a different MC-MED patient pool, 400 draws, 40 comparisons): max |z| = 2.9, four above 2 (expected about two by chance; the 2.9 is the marginal rule at 100 visits, the defect), none above 3.
**Why marginal declines 0.68 to 0.57.** PASS (explained, not a bug). The marginal rule uses r = floor(alpha(n+1)), placing R(T) near the median of its Beta law; exact attainment is 0.705 (72 critical), 0.541 (240), 0.526 (600), 0.509 (5000), tending to one half. The paper's earlier phrase "about half" overstated small n (now "30-50%").
**Why ALC-FS is 0.96 at 300 visits and 0.92 at 2500.** PASS (explained). The rank must be an integer: at 72 critical visits r = 1 gives 0.975 (r = 2 would give about 0.88, below 0.90); at 240, 0.916; at 600, 0.925; it tends to 0.90 from above as the discreteness slack shrinks. At large n the margin above 0.90 is thin (about 0.016); individual 200-400-draw estimates fall below 0.90 by chance (new pools at 2500 visits: 0.882, 0.895, 0.90, 0.935, 0.90, 0.91; pooled 1400 draws: 0.901, theory 0.916). This is consistent with the nominal guarantee, not a violation, and the paper does not claim more than "at or above about 0.90".
**Same patient in calibration and evaluation?** PASS for MC-MED: one random visit per patient, pool of 60,837 unique patients; 0 patients in both sets over 200 audited draws. NOT a property of visit-level pools: with all 105,834 visits (patients overlapping) ALC-FS gave 0.93 / 0.885 at 300 / 2500 visits, so the one-visit-per-patient design matters and is retained.
**Repeated draws.** PASS. Each repetition draws without replacement from the pool with a single seeded generator; draws are independent given the pool; true miss is computed on all unselected visits (exact sorted-array subtraction, checked by brute force).
**Fixed patient pools.** Results are conditional on one pool (one random visit per patient, seed 1). Across five other pools, 300-visit ALC-FS attainment ranged 0.945-0.97 and marginal 0.61-0.69; at 2500 visits ALC-FS 0.895-0.935. Pool effects are the size of Monte-Carlo noise but are not zero; the paper reports one pool. NOT VERIFIED beyond finite pools (no new hospital, no temporal split).
**MC-MED and NHAMCS event comparability.** NOT VERIFIED comparable. MC-MED critical = recorded ESI 1-2; NHAMCS critical = triage immediacy 1-2 (hospital triage systems mapped to five levels), critical share 0.24 vs 0.19, coded complaint text. They are separate tasks; v6.1 states the NHAMCS definition in the table caption.
**Selected ALC-FS numbers recomputed from raw scores:** all macros match (section 5).

## 4. Hospital-year experiment
What the 0.84-0.86 shows: when calibration data are whole hospital-years drawn from a pool of 442 hospital-years (about 57 visits and 11 critical visits each), the calibration critical scores are positively correlated within a unit (ICC(1) of the critical score among critical visits = 0.098; effective critical sample about half the nominal one at 480), so the independence assumption fails and attainment falls from about 0.93 at 340 visits to 0.84-0.86 at 1000-2500. A permutation that reassigns visits to pseudo-clusters of identical sizes restores 0.954 / 0.934 / 0.904 at 300 / 1000 / 2500 visits (500 draws; SE about 0.015). The shortfall is therefore attributable to clustering, not to an implementation error.

| Scenario | Tested? | What the result shows |
|---|---|---|
| Independent patient-level calibration | Yes, MC-MED (one visit per patient) and NHAMCS random visits | ALC-FS about 0.90-0.96 as the theory states |
| Clustered patient-level calibration | Yes, NHAMCS hospital-year draws | Guarantee weakens to 0.84-0.86 at large n; no cluster-level guarantee is claimed |
| Generalization to an unseen hospital | Only partly | Evaluation is on the pooled remaining hospital-years, not on a single hospital; about 11 critical visits per hospital-year make per-hospital miss rates unestimable. The 442 units come from 201 hospital codes, 159 of which appear in more than one year, so held-out hospital-years can share a hospital with the calibration set. Drawing whole hospitals (all years) gives 0.91 / 0.89 / 0.84 at about 380 / 1070 / 2580 visits, so the shortfall persists |
| Temporal generalization within a hospital | No | Not tested; stated as not tested |

Labelling defect (D2, fixed): the table's "n visits" for hospital-year rows was the requested minimum, not the realised size (requested 100 / 300 / 2500 = realised 142 / 338 / 2538). v6.1 shows realised sizes.

## 5. Manuscript consistency
* Table/macro regeneration: all 27 tables and `numbers.tex` regenerate byte-identically from the result JSONs (regenerated in a scratch folder, never into `paper/`). PASS.
* Independent recomputation from raw scores (47 checks, all PASS): MC-MED visits and patients; MC-MED critical AUROC 0.782, gain +0.017 [0.015, 0.018]; MIMIC stays 418,084, patients 201,245, patient overlap across splits 0, train share 0.70; MIMIC test AUROC 0.873 and gain +0.004; MC-MED zero-shot miss 0.063 and flag 0.73; NHAMCS 25,072 visits, 442 clusters, critical share 0.19, AUROC V/T/A/C 0.652/0.693/0.735/0.749, gain +0.015 [0.010, 0.020], zero-shot miss 0.075 (A) and 0.025 (C), flag 0.88; critical shares 0.39 / 0.24; all ALC-FS macros (45, 59, 219, 278 vs 279 recomputed at the exact prevalence, attainment, flag and defer shares). Paper values for MC-MED/MIMIC AUROC are three-seed averages, and the saved probabilities are one run; they agree to within 0.001.
* NOT VERIFIED independently (traced and regenerated from JSON only): retrieval ablation and decomposition macros, seed-gain ranges, verbatim-complaint overlap (0.89 / 0.68 / 0.07), shift-diagnostic AUROC 0.996, matched-miss table, adaptation table. These need the training pipeline and embeddings and were not recomputed in this audit.
* References: 28 entries; 23 machine-checked on Crossref or the arXiv API (title and year agree) and the CRC entry (arXiv:2208.02814) matched by hand because its title is short; first-citation order matches the bibliography order (PASS). Four entries were checked by hand against the cited source type, not by an identifier lookup that succeeded: `conftriage` (medRxiv DOI present), `lightgbm` (conference paper, no DOI), `mimicED` and `mcmed` (PhysioNet DataCite DOIs; lookup returned 404 on Crossref, which does not index DataCite). Mark these four NOT VERIFIED by machine.
* Compilation (Tectonic 0.17.0, official release, scratch folder): v6 main 6 pages, supplement 3 pages; **v6.1 main 6 pages, supplement 4 pages**; no unresolved references or citations, no overfull boxes. Visual inspection via PyMuPDF renders: figures legible, new table and figure placed correctly. Layout defects found in v6 and earlier drafts (D3), fixed in v6.1: three main tables overflowed the column (by 29, 100 and 62 pt), and IEEEtran paragraph headings showed ".:" artifacts. Caveat: Tectonic substitutes a font for the IEEE Times face (font warnings); page count and line breaks may differ slightly on Overleaf, so recompile there before submission.
* Limitations vs experiments (v6.1): added explicit statements that the guarantee is not per-hospital or subgroup, that hospital-years are not independent (201 hospitals, 159 multi-year), temporal generalization untested, no clinician review. Abstract now states the 300-2500-visit range.

## 6. Clinical and ethical boundaries
No clinician review, institutional approval or external validation is documented, and none was invented. The critical definition (ESI 1-2; NHAMCS immediacy 1-2) and the 5% miss target are labelled research assumptions in the Method and Discussion (v6.1). The system is not described as clinically validated or safe for deployment.

## 7. Change register (v6 to v6.1; v6 untouched)
| ID | Type | Change | Files |
|---|---|---|---|
| D1 | Code defect | Marginal threshold tolerance corrected; experiment re-run with identical seeds | `triagesafe/alc_fs_v61.py`, `scripts/ts_alc_fs_v61.py`, `results/triagesafe/alc_fs_v61.json`, `tests/test_alc_fs_v61.py` |
| D2 | Reporting | NHAMCS cluster rows and figure panel use realised sizes | `scripts/ts_alc_tables_v61.py`, `paper/v6_1/` |
| D3 | Layout | resizebox on 3 main tables and the new supplement tables; paragraph headings without trailing period; one long path removed | `paper/v6_1/triagesafe.tex`, `supplement.tex` |
| D4 | Wording | "about half of draws" replaced with 30-50%; abstract range stated; critical definition and "research target" stated | `paper/v6_1/triagesafe.tex` |
| D5 | Scope | Hospital-year dependence, ICC, 201 hospitals / 159 multi-year, permutation check, no per-hospital estimate, no temporal test; S9 audit section and exact-theory table | `paper/v6_1/` |

## 8. Claim register
| Claim | Status |
|---|---|
| n_min = ceil(ln delta / ln(1 - alpha)); 45 at alpha .05, delta .10 | PASS |
| Rule guarantees P(R(T) <= alpha) >= 1 - delta for independent calibration units | PASS (derivation, simulation, exact ties check) |
| Marginal CRC controls mean but not the individual draw | PASS |
| Reported simulation equals exact theory | PASS (v6.1); FAIL for marginal cells in v6 (D1) |
| ALC-FS >= about 0.90 at MC-MED | PASS within Monte-Carlo noise (thin margin at large n) |
| Source threshold fails at MC-MED (miss 0.062) | PASS |
| ALC-FS flags more patients than marginal | PASS |
| Hospital-year shortfall due to dependence | PASS (permutation) |
| Guarantee for an unseen hospital or one hospital | NOT CLAIMED, not supported |
| Per-hospital or temporal guarantee | NOT VERIFIED |
| MC-MED and NHAMCS events comparable | NOT VERIFIED (separate tasks) |
| Headline AUROC / shift / gain numbers | PASS (47 recomputations) |
| Retrieval ablation and matched-miss tables | NOT VERIFIED independently (regenerated from JSON) |
| 4 reference entries without a working identifier lookup | NOT VERIFIED by machine |
| Compiles; no layout warnings (v6.1) | PASS (Tectonic); Overleaf recompile advised |
| Critical definition, 5% target | BLOCKED (clinical review) |
| Clinical validity or deployment safety | NOT CLAIMED |

## 9. Remaining blockers and caveats
1. Clinician review of the critical definition and 5% target (external).
2. No new-hospital or temporal validation; results use finite pools (one MC-MED hospital, one national survey).
3. Clustered dependence is measured, not solved (a cluster-aware rule is future work).
4. Recompile on Overleaf (font fallback here); check venue page limit and format.
5. Independent recomputation of the retrieval ablation macros and four reference entries remains open.
6. The contribution is classical order-statistic machinery applied to ESI under-triage; it is an applied empirical study.

## 10. Final decision
**A. Ready for a technical preprint draft, with clinical limitations explicitly disclosed, for v6.1 (not v6).** v6 contains the marginal-baseline defect, mislabelled cluster sizes, and overflowing tables. v6.1 corrects them and states the scope limits. It is not evidence for clinical use, and a peer-reviewed venue will probably expect new-hospital or temporal validation (item 2) and a cluster-aware treatment (item 3).

## 11. Proposed commit (not made)
**Include:** `triagesafe/alc_fs.py`, `triagesafe/alc_fs_v61.py`; `scripts/ts_alc_fs.py`, `ts_alc_fs_v61.py`, `ts_alc_tables.py`, `ts_alc_tables_v61.py`, `audit_alc_fs.py`, `audit_manuscript.py`, `audit_tables_v61.py`; modified `scripts/ts_nhamcs_shift.py` (score export only); `tests/test_alc_fs.py`, `tests/test_alc_fs_v61.py`; `results/triagesafe/alc_fs.json`, `alc_fs_v61.json`; `paper/triagesafe.tex`, `paper/supplement.tex` (v6, preserved), `paper/tab_alc*.tex`, `paper/numbers_alc.tex`, `paper/fig_alc.*`; `paper/v6_1/`; `reports/research/*.md`, `reports/research/audit_v1/*.json`, `ORIGINALS_SHA256.txt`, `audit_v1/compiled/*.pdf` (optional, about 1 MB).
**Exclude:** `data/mimic_derived/`, `results/triagesafe/baselines_dev_quick.json`, zip files, `results/triagesafe/nhamcs_scores.npz` (git-ignored; regenerate with `SAVE_ONLY=1 python scripts/ts_nhamcs_shift.py`), logs.
**Message:** `feat: ALC-FS high-probability calibration rule, calibration-size study and independent audit; v6.1 corrections` (plus the repository's co-author trailer). No personal data found in these files (email scan clean).
