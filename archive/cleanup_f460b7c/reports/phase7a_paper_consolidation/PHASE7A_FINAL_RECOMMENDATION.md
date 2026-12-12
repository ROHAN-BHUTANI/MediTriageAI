# Phase 7A: Final recommendation

## 1. Bottom line
- **The evidence does not support a novel-algorithm paper.** OALD failed its primary comparison in both directions; safety-constrained calibration was rejected (Phase 6A NO-GO); recalibration, conformal/risk control and ordinal latent models all have prior art or the repo's own earlier work.
- **The evidence does support an honest, exploratory two-site empirical and diagnostic paper** (title candidate 1 in `MANUSCRIPT_OUTLINE.md`): fusion gains are modest and mostly lost across hospitals; most of the lost macro-F1 is a threshold effect that class-count cutpoints recover from about 100 labelled stays in both directions; that recovery does not restore high-acuity sensitivity; enforcing a recall floor is costly and unestimable for Critical cases at small calibration sizes; outcome supervision helped admission prediction but not triage.
- **Internal consistency:** the headline findings are consistent across reports. I found 18 conflicts or unreconciled items (`MASTER_EVIDENCE_TABLE.md` section G). None reverses a headline finding. Three need action before drafting: the stale "sealed MIMIC test could serve once" wording (G1), the MC-MED cohort-size gap 118,385 vs 106,293 (G8), and the CRS-Triage verification status (G2, partly resolved here).

## 2. Strongest defensible contribution
Rated in `SCIENTIFIC_CONTRIBUTION_ASSESSMENT.md`. In order of strength: (3) ranking vs threshold with simple recalibration (supported with limitations, not novel as a method); (5) limits of simple recalibration; (2) cross-hospital degradation; (4) macro-F1 as an incomplete safety metric; (6) the outcome-supervision negative result (forward only); (1) the fusion comparison (supported, architecture not novel). Everything is exploratory on exposed cohorts.

## 3. Major methodological limitations (the ones a reviewer will lead with)
1. Two US academic hospitals, English text; no pristine cohort; every partition exposed; the reverse experiment is replication-with-disclosure.
2. The winning recalibration rule uses target class counts, so it is not label-free; its apparent advantage over likelihood-fit methods was tested only against this project's comparators.
3. ESI is a nurse-assigned label; "severe under-triage" is a project definition equal to 1 minus High+Critical recall; no clinically justified operating point.
4. Critical class is too rare for small-sample estimation (MC-MED: about 9 cases at n=1000).
5. Uncertainty: CIs are conditional on trained encoders; 3 seeds (fusion), 6 (reverse), 10 (forward); narrow MIMIC CIs are test-sample only.
6. Forward and reverse designs are not symmetric (different encoder sets, seed counts, partitions), so the replication is of the headline comparison only; the outcome-supervision result cannot be isolated in reverse.
7. Original-vs-age-free checkpoints, four-class vs five-class targets and two manuscripts share one repository; the risk of mixing them is real.
8. Reproducibility: artifacts are untracked or git-ignored; the Phase 6A script lives outside the repo; nothing is committed.

## 4. Literature items still UNVERIFIED (full list in `PRIOR_ART_VERIFICATION_REGISTER.md`)
- **CRS-Triage (arXiv:2608.03862):** existence, authors, abstract and the presence of MC-MED in the text verified this phase; full-text methods, splits and numbers not read. Highest priority.
- Not verified at all or snippet-level only: MICCAI 2025 paper 0666; arXiv 2607.16662, 2305.02504, 2508.21793, 2403.06197; TIER-MoE (not found); Yu 2024, Jung 2026, Cochran 2019, Levin e-triage, Sax 2023, Mistry 2018, Hong 2018, Moon 2019; Vargas 2019 and Kook 2020 ordinal papers; Kansal MC-MED paper (cited, not read); Korn and Graubard 1998; and all the methods cited from memory (Guo 2017, Saerens 2002, Lipton 2018, Elkan 2001, Rigollet and Tong, Geifman and El-Yaniv, Madras, Tibshirani).
- Conflicting: Learn-then-Test journal venue (AOAS vs unconfirmed).
- Do not cite: Scite "pairwise ranking" lead, withdrawn medRxiv preprint, TIER-MoE.
- Resolved this phase: rs-9161309 is FairED, a fairness benchmark (abstract level), not a transfer study.

## 5. Recommended paper title
**Cross-Hospital Transfer of Text-and-Vitals Emergency Triage Models: An Exploratory Two-Site Study of Fusion, Threshold Recalibration and High-Acuity Safety Trade-offs.** It states the scope, says exploratory, and claims no method.

## 6. Ready for manuscript drafting?
**Partly.** Safe to start drafting now (evidence is fixed, audited and internally consistent apart from the flagged items): Datasets and Cohort Construction, Methods, Experimental Protocol, Results, Cross-Hospital Generalization, Safety and Error Analysis, Limitations. **Not yet safe to draft:** Introduction framing, Related Work, Discussion claims about novelty or "first". Those wait on the literature gates below.
Do not draft: any section presenting OALD or a safety-constrained rule as a contribution.

## 7. Remaining work before submission (in suggested order)
**Gate A, decisions only you can make (no computation):**
1. Confirm the framing (diagnostic/negative-result paper, no new method) and the scope (age-free, four-class, exploratory; specialist work in a supplement; TriageSafe line separate).
2. Decide whether an authorized, pre-registered confirmation on a genuinely new patient-identified cohort is worth pursuing; without one the paper must remain labelled exploratory and venue choice should reflect that.
3. Decide the archive/commit policy for untracked artifacts and approve copying the Phase 6A script into `experiments/`.

**Gate B, literature (reading only):** read CRS-Triage in full; read MICCAI 0666 and arXiv:2604.09905; read Jung 2026, Yu 2024, Cochran 2019, the Kansal MC-MED paper; resolve the LTT venue; run and document a search with stated databases, terms and dates before any "no prior work" sentence.

**Gate C, evidence hygiene (small edits, need your authorization because they touch existing reports):** correct the 5C table header (6 seeds); correct the "at most 0.01" age sentence; correct the stale "sealed MIMIC test" wording and the `07` section 7 attributions; reconcile 118,385 vs 106,293 against the PhysioNet files.

**Gate D, optional computation (each needs separate authorization, none started):** regenerate per-class precision/recall and confusion matrices at n=1000 for the preferred rule from saved scores (T8); add High-acuity recall and false-escalation intervals for the fusion models by bootstrap on stored per-visit scores; if more seeds are wanted, the reverse direction is the thinner one (6 of 10).

**Gate E, writing and review:** draft sections in the order above; run a result-to-paper audit (every number traced to a file hash); have a clinician review the definition of under-triage and the claims in sections 10 and 12; check the PhysioNet data-use terms for supplementary material.

## 8. Verification record (this phase)
See the final response and the `git status` shown there. Existing reports and results were hash-compared before and after (scratchpad file `p7_baseline.txt`). No training, no partition opened beyond stored aggregate files, nothing committed or pushed.
