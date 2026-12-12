# 08 Final research readiness

Date 2026-12-10.

## Audit verdict: PASS WITH LIMITATIONS
Protocol followed, 72/72 metric sets and 72 re-inferences reproduce exactly, bootstrap is patient-level and correctly implemented, no leakage found. Corrections needed to interpretive wording (01, section 5).

## Corrected or disputed conclusions
1. "Age removal changes at most ~0.01": two models change by -0.015 and -0.018 (CI excludes zero). Say "about 0.02 at most".
2. External drop "consistent with prior/label shift": prevalence reweighting recovers only ~0.02 of a 0.14-0.19 drop; prior shift is not the main explanation (cause remains unidentified).
3. Gate vs concatenation: no gate effect with plain models in-domain; +0.012-0.013 only in the indicator+augmentation pair; not a demonstrated architectural advantage.
4. Narrow MIMIC intervals (+-0.002) reflect test-sample size only; seed spread (0.004-0.015, 3 seeds) is the relevant uncertainty. Augmentation and fusion-vs-single-modality are the only effects consistent in every seed.
5. "AUROC transfers better": true but different scales; ranking also degrades (0.81 -> 0.75).
6. Critical precision differences across datasets are partly prevalence artefacts.

## Dataset discovery summary (reconciled after Round 2; see 04, 04b, 04c, 05, 06)
- Catalogued items: the 17 in 04, the new ones in 04b and about 18 in 04c (many synthetic or toy). Real-patient ED/hospital datasets with triage information: MC-MED, MIMIC-IV-ED, Yale, NHAMCS, KTAS uploader copy, Kermanshah HAI, Isfahan (snippet only), ER-REASON, TITCO-I (trauma, no confirmed triage label).
- Suitable for urgency prediction: MC-MED and MIMIC-IV-ED (verified, used), Yale (structured, no free text), NHAMCS (coarse); limited/unverified: KTAS copy, Kermanshah HAI, ER-REASON.
- NLP/supporting only: MIETIC, TriageSim, MIMIC-IV-Ext CDS, EDEN-RICAPPS, HiMed and other Hindi/Hinglish sets.
- Indian: no verified all-comer ED triage dataset. TITCO-I only (admitted trauma). Hindi/Hinglish: none genuine patient-level.

## Ready for paper finalisation?
**Not yet for a full paper; ready to draft a manuscript framed as an external-validation / negative-transfer study** after: (a) a primary-source related-work review; (b) correcting the wording items above; (c) ideally more seeds and a third dataset (Yale ED has structured complaint categories only; the sealed MIMIC test partition could serve once as a confirmatory test with all analyses frozen first); (d) a controlled analysis of the external gap.

## Ready for a research-only demonstration?
**Yes, with strict labelling** as a research prototype: banner "not for clinical use", English only, show scores/uncertainty, never present a model output as ruling out critical patients (critical recall 0.05-0.09 externally; 0.31-0.44 in-domain). Do not label the multilingual encoder as validated for Hindi/Hinglish.

## Remaining blockers
1. No Indian or Hindi/Hinglish real-patient ED data (needs hospital collaboration/IRB or authors' data-sharing; AIIMS cohorts are the best lead).
2. Unexplained external performance drop; no safe operating point tested (needs a held-out calibration/test split from a new site).
3. Related-work and novelty claims unverified at primary-source level.
4. Only 3 seeds; one external dataset; US-only English data.
5. Specialist task: admitted-only labels; no external evaluation.
6. Nothing committed: new work (scripts/mm, scripts/mm_agefree, reports/recovery, reports/transfer_mimic, reports/final_research_audit) is untracked; the user decides on commit.
7. Dataset-facts caveats: Kaggle pages, PMC study pages unreadable by the fetcher; fetch summaries came from a small model; re-read numbers before citing. UCI, Dryad, Dataverse, Google Dataset Search and several Indian portals were searched at search-engine level only.
