# Research Limitations (do not conceal; cite these in the paper and viva)

## A. Data
1. **Synthetic, AI-authored, lexicon-derived.** Labels are a deterministic function of an authored concept list; text and label share one source, so high scores can reflect lexicon recovery, not understanding.
2. **86 concept families only** (4–10 per specialist; 10 U1; 5 families for INSUFF/OOS in total). Documents per family are dependent; the effective sample size is the number of families.
3. **No real patient text** in the multilingual dataset; no demonstration that it resembles real complaints.
4. **Age**: 6 of 367 records state an age; no adult/older-adult coverage; no age-dependent labels (deliberately not invented).
5. Source standards for the taxonomy are partly unverified (official CTAS, official MTS, WHO adult triage tool). The label rubric is the authors' reading of verified secondary sources.

## B. Validation
6. **No clinician review.** Any urgency or specialist label could be clinically wrong. "AI-assisted researcher review" is not clinical validation.
7. **No native-speaker review** of Hindi, Romanized Hindi or Hinglish; 50 worksheet rows contain terms the author flagged as uncertain; automated checks are not validation.
8. No second annotator, no inter-annotator agreement.

## C. Evaluation
9. **All partitions exposed**; no sealed test/challenge. S2 eval is a development diagnostic. Configs were fixed (no tuning), but the data were inspected during Gate 4.
10. Per-class and per-specialist estimates rest on 1–7 families; CARDIO has no eval family; dev has no INSUFF/OOS family.
11. Single dataset build, single seed for the baseline, bootstrap over only 16–25 families; CIs are wide (e.g. eval urgency macro-F1 0.537 [0.417, 0.630]).
12. **Shortcuts remain**: structure-only classifier reaches macro-F1 0.26–0.28 on S2; style counterfactuals are only balanced when pooled; negation, time and form still associate with class.
13. Under-triage definitions (U1/U2 predicted lower) are the project's own, not clinician-validated; the word baseline under-triages 28–36% of urgent synthetic documents.
14. Cross-language agreement is meaningless alone (majority predictor scores 1.0).
15. **No integrated trained transformer; no H1/consistency result.** The XLM-R checkpoint loaded by the app is untrained (step 0); a separate fine-tuned `xlm-roberta-base` run exists (see `XLMR_LIMITATIONS.md`: single seed, frozen embeddings, CPU, duplicate-launch incident, overlapping intervals, 30% urgent under-triage, INSUFF→U1 errors) but is not integrated; the original model of the submitted report is not recoverable; its claimed 89.9% / 88.0% are unverified; the legacy regex-labelled dataset is ~96% one class.
16. The multilingual MiniLM encoder (TriageSafe) is not validated for Romanized Hindi/Hinglish.

## D. System
17. Prototype A shows a weak synthetic-data baseline and an untrained transformer; Prototype B is English/ED, trained on credentialed MIMIC-IV-ED, and its Hindi/Hinglish "support" is lexicon re-rendering of English input.
18. Red-flag screen: small keyword list written for the demo, no sensitivity/specificity measured.
19. No authentication, logging policy, monitoring, or deployment hardening; localhost only.
20. Two taxonomies (U1–U5 + 13 specialists vs ESI 1–5) are not harmonised.

## E. Research claims that are NOT supported
Clinical validity; safety; generalisation to real patients or other hospitals for the multilingual work; native-quality Hindi/Hinglish; benefit of consistency learning; novelty (prior-art review incomplete, `NOVELTY_AND_PRIOR_ART_REVIEW.md`); that the system can replace triage staff or a clinician.

## F. Open items inherited from the TriageSafe manuscript (Phase 7G)
MC-MED local cohort size differs from the public release (unexplained); eight citation groups pending verification; literature search not documented; clinician review of the severe-under-triage definition open; figures not generated; all partitions exposed; Phase 6A outputs outside the repository.
