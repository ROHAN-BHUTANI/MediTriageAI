# GATE 4B — Evaluation Repair (split S2 and evaluation protocol)

Status: proposal. No model was trained. S2 has not been used for any run.

## 1. Problem (evidence from Gate 4, split S1)
- 7 of 13 specialists (CARDIO, GEN_SURG, OPHTH, ORTHO, PSYCH, RESP, URO_NEPH) have no test family; RESP and CARDIO are train-only. U1 has 1 family each in test and challenge.
- Wilson 95% half-width at recall 0.8 by independent families n: n=1 0.43, 2 0.38, 5 0.29, 10 0.23, 20 0.17, 30 0.14, 50 0.11, 100 0.08.
- Families per specialist: NEURO 10, GEN_SURG 7, GEN_MED 7, GI 7, RESP 6, ENT 6, PSYCH 5, CARDIO 5, ORTHO 5, URO_NEPH 5, DERM 5, OBGYN 4, OPHTH 4 (plus 10 INSUFF/OOS). Reliable 13-class evaluation is **not feasible** on 86 families.

## 2. Exposure status (mandatory marking)
Every one of the 86 current families was inspected in Gate 4 researcher review, and S1 test and challenge were inspected explicitly. All are marked **EXPOSED** (`splits_S2_family_map.json`, `exposed: true`, tested). None may be described as untouched, held-out in the sealed sense, or used as a final test. There is currently **no sealed challenge set**; it must be created from new families (see GATE4B_DATASET_REDESIGN.md, plan only).

## 3. S2 design (what was built)
- File: `data/meditriageai_hx/splits_S2_family_map.json`; coverage: `reports/dataset_rebuild/gate4b/S2_coverage.json`; script `scripts/hx/build_splits_s2.py` (seed 20261213).
- Unit = family cluster. 13 clinical manual groups (headache; cough; fever; breathlessness; bleeding/cuts; pregnancy; abdominal pain; knee; urinary; throat; faint/palpitation/panic; vomiting/GI bleed; nose/allergy) plus 4 groups for INSUFF/OOS. TF-IDF near-duplicate check (cosine >= 0.5) found **no** automatic pair (max cosine 0.271), so clustering is manual-judgement based (limitation). Language variants, phrasing A/C, style and surface texts all follow their family. 0 clusters span partitions (tested).
- Seeded search (20,000 random cluster orders) maximising specialist and urgency coverage in eval, penalising a class missing from train or eval.
- Partitions: train 45 families / 189 scenarios; dev 16 / 72; eval 25 / 106. **There is no S2 challenge partition**, and "eval" is a development-evaluation partition because it is EXPOSED.
- Disclosed trade-off: the six `vague_*` and four `oos_*` families were split into two clusters each so INSUFF/OOS can appear on both sides; they are template-like, so cross-partition similarity is higher than for clinical families.

## 4. Coverage achieved (families)
| Urgency | train | dev | eval |
|---|---|---|---|
| U1 | 5 | 2 | 3 |
| U2 | 9 | 5 | 7 |
| U3 | 9 | 5 | 6 |
| U4 | 8 | 3 | 3 |
| U5 | 9 | 2 | 4 |
| INSUFF | 3 | 0 | 3 |
| OOS | 2 | 0 | 2 |

Specialists with an eval family: 13 of 14 groups (all except **CARDIO**; CARDIO has 3 train, 2 dev, 0 eval). Specialists with no dev family: OBGYN, OPHTH, PSYCH, RESP, URO_NEPH, none (dev only suits model selection for the remaining groups). Onset-dependent families counted in each urgency they can take. S1 for comparison: train 50 / dev 14 / test 11 / challenge 11 families, 7 specialists with no test family.

## 5. What S2 can and cannot support
- Can: per-urgency descriptive evaluation on unseen families, family-level cluster-bootstrap CIs, hypothesis exploration.
- Cannot: reliable per-specialist recall (eval holds 1–3 families per specialist; Wilson half-width >= 0.29 at n=5, >= 0.38 at n=2); any claim of generalisation to new concepts beyond this authored lexicon; a final test.
- Decision: do **not** manufacture a test set by paraphrasing existing families. Paraphrases of one concept are dependent samples.

## 6. Issue status
| Issue | Status |
|---|---|
| Specialists without evaluation families | Partially resolved (CARDIO still none; per-specialist n is 1–3) |
| Every urgency class in eval | Resolved for S2 on 86 families (small n) |
| Family-level leakage control | Resolved within the authored lexicon (manual clustering; cosine check negative) |
| Paraphrase/language variants cross partitions | Resolved (inherit family partition; tested) |
| Genuinely held-out challenge | Unresolved (requires new families; none exist) |
| Reliable 13-class evaluation | Unresolved / infeasible at this size |
| Exposure honestly marked | Resolved |

## 7. Future evaluation protocol (to be executed only after approval)
**Partitions** family-level train/dev/test/challenge; test and challenge sealed, created from new reviewed families; challenge never inspected before the final run. **Support requirement**: >= 10 independent families per reported class cell (Wilson half-width <= 0.23); cells below that are reported as descriptive only; report class and family counts for each partition.
**Metrics** macro-F1, balanced accuracy, per-class recall and precision, confusion matrices, per-language performance (English, Hindi, Romanized, Hinglish), cross-language agreement (fraction of scenarios with the same predicted label across language variants), plus the label-permuted control.
**Baselines** (i) shortcut-only (length, negation, person, time features), (ii) TF-IDF + logistic regression per language, (iii) multilingual transformer fine-tuned with a standard multitask loss. Note: the cached `paraphrase-multilingual-MiniLM-L12-v2` is not valid for Romanized Hindi and Hinglish; choose and justify an encoder first.
**H1 comparison** consistency-learning model versus an otherwise identical multitask baseline (same encoder, data, seeds, schedule, selection on dev only). Success requires a macro-F1 gain on unseen concept families, with a cluster bootstrap over families (>= 5 seeds, Holm correction), and a trivial-agreement control (a constant or shortcut predictor also scores high cross-language agreement, so agreement alone is not evidence). Power: n ≈ 7.84·SD²/δ² families; SD 0.3, δ 0.05 gives ≈ 282; δ 0.10 gives ≈ 71 (assumption-laden, from a normal approximation). The current 86 families cannot detect δ = 0.05.
