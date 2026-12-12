# Gate 4: Final Decision

## Classification: **A. Suitable for exploratory baseline experiments only**
Not B: controlled research experiments (including the Gate 2 hypothesis H1 on cross-lingual consistency) cannot be supported yet, because the evaluation partitions and several shortcuts below would make any measured difference uninterpretable. Not C: the data are internally consistent, reproducible, leakage-checked at family level, and useful for exploring pipelines, cue-only baselines and error analysis, provided no result is presented as evidence of clinical or multilingual competence.

## Evidence
| Question | Evidence | Verdict |
|---|---|---|
| Are labels consistent with the frozen rule? | 0 inconsistencies in 367; no rejected scenario; 12 urgency-boundary and 21 specialist-ambiguity families flagged for a clinician | Yes, for a researcher-defined rule |
| Are the texts defect-free? | Review found meaning drift (8 scenarios), contradictions (2), age inconsistencies (6), ambiguous spellings (263 texts), capitalisation bug (up to 32 scenarios); all corrected in v1.1 | Improved, not proven |
| Can labels be guessed without understanding? | Surface structure alone: urgency macro-F1 0.40 (v1.0) / 0.32 (v1.1) versus about 0.16 permutation control; BoW 0.43-0.60; observer wording 85% in U1; class-specific generator clauses | **No: significant shortcuts remain** |
| Is language diversity adequate? | 3 phrasings per family (was 2); formal register; noun-level code-switching; AI-authored | **No** |
| Is language quality validated? | No native speaker, no external tool; embedding proxy invalid for Romanized/Hinglish | **No** |
| Are evaluation sets reliable? | U1 has 1 family in test and in challenge; 7 of 13 specialists absent from test; RESP/CARDIO only in train; test and challenge now seen | **No** |
| Is the taxonomy validated? | No clinician; no second annotator; uncertainty recorded only upward; secondary specialists unused | **No** |
| Is age covered? | 6 of 367 records state an age; no older-adult data | **No** |

## What "A" permits
- Verifying the training/evaluation pipeline, tokenisation and metrics code on the dev partition.
- Cue-only and keyword baselines as diagnostics, reported next to the shortcut results in `GATE4_SHORTCUT_AUDIT.md`.
- Error analysis on the dev partition.
## What it does not permit
- Any claim of clinical validity, multilingual competence, native-speaker quality, benchmark novelty or algorithmic novelty.
- Testing H1, selecting models on test/challenge, or reporting per-class results with fewer than 10 independent families.
- Scaling or model training in this phase (not authorised; none done).

## Conditions to reach B (in order)
1. Approve or reject the taxonomy revision proposals R1-R6 (`GATE4_TAXONOMY_CONSISTENCY.md`).
2. Redesign the generator per `GATE4_SHORTCUT_AUDIT.md` section 5 (uniform clauses, first- and third-person scenarios in every class, matched registers, 6-8 phrasings per concept) and pass a shortcut gate (surface-only classifier within about 0.05 macro-F1 of the permutation control).
3. Scale to the family counts in `GATE4_EVALUATION_SPLIT_RECOMMENDATION.md` with joint urgency x specialist stratification and a **new untouched challenge set**.
4. Native-speaker review of Hindi/Romanized/Hinglish, and at least two independent annotators with agreement statistics; a clinician if one becomes available.
5. Complete the systematic prior-art search before any novelty wording.

## Artefacts
- Preserved originals (hashes in `reports/dataset_rebuild/gate4/ORIGINAL_HASHES_BEFORE_GATE4.txt`): `pilot_v1.jsonl`, `schema.json`, `pilot_v1_review_sheet.csv`, `pilot_v1_qa_status.json`.
- New v1.1 in `data/meditriageai_hx/`: `pilot_v1_1_revised.jsonl` (367 scenarios, same IDs, labels, splits), `pilot_v1_1_changelog.json` (per scenario; 8 meaning fixes, 2 contradiction fixes, 51 capitalisation fixes, 263 spelling reversions, 6 age attributes, 367 extra phrasings), `schema_v1_1.json`, `pilot_v1_1_split_info.json`, `pilot_v1_1_class_distribution.json`, `pilot_v1_1_review_sheet.csv`, `pilot_v1_1_hashes.json`. Each v1.1 record links to its original through `provenance.derived_from` (file hash and scenario ID).
- v1.1 automated QA (`reports/dataset_rebuild/gate4/v1_1/qa_main`, `qa_phrasingC`): 367 of 367 pass in both views; 0 exact duplicates, 0 families crossing splits; 7 and 9 informational low-similarity Hindi flags.
- v1.1 class distribution unchanged from v1.0: U1 40, U2 76, U3 88, U4 71, U5 60, insufficient 24, out-of-scope 8; uncertain 62; researcher status 216 accepted / 151 accepted with concern / 0 revision required / 0 rejected; linguistic status 4 flagged, 363 automated-checks-only (not validated).
- Scripts: `scripts/hx/gate4_analysis.py`, `gate4_verdicts.py`, `lexicon_v11.py`, `build_v1_1.py`, `finalize_v1_1.py`; `scripts/validate_hx_dataset.py` gained `--out-dir` so it no longer needs to touch original outputs; tests in `tests/test_hx_pilot.py` (11 passing).

## Honest limits of this review
It was performed by an AI model, with no human researcher, native speaker or clinician. The accepted statuses mean "no defect found by this review". The phrasing-C text is itself AI-authored and unreviewed. The classifier diagnostics use one seed and no intervals.

**Stopping here for independent review.**
