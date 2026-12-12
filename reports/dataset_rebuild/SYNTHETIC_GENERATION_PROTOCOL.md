# Synthetic Generation Protocol (FROZEN for pilot v0.1.0, protocol `HX-GEN-1.0.0-pilot`)

All data are **fictional, synthetic and unreviewed by any clinician**. No real patient text, MIMIC, MC-MED or Yale data is used or derived.

## 1. Order of operations (labels before wording)
1. **Concept authoring** (`scripts/hx/lexicon.py`): about 74 fictional complaint concepts, each with a specialist, a base urgency, an optional onset-raised urgency, and 2 authored phrasings per language (English, Hindi Devanagari, Romanized Hindi, Hinglish). Authored by the Claude model (claude-sonnet-5-5) under researcher supervision; not native-speaker reviewed.
2. **Scenario specification**: the generator (`scripts/hx/generate_pilot.py`, seed 20261211) combines a concept with optional neutral attributes (duration, onset, associated non-discriminating symptoms, level-neutral location context). The specification is a structured record, not text.
3. **Label assignment before wording**: `assign_label` (TAXONOMY_PROPOSAL.md A.3) is applied to the specification only. Labels never depend on a language variant.
4. **Rendering**: each specification is rendered into four variants from the same specification; Romanized text gets random spelling variants (`SPELL`); openers are level-neutral.
5. **Provenance** is written per record (batch, generator, version, timestamp, source scenario, annotation method, review status).

## 2. Constraints
- Attributes that would change the level are never added as free text; the only level-changing qualifier is onset, and its absence is recorded as uncertainty.
- Level-neutral context and associated symptoms (tired, appetite, sleep) are appended only if they cannot affect the label rule.
- Vague text (6 bases) gets no level (`insufficient_information`); non-health text (4 bases) is `out_of_scope`.
- Stratified targets by urgency (not prevalence). Pilot size 367 scenarios (target 300-500), 1,468 variant texts.

## 3. Splits
Concept-family level (train/dev/test/challenge about 60/15/12/12%), seeded. All scenarios and variants of a family share a partition. Test and challenge are not used for prompt, lexicon, model or threshold selection. (Honest note: the validator and generator were run repeatedly on the full pilot during development; only train->dev diagnostics were examined for shortcuts, and test/challenge were never fitted or inspected for tuning.)

## 4. Review statuses
`generated` (all 367 records carry this in the JSONL) -> `automated_qa_passed` (recorded in the sidecar `data/meditriageai_hx/pilot_v1_qa_status.json`, 367/367) -> `researcher_reviewed` (not yet; use `pilot_v1_review_sheet.csv`) -> `clinician_reviewed` (**not available; never set**). `rejected` for scenarios failing review. `quality.clinician_review` is null everywhere.

## 5. Automated QA (scripts/validate_hx_dataset.py)
Schema; exact duplicates; near-duplicates (Jaccard >= 0.85); template concentration; script/language consistency; structural translation checks (numbers, onset marker); embedding translation proxy (Hindi only flagged); label re-derivation from the rule; leakage (family across splits, identical texts across splits); unnatural-repetition heuristic; shortcut tokens (purity >= 0.9, >= 8 occurrences); train->dev bag-of-words diagnostic. Thresholds were fixed before the run.

## 6. Known weaknesses (disclosed)
- About 2 authored phrasings per family: low lexical diversity; shortcut tokens exist (e.g. "achanak" -> U2 purity 0.91; "routine"/"karwana" -> U5). Some are genuine clinical cues; some are artefacts.
- Hindi/Hinglish naturalness and Romanized equivalence unverified by any speaker or by a reliable automatic check.
- No paediatric variation (`age_group` all unspecified).
- Labels are a researcher/AI judgement under a frozen rubric, not clinical truth.

## 7. Reproducibility
`python scripts/hx/generate_pilot.py` regenerates byte-identical output (tested in `tests/test_hx_pilot.py`); `python scripts/validate_hx_dataset.py`; `python scripts/hx/build_review_sheet.py`.

## 8. Not done / out of scope for the pilot
Scaling, LLM-generated free text, model training, using any real dataset, clinician review.
