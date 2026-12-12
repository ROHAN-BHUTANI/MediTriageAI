# MediTriageAI-HX Schema `1.0.0-pilot-frozen`

Machine-readable: `data/meditriageai_hx/schema.json` (JSON Schema draft-07; all 367 pilot records validate with the `jsonschema` package, 0 errors; also checked by `scripts/validate_hx_dataset.py`). One JSONL record = one **scenario** with four language variants. Labels live on the scenario, never on a variant.

| Group | Fields |
|---|---|
| Identity | `scenario_id`, `dataset_version`, `synthetic` (must be true), `concept_family` (split unit) |
| Provenance | `generation_batch`, `generator_model`, `generator_version`, `generated_at`, `source_scenario`, `annotation_method`, `review_status` |
| Variants | `variants.{english,hindi,romanized_hindi,hinglish}` each with `text` and variation metadata (original/normalised spelling, language composition, code-switching pattern) |
| Scenario | `stated_symptoms`, `duration`, `onset`, `associated_symptoms`, `severity_description`, `context`, `age_group`, `missing_information`, `ambiguity_flags`. Absent facts are null or empty; `stated_symptoms` may be empty only for out-of-scope or insufficient-information records |
| Labels | `primary_specialist` (13 classes or null), `secondary_specialists`, `urgency` (U1-U5 or null), `uncertain`, `alternative_urgency`, `insufficient_information`, `out_of_scope`, `label_confidence`, `rationale` |
| Quality | `automated_qa`, `researcher_review`, `clinician_review`, `duplicate_similarity`, `translation_consistency`, `contradiction_flags`, `split_group` |

Rules
- `review_status` in {generated, automated_qa_passed, researcher_reviewed, clinician_reviewed, rejected}. `clinician_review` is **null in every record** and `clinician_reviewed` is never used, because no clinician has reviewed anything. AI review does not set either field.
- `urgency` is null only when `insufficient_information` or `out_of_scope` is true.
- `split_group` in {train, dev, test, challenge}, assigned per concept family; challenge/test never used for tuning.
- Changes after this freeze require a new schema version and changelog entry. Changes in this freeze versus draft 0.1.0: added `concept_family`, `alternative_urgency`, `age_group`; allowed empty `stated_symptoms` for the 8 out-of-scope records.
