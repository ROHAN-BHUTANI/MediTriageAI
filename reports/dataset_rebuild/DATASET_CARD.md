# Dataset Card: MediTriageAI-HX pilot v0.1.0

**Synthetic, unreviewed by any clinician, not clinically validated. For research on multilingual text classification only. Not for clinical use, triage, or patient-facing systems.**

- **Path:** `data/meditriageai_hx/pilot_v1.jsonl` (367 scenarios, 1,468 variant texts); schema `schema.json` (1.0.0-pilot-frozen); review sheet `pilot_v1_review_sheet.csv`; QA sidecar `pilot_v1_qa_status.json`.
- **Content:** fictional complaint scenarios in English, Hindi (Devanagari), Romanized Hindi and Hinglish. One label set per scenario: urgency U1-U5 (or none), one of 13 specialist routing classes (or none), flags `uncertain` / `insufficient_information` / `out_of_scope`, `alternative_urgency`.
- **Intended use:** testing whether same-scenario cross-lingual consistency training improves robustness (hypothesis H1 in NOVELTY_AND_PRIOR_ART_REVIEW.md); pilot-level pipeline and annotation-protocol checks.
- **Out of scope:** any medical decision, estimates of real-world accuracy, prevalence statements, claims of Indian clinical validity.
- **Source:** generated from an authored lexicon by `scripts/hx/generate_pilot.py` (seed 20261211). No real patient data; no MIMIC/MC-MED/Yale text.
- **Labels:** assigned by a deterministic rule on the structured scenario before wording (TAXONOMY_PROPOSAL.md). Taxonomy inspired by, but not equivalent to, ESI/MTS/CTAS/ATS; sources in SOURCE_REGISTER.md.
- **Distribution:** U1 40, U2 76, U3 88, U4 71, U5 60, insufficient 24, out-of-scope 8; uncertain flag 62. Stratified by design, **not prevalence**. Splits by concept family: train 216, dev 57, test 47, challenge 47 scenarios (86 families).
- **Quality checks:** schema 0 errors; 0 exact duplicates; 0 near-duplicate pairs across families; 0 label-rule inconsistencies; 0 families crossing splits; Hindi-English embedding proxy mean cosine 0.77 (7 below 0.5, informational). See DATASET_QUALITY_REPORT.md.
- **Review status:** all records `generated`; automated QA passed 367/367. Researcher review not yet done. **Clinician review: none.** `clinician_review` is null.
- **Known limitations:** low lexical diversity (about 2 phrasings per family); shortcut tokens present; Hindi/Hinglish unverified by native speakers; Romanized-equivalence not checkable with available tools; no paediatric variation; small test/challenge sets (about 10 families each); text-only urgency is a different construct from clinical triage.
- **Risks:** a model that scores well may be using lexical shortcuts; scores must not be presented as clinical performance. Synthetic text can hide hallucination and mode collapse.
- **Licence / reuse:** none assigned; internal research use pending supervisor decision. No third-party rubric text is included.
- **Maintenance:** versioned; any change to taxonomy, schema or generator creates a new version.
