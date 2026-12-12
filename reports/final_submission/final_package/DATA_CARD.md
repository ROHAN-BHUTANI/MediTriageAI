# Data Card: MEDiTRIAGEAI-HX v1.2 (synthetic)

| Field | Value |
|---|---|
| Purpose | Research test-bed for multilingual complaint urgency classification and shortcut analysis. Not for care decisions. |
| Provenance | 100% synthetic. Text and labels authored by an AI system from a deterministic lexicon (`scripts/hx/lexicon*.py`, `generate_pilot.py`, `build_v1_2.py`). No real patient data, no scraped text. |
| File | `data/meditriageai_hx/pilot_v1_2_style_balanced.jsonl` (367 scenarios; 86 concept families); split map `splits_S2_family_map.json`; SHA-256 in `results/xlmr_base_hx_urgency/manifest.json` |
| Languages | English, Hindi (Devanagari), Romanized Hindi, Hinglish; each scenario rendered in all four |
| Documents | 2,532 train + 956 dev + 1,404 eval (all text kinds: original, phrasing C, style counterfactual, surface variant) |
| Labels | Urgency U1–U5; flags insufficient_information, out_of_scope, uncertain (+ alternative level); 13 specialist groups. Used in XLM-R task as 7 classes: U1–U5, INSUFF, OOS |
| Scenario counts | U1 40, U2 76, U3 88, U4 71, U5 60, INSUFF 24, OOS 8 |
| Label rule | Most urgent *stated* feature fixes the level; unstated information never inferred. Label = function of concept family (82 of 86 families have a single urgency). |
| Split S2 | family-level, 45/16/25 families; manual related-family clusters kept together; CARDIO absent from eval; INSUFF/OOS absent from dev |
| Documents per class | train U1 272, U2 488, U3 548, U4 528, U5 480, INSUFF 160, OOS 56; dev 104/240/300/208/104/0/0; eval 156/284/324/212/216/160/52 |
| Known biases | Authoring shortcuts (observer wording vs urgency; structure) reduced but not removed; style counterfactual set alone reverse-confounded; only 86 families; templated phrasing; Hindi/Hinglish not native-reviewed |
| Quality checks | Automated only: script consistency, anchor terms, hinglish ≠ romanized; 2 of 1,032 worksheet rows flagged; 50 rows with uncertain terms |
| Not done | Clinician review, native-speaker review, second annotator, sealed test set |
| Partition status | All partitions inspected during review: exposed |
| Permitted use | Method development, teaching, shortcut research. |
| Not permitted / not valid | Clinical decision support, claims of clinical accuracy, claims of real-world language coverage, presenting as patient data |
| Related credentialed data | MIMIC-IV-ED and MC-MED are separate, credentialed, English-only; they remain local and are not part of this dataset |
