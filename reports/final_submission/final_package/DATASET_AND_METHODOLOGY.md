# Dataset and Methodology (MEDiTRIAGEAI-HX)

Primary sources in the repo: `reports/dataset_rebuild/` (Gate 2, 4, 4B documents), `data/meditriageai_hx/`, `scripts/hx/`. All figures below were taken from those files or re-computed this session. **Synthetic data. No real patient text. Not clinically validated.**

## 1. What the dataset contains
| Version | File | Content | Status |
|---|---|---|---|
| v1.0 | `pilot_v1.jsonl` | 367 scenarios, 86 concept families, 4 language variants each (1,468 texts) | frozen; hash-checked |
| v1.1 | `pilot_v1_1_revised.jsonl` | + one independently authored phrasing ("C") per family and language; age attribute; review fields | frozen |
| v1.2 | `pilot_v1_2_style_balanced.jsonl` | + style counterfactuals (one per family/language), + label-neutral surface variants (122 records) | proposal-quality; used for exploratory baselines only |
| S2 | `splits_S2_family_map.json` | family-level split proposal: 45/16/25 families (train/dev/eval) | all families EXPOSED |
Languages: English, Hindi (Devanagari), Romanized Hindi, Hinglish. Class distribution (scenarios): U1 40, U2 76, U3 88, U4 71, U5 60, INSUFF 24, OOS 8; 62 scenarios carry an uncertainty flag. 13 specialist classes (GEN_MED, CARDIO, RESP, NEURO, GI, GEN_SURG, ORTHO, ENT, OPHTH, DERM, OBGYN, PSYCH, URO_NEPH) plus "none" for INSUFF/OOS; paediatrics is an age attribute, not a class.

## 2. How scenarios and language variants were generated
Authored lexicon (`scripts/hx/lexicon.py`: concepts with fictional complaints, authored by the Claude model, not by clinicians) → a seeded generator (`generate_pilot.py`, seed 20261211) combines a concept with neutral attributes (duration, onset, associated non-discriminating symptoms, location context) → labels assigned from the specification **before** wording → rendered into the four languages from the same specification; Romanized text gets random spelling variants. v1.1 and v1.2 added authored phrasings and counterfactuals by the same author. Provenance fields record generator, version, review status. Protocol: `SYNTHETIC_GENERATION_PROTOCOL.md`.

## 3. How labels were assigned
Urgency U1–U5 and specialist follow a frozen rule (`assign_label`, `TAXONOMY_PROPOSAL.md`): the most urgent *stated* feature determines the level; unstated information is never inferred; missing level-changing information (e.g. onset) sets `uncertain` with an `alternative_urgency` (adjacent level; 0 violations checked). Labels are therefore a **function of the concept family** (82 of 86 families have a single urgency; 4 onset-dependent families have 2–3). They encode the authors' reading of public triage principles (sources S1–S4, S6–S9 verified in `SOURCE_REGISTER.md`); official CTAS and MTS text and the WHO adult triage tool remain **unverified**. This is a researcher judgement under a frozen rubric, **not clinical ground truth**.

## 4. Splitting methodology
- S1 (original): family-level, stratified by urgency only → broken for specialists: 7 of 13 specialists had no test family; RESP and CARDIO were train-only; U1 had one family each in test and challenge (Gate 4).
- S2 (Gate 4B): family-level, seeded search over related-family clusters (13 clinical manual groups + 4 groups for INSUFF/OOS; TF-IDF near-duplicate check found no pair ≥ 0.5, max cosine 0.271) maximising specialist/urgency coverage in eval. 0 clusters span partitions. Coverage: every urgency class appears in eval; 13 of 14 specialist groups in eval (CARDIO none); dev has no INSUFF/OOS family and no family for OBGYN, OPHTH, PSYCH, RESP, URO_NEPH.

## 5. Family-leakage checks
Language variants and paraphrases inherit their family's partition (tested in `tests/test_hx_gate4b.py`). Cross-partition cluster count 0 (clusters are manual + cosine; manual judgement is a stated limitation). The splitting unit is the authored concept family; semantically related families could still share clinical vocabulary across partitions.

## 6. Shortcut-classifier results (leave-family-out CV, train+dev only)
Urgency macro-F1: v1.0 BoW-English 0.515, structure-only 0.404; v1.1 0.433 / 0.315; v1.2 0.366 / 0.359; label-permuted control 0.13–0.175. Observer/third-person wording marked U1 in 85% (v1.0), 72.5% (v1.1) vs ≈0–8% elsewhere; person-style association (Cramér's V) 0.607 → 0.550 → 0.177 (pooled v1.2). Structural cues (length, negation, time words, final punctuation) still associate with class (V 0.24–0.53). Source: `GATE4_SHORTCUT_AUDIT.md`, `GATE4B_SHORTCUT_MITIGATION.md`.

## 7. Counterfactual confounding (a negative result)
The style counterfactuals fix the person-style shortcut only when pooled with the original texts. Taken alone they are reverse-confounded (U1 0% observer, U2–U5 95–100%). They are reused across all scenarios of a family, so they add 86 distinct texts per language, not new concepts. Structure-only urgency macro-F1 rose from 0.315 to 0.359 after adding them.

## 8. Language quality and review status
Automated checks only (script consistency, Hinglish ≠ Romanized, anchor terms; 2 flagged rows of 1,032 in the worksheet; 50 rows with uncertain terms preserved). **No native-speaker review. No clinician review. No second annotator.** The review in Gate 4 was AI-assisted researcher review and is not validation. `GATE4B_LANGUAGE_REVIEW_PROTOCOL.md` defines the human protocol (not executed).

## 9. Exposed evaluation partitions
All 86 families were inspected during Gate 4; S1 test and challenge were inspected explicitly. All partitions, including S2 eval, are **EXPOSED**. There is **no sealed held-out set**. Results on S2 dev/eval are development diagnostics only.

## 10. Missing specialist evaluation coverage
Families per specialist: NEURO 10, GEN_SURG 7, GEN_MED 7, GI 7, RESP 6, ENT 6, PSYCH 5, CARDIO 5, ORTHO 5, URO_NEPH 5, DERM 5, OBGYN 4, OPHTH 4. Reliable 13-class evaluation is infeasible (Wilson 95% half-width at recall 0.8 is 0.29 at n = 5 families, 0.38 at n = 2). Age: only 6 of 367 records state an age (4 infant, 2 child).

## 11. Quality statuses recorded
v1.1 researcher-review statuses: 216 accepted, 151 accepted with concern, 0 revision required, 0 rejected (AI-assisted). Automated QA 367/367 passed on v1.0/v1.1; v1.2 additions have `automated_qa = not_rerun_on_v1_2_additions` in the records.

## Use in the XLM-R experiment (added 2026-12-12)
Same v1.2 file and S2 split, unchanged labels. Task: 7-class urgency (U1–U5, INSUFF, OOS); none merged. Eval class support: U1 156, U2 284, U3 324, U4 212, U5 216, INSUFF 160 (3 families), OOS 52. Dev has no INSUFF/OOS. Hashes in `results/xlmr_base_hx_urgency/manifest.json`. Data card: `final_package/DATA_CARD.md`.
