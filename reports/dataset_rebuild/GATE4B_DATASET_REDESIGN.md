# GATE 4B — Dataset Redesign Proposal

Status: proposal for independent review. Nothing was scaled; no model trained; nothing committed.

## 1. Preservation (done first)
SHA-256 of all existing data, reports, scripts and tests recorded in `reports/dataset_rebuild/gate4b/HASHES_BEFORE_GATE4B.txt` before any change; re-checked at the end (see GATE4B_FINAL_DECISION.md). v1.0 and v1.1 and every Gate 2–4 report are unmodified. Every revision lives in a new file (`pilot_v1_2_*`, `splits_S2_*`, `gate4b/`). Two existing scripts were edited additively (`gate4_analysis.py` all_texts/cue classifier; hashes of the pre-change scripts are in the hash file).

## 2. Proposed redesigned dataset (version 1.2 now, v2 plan later)
| Layer | Content | State |
|---|---|---|
| Records | 367 scenarios, 86 families, labels/IDs unchanged | built (v1.2) |
| Style counterfactuals | one per family x 4 languages, controlled person/form | built |
| Surface perturbations | 122 records, class-uniform | built |
| Family split | S2 (train 45 / dev 16 / eval 25 families), all EXPOSED | built (proposal) |
| Language worksheet | 1,032 rows (86 families x 3 kinds x 4 languages), native columns blank | built |
| New families | generation plan only | planned, none generated |
| Sealed challenge | 0 families today | planned |

## 2a. Concept-family diversity — generation plan (no new data created)
Goal: raise from 86 to a pilot-v2 target of about 200 families (50–60 per urgency tier needed for the evaluation protocol), **varying clinical meaning, not wording**.
1. **Cell targets.** At least 10 independent families per specialist x broad-urgency cell where clinically plausible (13 specialists x U2/U3/U4–5 groups), and >= 10 per urgency class. Current gaps: OBGYN 4, OPHTH 4, and U1 with only 10 families.
2. **Candidate source concepts** come from the verified source register only (S1–S4, S6–S9 in the Gate 2 `SOURCE_REGISTER`); official CTAS, official MTS and the WHO adult triage tool remain UNVERIFIED and must not be cited as basis until their text and licence are verified. A candidate concept needs a recorded source pointer; no concept may be added from memory.
3. **Dedup gate.** A new family is accepted only if TF-IDF/embedding cosine to every existing family < 0.5 and a human confirms a different clinical meaning (different symptom set, body system, or acuity driver) — not a rewording.
4. **Required fields per scenario**: `scenario_id`, `concept_family`, language variants (en/hi/romanized/hinglish), `labels` with `rationale`, `provenance.generator_*`, `quality.researcher_review.status`, `quality.linguistic_review`, `clinician_review` (null until a real clinician reviews). Labels remain a function of stated information; uncertainty stays a separate field.
5. **Style plan**: author each family in at least two person/form styles per class from the start, with per-class style quotas verified by `gate4b_style_audit.py` before acceptance (observer share within +-10 points across classes unless the semantics force otherwise).
6. **Sealed challenge**: new families written by a different author/session than the training families, hashed, frozen and not inspected by the model developer; at least 3 per urgency class and per major specialist where feasible.
7. **Review chain**: automated QA -> AI-assisted researcher review (not clinical) -> native-speaker language review -> clinician review (age-sensitive and U1/U2 labels first). Status words stay "AI-authored" until each human step actually happens.
Stopping rule: do not generate until this plan, the age plan and the language protocol are approved.

## 2b. Issue status
| Issue | Status |
|---|---|
| Original data preserved, hashes recorded | Resolved |
| Narrative/person shortcut | Partially resolved (GATE4B_SHORTCUT_MITIGATION.md) |
| Specialist evaluation split | Partially resolved (GATE4B_EVALUATION_REPAIR.md) |
| Concept-family diversity | Unresolved (plan only; still 86 families) |
| Language quality | Unresolved (worksheet and protocol only) |
| Age coverage | Unresolved (plan only) |
| Clinical validity | Unresolved (no clinician) |

## 3. Remaining risks
Labels are a deterministic function of an AI-authored lexicon; the lexicon itself is unvalidated; all texts synthetic; family count too small for 13-class claims; authoring-style leakage may recur in new families if the style quotas are not enforced from the start.
