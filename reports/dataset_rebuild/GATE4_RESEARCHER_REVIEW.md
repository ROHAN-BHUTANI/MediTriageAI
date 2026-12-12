# Gate 4: Researcher Review of the 367-scenario pilot

**Who reviewed:** an AI-assisted researcher review (Claude, under your Gate 4 authorisation). It is not a human researcher's sign-off, not a clinical review and not a native-speaker review. No scenario is marked clinician-reviewed; `clinician_review` is null everywhere. Human researcher confirmation columns are left blank in `pilot_v1_1_review_sheet.csv`.

**Immutable baseline.** Hashes recorded before any work are in `reports/dataset_rebuild/gate4/ORIGINAL_HASHES_BEFORE_GATE4.txt`; `sha256sum -c` still passes for all four originals (`pilot_v1.jsonl`, `schema.json`, `pilot_v1_review_sheet.csv`, `pilot_v1_qa_status.json`), and a test enforces it. All corrections are in a new version, `data/meditriageai_hx/pilot_v1_1_revised.jsonl`, with a per-scenario change log. No scenario was deleted; labels and splits are unchanged.

## 1. What "all 367 inspected" means here
1. **Every authored concept phrasing was read in all four languages** (86 families, 172 unique scenario cores). All 367 scenarios are renderings of these cores plus level-neutral attribute clauses.
2. **All 367 rendered English texts were read one by one**, which found defects that concept-level reading missed (section 3, items 5-8).
3. **Automated per-scenario checks ran on all 367** (rule re-derivation, age cues, meaning-anchor checks across languages, spelling ambiguity, Romanized/Hinglish duplication, rendering checks).
4. I did **not** read all 1,468 rendered Hindi/Romanized/Hinglish texts individually; for those I read every core phrasing and relied on automated checks for the rendered variants. A human reviewer should treat the review sheet as a prompt, not a certificate.

Per-scenario record with status and explanation for every non-accepted scenario: `reports/dataset_rebuild/gate4/v1_0/per_scenario_review.csv` (original pilot) and `.../v1_1/per_scenario_review.csv` (revised). Statuses: accepted, accepted with concern, revision required, rejected.

## 2. Results
| Status | Original pilot v1.0 | Revised v1.1 |
|---|---|---|
| Accepted (no issue found by this review) | 208 | 216 |
| Accepted with concern | 133 | 151 |
| Revision required | 26 | 0 (corrected, re-review pending) |
| Rejected | 0 | 0 |

No scenario was rejected: no urgency or specialist label was found that contradicts the frozen rule for the stated text. "Accepted" means no defect was found by this review, which is weaker than "correct".

## 3. Findings (what drove the non-accepted statuses)
| # | Finding | Scope | Handling |
|---|---|---|---|
| 1 | Hindi/Romanized text of `testicular_pain` phrasing 1 says "lower waist/back"; English/Hinglish say "groin". Meaning drift | 4 scenarios | Corrected in v1.1 |
| 2 | `open_fracture` phrasing 0: English/Hinglish "forearm", Hindi/Romanized "wrist" | 4 scenarios | Aligned to "wrist" in v1.1 |
| 3 | Text states "child"/"baby"/"newborn" but `age_group = unspecified` | 6 scenarios | `age_group` set from explicit text only (`age_basis = explicit_in_text`) |
| 4 | Ambiguous respellings: Romanized/Hinglish "he" for "hai" (collides with English "he") and "or" for "aur" (English "or") | 263 variant texts across 136 + 127 scenarios | Reverted to "hai"/"aur"; both removed from the spelling-variation set |
| 5 | **Generator bug:** vague/out-of-scope texts have a capital letter after the opener ("Hi, My body feels strange.") | up to 32 scenarios (51 variant texts changed) | Fixed in v1.1 |
| 6 | **Contradiction:** a "built up gradually" onset clause attached to a knife cut and an ankle twist | 2 scenarios | Clause removed in v1.1 |
| 7 | **Class-specific clauses:** the associated-symptom clause ("I also feel tired", etc.) appears only in U4 (14) and insufficient-information (12) scenarios; the duration clause only in U3 (8) and U4 (1) | about 35 scenarios | **Not removed** (it is part of the stated scenario). Flagged as a shortcut; generator must distribute neutral clauses uniformly (see GATE4_SHORTCUT_AUDIT.md) |
| 8 | Redundant clause ("tired" stated twice) | 2 scenarios | Flagged only |
| 9 | Specialist label is one of several plausible classes and the frozen set has no better home (21 families, e.g. anaphylaxis, poisoning, snakebite, burns, trauma, overdose, syncope) | about 84 scenarios | Flagged; see GATE4_TAXONOMY_CONSISTENCY.md. Labels unchanged |
| 10 | Urgency sits on a boundary (12 families, e.g. overdose, poison, suicidal plan, deep cut, heartburn) | about 54 scenarios | Flagged; labels unchanged |
| 11 | Hinglish text identical or near-identical to Romanized text (not real code-switching) | 3 scenarios | Flagged; not rewritten |

## 4. Answers to the ten per-scenario questions
- *Understandable?* Yes for all 367 at concept level; the three vague onset-dependent items are intentionally terse ("Belly pain, very bad").
- *Natural?* Mixed. English is natural. Hindi register is often more formal than a patient message would be (see GATE4_LANGUAGE_QUALITY_AUDIT.md). Not validated by a speaker.
- *Urgency follows the frozen taxonomy?* Yes under the stated-information rule for all scenarios; 12 families are boundary cases a clinician must adjudicate.
- *Specialist follows the routing definitions?* Yes, but 21 families have more than one plausible class.
- *Rationale consistent?* Rationales are templated ("Concept 'x'. Stated features only..."). They are consistent but uninformative; they do not explain the specialist choice.
- *Symptoms inferred without evidence?* None found in the labels. The generator never adds unstated symptoms except the neutral clauses in finding 7.
- *Ambiguous?* 62 scenarios carry `uncertain=true` (U3 39, U4 15, U5 8); see taxonomy audit for an asymmetry.
- *Uncertainty flag appropriate?* Applied only toward a *more* urgent alternative; none toward a less urgent one, and none for U1/U2 even where U1/U2 boundary concerns exist.
- *Language variants consistent?* Two meaning drifts found and fixed (1, 2); no other anchor mismatches by automated check, with the check limited to about 25 anchor terms.
- *Shortcut revealing the label?* Yes: section 7 findings and GATE4_SHORTCUT_AUDIT.md.

## 5. Exposure disclosure (important for evaluation)
This review inspected all texts, including the test and challenge partitions, and v1.1 edits touched scenarios in every partition. No generator or lexicon change was motivated by test or challenge labels, and no model was trained, but the existing test and challenge sets can no longer be called untouched. See GATE4_EVALUATION_SPLIT_RECOMMENDATION.md.

## 6. Reproduce
`python scripts/hx/gate4_analysis.py --data data/meditriageai_hx/pilot_v1.jsonl --out reports/dataset_rebuild/gate4/v1_0`, `python scripts/hx/build_v1_1.py`, `python scripts/hx/finalize_v1_1.py`, `python scripts/hx/gate4_analysis.py --data data/meditriageai_hx/pilot_v1_1_revised.jsonl --out reports/dataset_rebuild/gate4/v1_1`. Verdict tables are in `scripts/hx/gate4_verdicts.py` (researcher judgement, open to challenge).
