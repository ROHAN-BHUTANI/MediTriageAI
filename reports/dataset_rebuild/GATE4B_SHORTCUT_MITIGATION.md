# GATE 4B — Shortcut Mitigation

Status: researcher/AI-assisted work. No native-speaker review, no clinician review, no model trained. All numbers are single-run diagnostics without confidence intervals.

## 1. What was changed (exact)
- New file `data/meditriageai_hx/pilot_v1_2_style_balanced.jsonl` (built by `scripts/hx/build_v1_2.py` from read-only v1.1; seed 20261212). v1.0 and v1.1 are untouched; scenario IDs, labels, scenarios, original and phrasing-C texts, and S1 groups are byte-for-byte equal (test `test_v1_2_is_additive_over_v1_1`).
- `style_variants` (367 records x 4 languages): one authored counterfactual per concept family (`scripts/hx/lexicon_v12_style.py`), same clinical content, different narrative person/form.
  - 72 families rewritten as observer wording or neutral fragments for U2–U5/vague; 5 U1 families (heavy_bleed, choking, overdose_intent, swelling_breath_allergy, large_burn) rewritten in first person; 5 U1 families kept neutral fragments because first-person reporting is implausible (not_breathing, unresponsive, ongoing_seizure, pregnancy_bleed_faint, poison_ingested).
  - No symptom, severity, duration or risk feature was added or removed (anchor semantics were kept; see changelog `pilot_v1_2_changelog.json`).
- `surface_variants` (122 records, exactly one third of every urgency class): label-neutral "informal" perturbation of the counterfactual (lowercase Latin text, drop final punctuation).
- `scripts/hx/gate4_analysis.py`: `all_texts` and the cue classifier now also read `style_variants`/`surface_variants` (absent in v1.0/v1.1; re-running v1.1 reproduced Gate 4 numbers exactly).
- New `scripts/hx/gate4b_style_audit.py` (heuristic features, bias-corrected Cramér's V).

## 2. Cause of the 85% third-person wording in U1 (evidence)
The v1.0 U1 phrasings were authored as bystander emergency calls ("my father is not breathing"), because several U1 situations (not breathing, unresponsive, seizing, fainted, child poisoned) are naturally reported by someone else. The generator then assigned that authoring pattern to the whole class while other classes were authored first-person. This is an authoring-process confound, not a clinical signal. v1.1 phrasing C reduced it only to 72.5%.

## 3. Before / after (English text units)
| Feature (Cramér's V vs urgency class) | v1.0 | v1.1 | v1.2 pooled | Status |
|---|---|---|---|---|
| person (first/observer/neutral) | 0.607 | 0.550 | **0.177** | partly resolved |
| form (fragment/sentence) | 0.372 | 0.322 | 0.395 | unresolved (slightly worse) |
| negation | 0.308 | 0.234 | 0.240 | unresolved |
| time expression | 0.268 | 0.390 | 0.438 | unresolved (worse) |
| length bin | 0.439 | 0.420 | 0.406 | unresolved |
| final punctuation | 0.867 | 0.863 | 0.526 | partly resolved |
| context-clause position | 0.238 | 0.255 | 0.173 | partly resolved |

Observer wording by class: U1 85% (v1.0) -> 72.5% (v1.1) -> 43.6% (v1.2 pooled); U2–U5 ~40–42%; INSUFF 25%; OOS 0%. First-person: U1 30%, U2–U5 45–52%.

Cue-only classifiers (leave-family-out 5-fold CV on train+dev; test/challenge never used), urgency macro-F1:
| Classifier | v1.1 | v1.2 |
|---|---|---|
| BoW English | 0.433 | 0.366 |
| BoW Hindi | 0.476 | 0.414 |
| BoW Romanized | 0.463 | 0.488 |
| BoW Hinglish | 0.493 | 0.436 |
| char English | 0.474 | 0.415 |
| structure-only (length, negation, time, commas, opener) | 0.315 | **0.359** |
| label-permuted control | 0.175 | 0.130 |
Specialist macro-F1 (BoW English) 0.243 -> 0.255; structure-only 0.107 -> 0.103. v1.2 has 906 documents versus 546, so the comparison is not like-for-like; differences of about 0.05 are within the spread of the permuted control (0.13–0.175).

## 4. Honest assessment
- The person-style shortcut is reduced only **in the pooled corpus**. The counterfactual set alone is reverse-confounded (style_cf: U1 0% observer, U2–U5 95–100% observer; English-only V = 0.642). Rule for any future training or evaluation: original, phrasing-C, style and surface texts of a family must always be used together and never filtered by kind. This is a real design risk and is **not** resolved by data alone.
- Structure-only urgency classification **rose** (0.315 -> 0.359). Length, negation and time-word structure still predict class. Reasons: INSUFF/OOS are inherently short; clinical classes carry duration expressions that follow from the concept (a U4/U5 "for a week" is semantic, not purely stylistic). Per instruction, no clinical information was removed to lower scores.
- Lexical (BoW) cue strength dropped modestly for English, Hindi and Hinglish; not for Romanized Hindi.
- Counterfactuals add only 86 distinct texts per language (one per family, reused across scenarios), so they are a diversity patch, not new concept coverage.
- Mixed-gender-marker heuristic and "ambiguous spelling" flags were tested earlier and rejected (false positives).

## 5. Issue status
| Issue | Status |
|---|---|
| Observer/third-person marks U1 | **Partially resolved** (pooled only; per-source confound remains) |
| Sentence form / fragment | Unresolved |
| Negation | Unresolved (structural; semantic reasons exist) |
| Duration/time expressions | Unresolved |
| Sentence length | Partially resolved (marginal) |
| Final punctuation | Partially resolved |
| Repeated templates / opener | Unresolved for template reuse (same phrasing across scenarios of a family); opener V = 0 |
| Individual-word shortcuts | Partially resolved (BoW F1 down 0.03–0.07, single seed) |

## 6. Remaining risks and next controlled counterfactuals (not done in Gate 4B)
Per-family minimal-pair rewrites that vary exactly one factor (person, negation, duration) while holding clinical content fixed, reviewed by a human before use; a style-adversarial or style-balanced sampler; a shortcut-only baseline reported alongside every model result.
