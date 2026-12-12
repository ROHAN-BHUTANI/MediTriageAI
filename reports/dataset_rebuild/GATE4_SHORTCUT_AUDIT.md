# Gate 4: Shortcut Audit

Data: original pilot v1.0 versus revised v1.1. All numbers come from `scripts/hx/gate4_analysis.py` (`reports/dataset_rebuild/gate4/{v1_0,v1_1}/gate4_analysis.json`). The classifier diagnostics use **train+dev partitions only** (64 families, 273 scenarios), leave-family-out 5-fold; test and challenge were never used for fitting. This is a diagnostic of learnability from surface cues, **not a model result**. One seed, no confidence intervals; differences of a few points are within noise.

## 1. Can labels be predicted without understanding?
Urgency, macro-F1 (majority-class accuracy 0.256; label-permutation control about 0.15-0.18):
| Feature set | v1.0 | v1.1 |
|---|---|---|
| Bag of words, English | 0.515 | 0.433 |
| Bag of words, Hindi | 0.449 | 0.476 |
| Bag of words, Romanized | 0.602 | 0.463 |
| Bag of words, Hinglish | 0.549 | 0.493 |
| Character n-grams, English | 0.518 | 0.474 |
| **Structure only** (length, negation, time words, commas, opener, gender marker) | **0.404** | **0.315** |

Specialist macro-F1 (majority accuracy 0.099): BoW English 0.229 / 0.243, Romanized 0.233 / 0.285, Hinglish 0.223 / 0.281; structure only 0.116 / 0.107.

Reading: unseen concept families are classified well above chance from words alone, and **surface structure with no medical content already reaches 0.40 macro-F1 for urgency in v1.0**. v1.1 lowers the structure-only and English BoW numbers moderately but does **not** remove the effect; specialist cue strength rose slightly (more topic words per family). Per-class recall (BoW English, v1.0): INSUFF 0.63, U1 0.50, U2 0.52, U3 0.56, U4 0.67, U5 0.73, OOS 0.00.

## 2. Predictive individual words (purity >= 0.9, >= 8 texts, with number of independent families)
Urgency, tokens supported by >= 3 families (v1.0): English: worse (U3, 9 families), gradually (U3, 8), week (U4, 6), routine (U5, 6), he / she (U1, 6), advice (U5, 6), years (U5, 5), occasional (U5, 4). Hinglish: dheere (U3, 10), achanak (U2, 10; purity 0.91, n=22), badhta (U3, 9), chahiye (U5, 7), routine, advice, karwana, saalon, baare (U5). Hindi/Romanized: धीरे/dheere (U3, 12), चाहिए/chahiye (U5, 8), नियमित/niyamit, सलाह/salaah, जाँच/jaanch (U5, 5-6).
Specialist (v1.0): headache (NEURO, 5 families), urine (URO_NEPH, 4), months/pregnant (OBGYN), vision/eye (OPHTH), cough (RESP), cut (GEN_SURG).

Classification of these cues:
- **Clinically meaningful content (keep):** sudden/achanak (onset), gradually/dheere/worse (progression), chronic/years/occasional (chronicity), routine/follow-up/advice/check-up (non-urgent intent), organ words for the specialist task (headache, urine, eye, cough). Removing them would remove medically meaningful distinctions. A model using them is not cheating, but it shows the benchmark can be solved by keyword spotting, so success must not be described as clinical understanding.
- **Artefacts (should be controlled):** the items in section 3.

Note on counts: v1.1 has more texts per family, so more tokens cross the n >= 8 threshold (urgency tokens with >= 3 families, English: 9 to 21). That rise is a sample-size effect; use the classifier diagnostic (section 1) as the better indicator of whether shortcuts got weaker.

## 3. Artefacts found (structure, not vocabulary)
| Artefact | Evidence (v1.0 unless stated) | Effect |
|---|---|---|
| **Observer/third-person wording marks U1** | English U1: 85% third-person/observer ("my father", "he", "she"); U2: 5%; U3-U5: 0%. v1.1: 75% / 5% / 0% | A model can learn "third person = U1". First-person emergencies (e.g. "I am choking") are absent |
| **Class-specific attribute clauses** | Associated-symptom clause only in U4 (14) and INSUFF (12); duration clause only in U3 (8) and U4 (1); onset clauses only in the 4 onset-dependent families (U2/U3) | Generator-induced, label-leaking. Unchanged in v1.1 because they belong to the stated scenario |
| **Negation** | English negation rate: U2 5%, U3 11%, U4 58%, U5 43% (v1.1: U4 42%, U5 28%) | "no fever/no pain" co-occurs with low urgency. Partly semantic, partly authoring habit |
| **Time words** | U4 70% (v1.1 80%), U5 47%, U1 33% | Same direction |
| **Length** | INSUFF/OOS about 8.7 tokens versus 16-18 for clinical classes | Vague/out-of-scope separable by length |
| **Register** | Formal Hindi vocabulary (नियमित, सामान्य, जाँच, सलाह) occurs in U5/administrative texts; colloquial in emergencies | Register predicts the label |
| **Grammatical-gender markers** | Hindi texts with no gendered verb: U5 93%, versus 25-56% elsewhere | Impersonal phrasing for U5 |
| **Specialist topic words** | Single words such as "headache" fully determine NEURO in 5 families | Expected topic cue, but only 3-6 families per class |
| **Label is a function of the concept family** | 82 of 86 families have exactly one urgency (4 onset-dependent have 2-3) | A model that recognises the family reads the label. Family-level splitting is mandatory (done); it measures generalisation only if families are genuinely different |

## 4. Mitigations applied in v1.1 and their measured effect
- Added one authored phrasing per family in all four languages (`extra_variants`, phrasing C) with different structure and register (shorter, reordered, colloquial; English medical terms mixed into Hinglish). Distinct phrasings per family rose from 2 to 3. Observed: U5 negation 43% to 28%, structure-only urgency macro-F1 0.40 to 0.32, English BoW 0.52 to 0.43, observer wording in U1 85% to 75%.
- Removed ambiguous respellings; fixed capitalisation, contradiction and meaning-drift defects.
- **Not fixed:** observer wording, class-specific clauses, specialist topic cues, concept-determines-label. These need a generator redesign, not post-hoc text edits (deleting a clause would change the stated scenario).

## 5. Generator changes needed before any scaling (recommendations, not applied)
1. Assign duration, associated-symptom, onset and context clauses uniformly across urgency classes, independent of label, or drop them.
2. Write first-person and third-person scenarios for **every** urgency class.
3. Balance negation and time-word rates across classes; include U1/U2 texts with negated reassurances and U4/U5 texts without negation.
4. Author each class in matched formal and colloquial registers.
5. Write at least 6-8 phrasings per concept, from different prompts or authors, and measure n-gram overlap between families.
6. Add a **shortcut gate**: a surface-only classifier on unseen families must stay near the permutation control (macro-F1 within about 0.05) before the data are used.
7. Never interpret downstream accuracy without the cue-only baselines in section 1.
