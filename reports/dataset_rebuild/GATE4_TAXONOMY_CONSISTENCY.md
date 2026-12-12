# Gate 4: Taxonomy and Annotation Consistency

Audit target: frozen `HX-TAX-1.0.0-pilot` (5 urgency levels, 13 specialist categories, 3 flags) applied to the 367 pilot scenarios. **The taxonomy was not changed.** Where I think a definition is flawed, I give evidence and a separate proposal that needs your approval. Nothing here is clinical validation; every borderline item needs a clinician.

## 1. Mechanical consistency (computed on all 367, `gate4_analysis.json: taxonomy_audit`)
| Check | Result |
|---|---|
| Labels re-derived from the stated rule | 0 inconsistencies |
| Uncertain without alternative urgency | 0 |
| Alternative urgency not adjacent to the label | 0 |
| Alternative **less** urgent than the label | **0 (all 62 uncertain records point only upward)** |
| Uncertain records by level | U3 39, U4 15, U5 8, **U1 0, U2 0** |
| Urgency null with a flag (insufficient/out-of-scope) | 32 of 32 |
| `secondary_specialists` populated | **0 of 367** |
| Concept families by base urgency | U1 10, U2 17, U3 16, U4 14, U5 15, onset-dependent 4, none 10 |

## 2. Urgency boundary cases
| Family | Label | Question for a clinician |
|---|---|---|
| overdose_intent (U1) | U1 | The frozen U1 text requires a stated loss of a vital function. "Swallowed many tablets a few minutes ago" states a threat, not a loss; U2 is defensible |
| poison_ingested (U1) | U1 | Same: vomiting and drowsy after pesticide; U1 versus U2 |
| suicidal_plan (U2) | U2 | Plan for tonight but no act yet: U1 versus U2 |
| large_burn (U1), snakebite (U2) | as labelled | Extent/type of harm unstated |
| panic_attacks, deep_cut, fever_high, vomit_diarrhoea (U3) | U3, alt U2 | Depends on facts the text omits |
| heartburn (U4) | U4, alt U3 | Chest-region symptom; text-only cannot exclude a cardiac cause; the frozen rule says absence of a red flag is not evidence of safety, but the label rests on stated benign features |
| low_mood phrasing 1, irregular_periods phrasing 1 (U4) | U4 | Phrasing omits an explicit denial of self-harm / missed period could mean pregnancy |
| Insufficient information (6 vague bases) | no level | "I need to see a doctor" and "I have a problem" could equally be read as a request (U5-like) or as a hidden complaint |
| Out of scope (4 administrative bases) | no level | Clear |

## 3. Specialist ambiguity (21 families have more than one plausible class)
Anaphylaxis-type reaction, poisoning, snakebite, burns, major bleeding/trauma, overdose, unresponsive collapse, choking, syncope with palpitations, fever with rash, right-lower abdominal pain, calf swelling, skin tag, and others (full list in `scripts/hx/gate4_verdicts.py`). The frozen taxonomy has no home for toxicology, envenomation, allergy or trauma/burns. Evidence: GEN_MED receives swelling_breath_allergy, poison_ingested and snakebite alongside "mild body ache" and "health check-up"; GEN_SURG receives heavy_bleed and large_burn alongside "skin tag". **A per-class metric for GEN_MED or GEN_SURG would therefore average very different complaints** and must not be reported as if the class were homogeneous.

## 4. Findings against the frozen definitions (not silently fixed)
| # | Finding | Evidence | Proposed revision (needs approval) |
|---|---|---|---|
| R1 | **Uncertainty is recorded in one direction only** (always toward more urgent) | 62 of 62 uncertain records; 0 for U1/U2 | Allow `alternative_urgency` on either side; populate for overdose_intent, poison_ingested, suicidal_plan, snakebite and the rows in section 2. Researcher-only until a clinician reviews |
| R2 | `secondary_specialists` is defined but unused | 0 of 367 populated, 21 ambiguous families | Populate secondary specialists for the 21 families without changing `primary_specialist`; keeps the 13-class set |
| R3 | No class for toxicology/envenomation/allergy/trauma/burns, which makes GEN_MED/GEN_SURG heterogeneous | Section 3 | Either (a) keep the 13 classes and report GEN_MED/GEN_SURG as catch-alls with sub-tags, or (b) a clinician-approved split. I recommend (a) now, (b) only with clinician input. The principle "emergencies are expressed by urgency, not specialty" argues against an ED class |
| R4 | U1 definition says "present loss or threat of a vital function" in the proposal table but the boundary text asks for an **explicit** loss | overdose/poison/burn are labelled U1 on a threat | Clarify the U1 wording (threat versus loss) before the next annotation round |
| R5 | `INSUFFICIENT_INFO` and `OUT_OF_SCOPE` are separate from the level but the six vague bases blur with U5 requests | Section 2 | Add 2-3 boundary examples to the guideline and get a second annotator's decision |
| R6 | Annotation rationales are templated and do not explain the specialist choice | all records | Store a one-line routing rationale per family (already required by the frozen schema's `rationale`) |

## 5. Inter-annotator evidence
There is none: one annotator (a deterministic rule written by the same author as the lexicon, reviewed by the same AI). Agreement with the rule is by construction. A claim of label reliability needs at least two independent human annotators, a kappa/alpha statistic with intervals, and adjudication of disagreements.

## 6. Conclusion
The labels follow the frozen rule consistently (no violation found). The rule itself has unexplored weak points (R1-R6) that a clinician would need to resolve before the labels could support any clinical statement. v1.1 changes no label, no split and no taxonomy text.
