# GATE 4B — Age and Population Coverage Plan

Status: plan only. No age-dependent labels, symptoms or paediatric clinical guidance were created. No clinician has reviewed this plan.

## 1. Current state (evidence)
Only 6 of 367 records state an age (4 infant, 2 child), from 2 families (`infant_not_feeding_fever`, `poison_ingested`). Adults and older adults are not represented as explicit attributes; "age_group" is `unspecified` for 361 records, filled only when stated in the text (tested: `age_basis = explicit_in_text`).

## 2. Principles
1. Age is an **attribute** (`age_group`), not a class; paediatrics is not a specialist label in the frozen taxonomy.
2. Do not invent age-dependent symptoms or urgency rules. The urgency label for a concept is unchanged by adding an age band unless an approved source or a clinician states otherwise.
3. Do not write paediatric (or geriatric) clinical guidance.
4. Age enters text only when stated by the scenario; the generator never infers age from wording.

## 3. Strategy
1. **Bands**: adult (18–64), older adult (65+), child (1–17), infant (<1), plus `unspecified`. Bands are a coverage descriptor, not clinical cut-offs, and are to be confirmed by a clinician.
2. **Coverage target for the v2 plan**: for each urgency class, at least 10% of families with an explicit age band across adult, older adult and child; report counts per band x class; keep `unspecified` majority realistic.
3. **Age-matched counterfactual probes**: take an existing family, add only a stated age ("my 70-year-old father ...", "my 5-year-old daughter ..."), **keep the label unchanged**, and use the pair to test whether a model's prediction is invariant to age words. A prediction change is reported as sensitivity, not as an error or a clinical finding.
4. **Concepts that are plausibly age-sensitive** (e.g. fever in infants, poisoning) are not expanded by the model author. A clinician decides whether such concepts need age-conditioned labels; until then they stay as single-label families and are listed as "age-sensitive, clinician decision pending". Currently known: infant_not_feeding_fever, poison_ingested.
5. **Source support**: age-specific rules may be added only from verified sources in the register (CTAS/MTS official text remains UNVERIFIED). No such rule is added now.
6. **Evaluation**: report performance per age band with counts and CIs; bands with fewer than 10 independent families are descriptive only.
7. **Risk controls**: age-attribute leakage test (does age word predict urgency? Cramér's V must be near 0 across classes); no age-based label rule in code.

## 4. Issue status
| Issue | Status |
|---|---|
| Age as an attribute, not a class | Resolved (design) |
| No invented age rules / paediatric guidance | Resolved (honoured) |
| Adult/older adult/paediatric coverage | **Unresolved** (6/367 stated; plan only) |
| Age-sensitive concepts reviewed by a clinician | Unresolved |
| Age-matched counterfactual probes | Planned, not built |

## 5. Remaining risks
Older-adult and child presentations differ clinically in ways this project cannot assert; adding age words without clinician input could silently shift label meaning; small counts per band.
