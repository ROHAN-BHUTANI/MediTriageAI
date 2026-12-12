# Gate 2 Final Decision (researcher-level; not clinical approval)

| Item | Decision | Status |
|---|---|---|
| 5-level urgency U1-U5, text-only | Frozen as `HX-TAX-1.0.0-pilot` | Provisional; clinician review needed |
| Tie rule | Changed: stated-information-only, uncertainty as a separate field with `alternative_urgency`; the "always more urgent" rule is rejected (over-triage, hidden label bias) | Provisional |
| 13 specialist classes | Confirmed by independent re-check; paediatrics is an age attribute; no ED class | Provisional (D1/D2 open) |
| Schema | Frozen `1.0.0-pilot-frozen`; pilot validates with 0 errors | Frozen |
| Generation protocol | Frozen `HX-GEN-1.0.0-pilot` | Frozen |
| Hypothesis | H1 cross-lingual scenario consistency, arms and metrics defined, family-level splits | Not yet tested |
| Novelty | No claim. Gap observation from a quick search only; systematic search pending | Provisional |
| Review statuses | generated / automated-QA-passed / researcher-reviewed / clinician-reviewed / rejected; clinician fields null | In force |

## Sources
Verified from primary documents: S1-S4, S6, S7 (position statement), S8, S9 (context). Secondary only: MTS (S5). **UNVERIFIED:** official CTAS text, official MTS documents and licence, WHO adult triage tool. See SOURCE_REGISTER.md.

## Pilot
367 scenarios, 1,468 variants, 86 families; automated QA passed 367/367; no researcher or clinician review yet.

## Conditions before Gate 4 can pass (pilot quality review)
1. Researcher review of the review sheet (at minimum a sampled set), recording disagreements with the rule.
2. A native-speaker check of Hindi/Hinglish, and a clinician if one becomes available. Without a clinician, all outputs stay "research prototype, not clinically validated".
3. Decide whether to enlarge lexical diversity before scaling (current phrasing diversity is the main weakness).
4. Complete the systematic prior-art search before any novelty wording.

## Not done, by instruction
No scaling, no model training, no use of test/challenge for selection, no commit or push, no files deleted in this phase.

**Stop here for independent review (Gate 4).**
