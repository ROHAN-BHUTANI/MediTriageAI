# Gate 4: Evaluation Split Reliability, Age and Population Coverage

The original split **S1** (family-level, stratified by urgency only; train 216, dev 57, test 47, challenge 47 scenarios; 86 families) is preserved unchanged in v1.1 (`pilot_v1_1_split_info.json`). No challenge example was moved into training, and no challenge label was used for generator tuning or selection. No revised split is created here.

## 1. Is the current test/challenge size sufficient? No.
Independent units are **families**, not scenarios (scenarios within a family share one core and one label).
Families (scenarios) per partition, urgency:
| Class | train | dev | test | challenge |
|---|---|---|---|---|
| U1 | 6 (24) | 2 (8) | **1 (4)** | **1 (4)** |
| U2 | 12 (44) | 3 (12) | 3 (10) | 3 (10) |
| U3 | 13 (57) | 3 (13) | 2 (9) | 2 (9) |
| U4 | 8 (41) | 2 (10) | 2 (10) | 2 (10) |
| U5 | 9 (36) | 2 (8) | 2 (8) | 2 (8) |
| Insufficient | 3 (12) | 1 (4) | 1 (4) | 1 (4) |
| Out of scope | 1 (2) | 1 (2) | 1 (2) | 1 (2) |

95% Wilson interval half-width for a class recall of 0.8, by number of independent families: 1: 0.43, 2: 0.38, 5: 0.29, 10: 0.23, 20: 0.17, 30: 0.14, 50: 0.11, 100: 0.08. With 1-3 families per class, **any per-class result is close to uninformative** (U1: one family; out-of-scope: one family per split).

## 2. The specialist split is broken for evaluation
Split stratification used urgency only. Specialist classes with **zero** families in a partition: test: RESP, CARDIO, GEN_SURG, ORTHO, OPHTH, PSYCH, URO_NEPH (7 of 13); challenge: RESP, CARDIO, ORTHO, OPHTH, OBGYN, GEN_MED (6); dev: RESP, CARDIO, GI, OBGYN, URO_NEPH (5). RESP and CARDIO appear **only in train** (6 and 5 families), so they cannot be evaluated on held-out families at all. Several classes have 1 family in test. Macro-F1 over specialist classes on test would be computed from classes it cannot test.

## 3. Recommendations
1. **Minimum independent families.** Target 30 families per urgency class in each of test and challenge (about +-0.14 recall interval); accept 20 (+-0.17) as the floor; dev at least 10 per class; training at least 100 per class. That is about 150-200 families each for test and challenge, 50+ dev, 500+ train, versus 86 total today. Scaling is out of scope for this gate and needs your approval.
2. **Joint stratification** by urgency x specialist, with every specialist present in every evaluation partition (at least 10 families per specialist class in test where the class exists; classes that cannot reach this must be reported as untestable rather than averaged in).
3. **Family-level splitting** stays. Also split by *author/prompt batch* once there is more than one, so that stylistic fingerprints do not cross partitions.
4. **A separate development set** (exists: dev) used for all prompt, lexicon, loss-weight and threshold decisions; never test or challenge.
5. **A genuinely untouched challenge set.** The current test and challenge partitions were inspected in full during Gate 4 (and the dataset was developed with their texts visible), so treat both as **development-level**. Author a new challenge set after the model, features and decision thresholds are frozen; keep it unseen by the authors of the models, ideally written by someone who has not seen the training families; evaluate once.
6. **Independence of families.** The 86 families come from one author's concept list, with 2-3 phrasings each. Adjacent families (e.g. five headache families, two cough families) are semantically close, so "unseen family" does not mean "unseen concept". Report nearest-neighbour similarity between each test family and the training families.
7. **Report intervals** (cluster bootstrap over families, never over variants) and refuse per-class claims where families < 10.
8. If a revised split is needed later, version it as **S2**, store the family-to-split map, and keep S1 for reproducibility.

## 4. Age and population coverage
Current state (v1.0): all 367 records `unspecified`. v1.1 sets age only from explicit text: **6 records (4 infant, 2 child; 2 families)**; the other 361 remain unspecified, and even the unspecified texts are adult-sounding first-person complaints or relatives (father, mother, wife, brother).
- **Adult:** implicit in most records but never stated; no adult age distribution.
- **Older adult:** none stated. Several concepts change meaning with age (chest pain, falls, confusion, low mood), so absence is a real coverage gap.
- **Paediatric:** 2 families carry an explicit age (poison ingestion by a child, infant fever with poor feeding); other texts mention a daughter or son without an age. Far too few for any paediatric evaluation.
Assessment: the pilot does **not** support any statement about age groups. Age should be introduced only as a **scenario attribute** (`age_group`: infant/child/adolescent/adult/older adult) with the specialist taxonomy unchanged, and only with clinician input on which scenarios are age-sensitive (the urgency rule would have to say what an age statement does to a level; I did not add any such assumption). The benefit of adding it now is low; the risk is silently inventing age-specific clinical rules. Recommendation: defer until the generator redesign and a clinician advisor exist.

## 5. Limitations of the existing pilot (for the dataset card)
Single author; about 86 families; 3 phrasings per family; test/challenge too small and now seen; specialist split uninformative; no age coverage; AI-authored Hindi/Romanized/Hinglish; no inter-annotator agreement; no clinician review.
