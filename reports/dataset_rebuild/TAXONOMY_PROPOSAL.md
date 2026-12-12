# Taxonomy (FROZEN for pilot v0.1.0; taxonomy version `HX-TAX-1.0.0-pilot`)

**Research annotation scheme only. Not an operational triage protocol, not equivalent to ESI/MTS/CTAS/ATS/ETAT, and not clinically validated. No clinician has reviewed it.** Level text is original; examples are original fictional wording. Informing ideas are cited from `SOURCE_REGISTER.md` and are not reproduced.

## A. Urgency (U1-U5), from stated text only

### A.1 Level definitions
| Level | Original definition | Clinical concept informing it | Supporting reference (idea only) | Include (original examples) | Exclude | Boundary cases | Uncertainty conditions |
|---|---|---|---|---|---|---|---|
| U1 Immediate | Text states a present loss or threat of a vital function where minutes matter | Immediately life-threatening presentation | S1 category 1; S3 level 1; S8 Red | "not breathing"; "unconscious, not responding"; "bleeding will not stop" | Severe pain or distress words without a stated vital-function loss | U1 vs U2 when consciousness is not stated | None assigned by rule: U1 requires explicit statement |
| U2 Emergent | Stated high-risk presentation (red-flag pattern) in a person who is communicating; serious harm possible if not assessed soon | High-risk situation / imminent threat | S1 category 2; S3 level 2; S4 emergency/priority signs | "sudden weakness one side"; "chest pain going to the arm with sweating"; "worst headache, sudden" | A single non-specific word | U2 vs U3 when the red-flag qualifier (e.g. sudden onset) is unstated | Onset-dependent concepts with onset unstated: label U3, `uncertain=true`, `alternative_urgency=U2` |
| U3 Urgent | Significant or worsening symptoms warranting same-day assessment; no stated immediate danger | Potentially serious, stable | S1 category 3; S8 Yellow | "high fever for three days, not eating"; "pain worsening since yesterday" | Stated life threat (U1/U2) | U3 vs U4 when progression/duration missing | `uncertain=true` with `alternative_urgency` set |
| U4 Less urgent | Bothersome but stable, no warning feature stated; days acceptable | Less urgent | S1 categories 4; S8 Green | "mild cough for a week"; "small cut, bleeding stopped" | Worsening or red-flag wording | U4 vs U5 when chronicity is unstated | as above |
| U5 Non-urgent | Routine, chronic, administrative or minor | Non-urgent | S1 category 5; S8 Green | "medicine refill"; "mild long-standing knee ache" | Any acute change | U4 vs U5 | as above |

Flags (never levels): `insufficient_information` (text too vague to defend any level; urgency null), `uncertain` (two adjacent levels defensible; level retained, alternative recorded), `out_of_scope` (not a health complaint; urgency null).

### A.2 Rules (as implemented in `scripts/hx/generate_pilot.py::assign_label`)
1. Only stated information is used; absent information is never inferred as either safe or dangerous.
2. The most urgent **stated** feature decides the level (an idea consistent with S2, section 6.2; used here as an annotation rule over stated text, not as a clinical protocol).
3. Level and uncertainty are independent fields.
4. All four language variants share one label; the label is fixed before wording.

### A.3 Tie rule re-examined (Gate 2 item 3)
| Option | Over-triage | Label bias | Fit to text-only data | Verdict |
|---|---|---|---|---|
| (a) Always pick the more urgent level on a tie (earlier draft) | Inflates U1-U3; trains a model to over-alert | Systematic upward bias that the "uncertain" flag cannot undo downstream | Poor: pushes missing information toward danger | **Rejected** |
| (b) Always pick the less urgent level | Under-triage | Unsafe bias | Poor | Rejected |
| (c) Assign from stated information only; if a defining qualifier is absent, record `uncertain=true` plus `alternative_urgency` | Neutral | Bias is visible and measurable as a field, not hidden in the label | Good | **Adopted** |
| (d) Use `insufficient_information` | None | Removes scenarios | Only for text too vague to rank at all | Adopted for vague text only |

Deterministic procedure: (1) list stated features; (2) take the concept's base level; (3) if the concept has an onset qualifier (`sudden`) that raises its level, apply the raised level only when onset is stated; (4) if the qualifier is unstated, keep the base level, set `uncertain=true`, `alternative_urgency` = the raised level; (5) if no feature can be ranked, set `insufficient_information=true`, urgency null. Step (4b): a small authored list of boundary concepts (`BORDERLINE` in the generator: deep cut, night wheeze, panic attacks, rising right-lower abdominal pain, episodic palpitations) is always recorded `uncertain=true` with `alternative_urgency=U2`, because the concept text itself leaves the level open. This list is a researcher judgement, not clinician-derived. In the pilot 62 of 367 scenarios are uncertain (U3 39, U4 15, U5 8).

Safety argument: a downstream system should treat `uncertain` and `alternative_urgency` as the safety channel (e.g. abstain or escalate), rather than baking over-triage into the label. This is a research design choice and **needs clinician review** before any clinical use.

## B. Specialist routing (separate axis; independent re-check, Gate 2 item 4)
Method: each category was tested against four criteria: **distinguishable** (a complaint has one dominant organ-system home), **comprehensive** (every pilot complaint maps to one class, with GEN_MED as the catch-all), **granularity** (all are organ-system or population level, no care-setting or diagnosis classes), **routing rationale** (stored per record).
Decisions: paediatrics stays an age attribute (`age_group`, with `secondary_specialists`), since an age class would confound age with organ system (D2). "Emergency medicine" is excluded as a class because it is a care setting, expressed by urgency. The earlier report's 10 classes could not be found; the repository's 13 merge unlike specialties and include an ED class. The set below is a research routing set designed for first-contact routing, not a recognised clinical standard (**D1: needs clinician confirmation**).

| ID | Scope | Include | Exclude (route elsewhere) | Overlaps | Ambiguous cases | Routing rationale |
|---|---|---|---|---|---|---|
| GEN_MED | General medical, no dominant system | fever, fatigue, body ache, weakness | complaints with a dominant system | all | fever + weakness | Default first-contact |
| CARDIO | Heart and circulation | cardiac-type chest pain, palpitations, leg swelling with breathlessness | lung-only causes | RESP | chest pain vs acidity | Cardiac cues dominate |
| RESP | Airway and lungs | cough, wheeze, breathing difficulty | cardiac-cued breathlessness | CARDIO, ENT | breathlessness | Lung cues dominate |
| NEURO | Brain and nerves | headache with deficit, seizure, numbness | mood symptoms | PSYCH | dizziness | Neurological cues |
| GI | Gut and liver, medical | vomiting, diarrhoea, jaundice | acute surgical abdomen | GEN_SURG | abdominal pain | Digestive cues |
| GEN_SURG | Non-orthopaedic surgical | hernia, wounds, lumps, acute abdomen cues | medical gut complaints | GI | right lower abdominal pain | Surgical cues |
| ORTHO | Bones, joints, muscle injury | fracture, joint pain, back pain | neurological deficit | NEURO | back pain | Musculoskeletal cues |
| ENT | Ear, nose, throat | ear pain, sore throat, sinus | eye | RESP | throat swelling | ENT organ cue |
| OPHTH | Eye | red eye, vision change | sudden neurological vision loss | NEURO | sudden vision loss | Eye cue |
| DERM | Skin | rash, itching, hair loss | allergic reaction with airway signs (U1/U2) | GEN_MED | rash with fever | Skin cue |
| OBGYN | Pregnancy, female reproductive | menstrual problems, pregnancy complaints | urinary symptoms | URO_NEPH | abdominal pain in pregnancy | Reproductive cue |
| PSYCH | Mental health | low mood, anxiety, sleeplessness | organic causes | NEURO | "cannot cope" | Mental-health cue |
| URO_NEPH | Urinary tract, kidney, male genital | burning urination, flank pain | female genital | OBGYN | flank pain | Urinary cue |

Pilot class counts (scenarios, 367 total): NEURO 46, GI 33, GEN_SURG 30, GEN_MED 30, RESP 27, ENT 27, ORTHO 24, URO_NEPH 22, PSYCH 21, DERM 21, CARDIO 20, OBGYN 17, OPHTH 17, none (insufficient/out-of-scope) 32. Counts are by design from a limited authored lexicon, not prevalence. Pilot limitation: every record has `age_group = unspecified`, so the paediatric attribute is defined but not exercised.

## C. Freeze statement
Taxonomy `HX-TAX-1.0.0-pilot` is frozen for the pilot: no changes while pilot results are evaluated. Any later change creates a new version and a changelog entry. Status is **provisional (researcher-approved, not clinician-reviewed)**.
