# Gate 4: Language Quality Audit

**No native-speaker review, no clinician review and no external translation or language-evaluation service was used.** The only automated tools available were string/regex checks written for this audit and a multilingual sentence-embedding model (`paraphrase-multilingual-MiniLM-L12-v2`), which is trained on English and Devanagari Hindi and is **not reliable for Romanized Hindi or Hinglish**. Every Hindi, Romanized and Hinglish text was written by an AI model (the authored lexicon plus phrasing C). Nothing here supports a claim of native-speaker quality.

## 1. Linguistic review status (separate from the label review)
Stored per record in `quality.linguistic_review`:
- `flagged`: an automated check raised a flag (v1.0: 203 scenarios; v1.1: 4).
- `automated_checks_only`: no automated flag. **This is not validation**; it means only that the limited checks found nothing.
- `native_speaker_reviewed`: false for every record; `external_language_tool_used`: false.
A record should be moved to a native-speaker status only by a human reviewer using the blank `native_speaker_notes` column in `pilot_v1_1_review_sheet.csv`.

## 2. Automated findings (v1.0)
| Check | Result |
|---|---|
| Meaning anchors across languages (about 25 body-part/symptom terms) | 2 real mismatches (`testicular_pain` phrasing 1: "groin" versus "lower waist/back" in Hindi/Romanized; `open_fracture` phrasing 0: "forearm" versus "wrist"). Both corrected in v1.1. After correction the checks find no mismatch in 1,468 original + 367 new variant sets |
| Ambiguous Romanized spellings | "he" for "hai" in 127 Hinglish and 136 Romanized scenarios, "or" for "aur": both collide with English words. Reverted in v1.1 |
| Hinglish identical/near-identical to Romanized | 3 scenarios (the terse onset-dependent items such as "Mera sir bahut zor se dard kar raha hai") |
| Script mixing (Devanagari in Latin variants, Latin words in Hindi) | 0 |
| Number mismatch across languages | 0 |
| Hindi to English embedding similarity | mean 0.77, 7 of 367 below 0.50 (informational; the pairs were read and are faithful); Romanized 0.11 and Hinglish 0.43 are meaningless for this model and were not used for any decision |
| Mixed grammatical-gender heuristic | Tested and **rejected**: it fired on correct sentences (masculine noun with feminine subject), so it is not used |

## 3. Manual observations from reading every authored phrasing
### Hindi (Devanagari)
- **Register is often too formal for a patient message:** नियमित, सामान्य, स्वास्थ्य जाँच, मुलाक़ात, हानिरहित, मासिक धर्म, अंडकोष, मल. Real patients would often use colloquial or English terms. This is also a label shortcut (formal register in U5).
- **Terms that different speakers read differently:** दौरा is used for both seizure and panic attack/episode; सुस्त (drowsy vs lethargic vs dull); जी मचलना (nausea idiom, regional); बदन टूटना (v1.1) is an idiom for body ache that some readers will not know; पीठ/कमर (upper/lower back, often used interchangeably, hence the testicular_pain drift).
- Inconsistent spellings across texts: सांस/साँस (anusvara vs chandrabindu), सूजन/सुजन, and nukta usage varies (ज़/ज).
- Some sentences are literal translations of English structure ("मैं ठीक महसूस करता हूँ", "सब सामान्य लग रहा है"), which sounds stilted.
- Gender: first-person singular uses masculine forms in many phrasings, feminine only where the concept is female; this is an authoring pattern, not a clinical signal, but it makes the gender of the "patient" a weak cue.
### Romanized Hindi
- No spelling standard: saans/sans/saas, hai/hy, rha/raha/rahaa, aaram/aaraam, bukhaar/bukhar; the variants were generated randomly, so a model sees noise but also sees no realistic typing-error distribution (real errors depend on keyboard and region).
- Rare or formal words in Latin script (gharghraahat, upari, haanirahit, saamanya) are less likely to appear in real messages.
- Possible transliteration errors to check by a speaker: "ji machal raha hai" for nausea, "bahut saari goliyan kha leen", "mal" (stool), "kabz".
### Hinglish
- Code-switching in the authored texts is almost entirely **intra-sentential noun/adjective substitution** (English medical noun inside Hindi grammar). Missing patterns: clause-level switching, English verbs with "karna/hona", conjunctions ("but", "because"), and English-dominant sentences with a Hindi tail. Natural Hinglish is more varied.
- Several Hinglish sentences are the Romanized sentence with 1-2 words swapped, which is "artificial code-switching" (3 near-identical cases; others close).
- Some switches feel unnatural: "Mere do month ke baby", "Heart bahut tez pound kar raha hai", "gush nahi ho raha". Plausible but unverified.
- Hinglish spelling variation is the same random respelling used for Romanized Hindi.
### Meaning-preservation risks across variants
- Phrasings 0/1/C of a family differ in detail (e.g. `fever_stiff_neck` phrasing 1 adds "confused"; `unresponsive` phrasing 1 says "completely unconscious"). All support the same label but are not strictly equivalent scenarios, which matters if "same scenario" consistency is the evaluation target. Within one record, the four language variants were written to match; the cross-record phrasings do not.

## 4. Variation requested in the brief versus what exists
| Requested | Status |
|---|---|
| Different sentence structures | v1.1 adds one new structure per family; still 3 per family |
| Formal and informal Hindi | Mostly formal; v1.1 phrasing C is somewhat more colloquial; no matched pairs |
| Romanized spelling variation | Random respelling over 18 words; unrealistic distribution |
| Natural Hinglish code-switching | Noun-level only |
| English medical terms in colloquial Hindi | Present in Hinglish |
| Short and long complaints | Mixed; INSUFF/OOS are short (a length shortcut) |
| Different word orders | Limited |
| Common spelling mistakes | Random only; no keyboard-error model |
| Abbreviations | Only BP/OPD; no OTC/ER/ENT/etc. |

## 5. What would be needed to claim language quality
1. A native speaker of Hindi (ideally two, from different regions) rating naturalness, meaning equivalence and register for a sampled or complete set, with agreement statistics.
2. Real-world Hinglish/Romanized reference text (consented, non-clinical) to calibrate spelling and code-switching patterns, since this audit had none.
3. A clinician to confirm that terms like "सुस्त", "दौरा" and "ji machal raha hai" carry the intended clinical meaning.
Until then: describe the language data as **AI-authored, automatically checked, not speaker-validated**.
