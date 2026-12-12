# GATE 4B — Language Review Protocol (Hindi, Romanized Hindi, Hinglish, English)

Status: protocol and worksheet only. **No native-speaker validation has been performed, and none is claimed.** All Hindi, Romanized Hindi and Hinglish text was authored by Claude (an AI model) and has only passed automated checks.

## 1. Artefacts
- Worksheet: `data/meditriageai_hx/pilot_v1_2_language_review_worksheet.csv` (built by `scripts/hx/build_language_worksheet.py`): 1,032 rows = 86 families x 3 text kinds (original, phrasing C, style counterfactual) x 4 languages. Origin column says "AI-authored". Native-reviewer columns are intentionally blank; `automated_checks_are_validation` = NO on every row.
- Automated flags found: 2 rows. Terms preserved for human decision: 50 rows (list below).

## 2. Automated checks (machine; NOT linguistic review)
1. Devanagari characters inside Romanized/Hinglish fields; Latin words in the Hindi field.
2. Hinglish identical or near-identical to Romanized Hindi.
3. Empty text; duplicated texts within a family and language.
4. Anchor consistency: key English concept terms against the other language versions (heuristic; had false positives, refined; see Gate 4).
5. Spelling-variant tracking for Romanized text (variants recorded, ambiguous ones such as "he"/"or" removed in v1.1).
Rejected checks: mixed gender-marker heuristic (false positives).

## 3. Human linguistic review checklist (per row)
**Hindi (Devanagari)** meaning equals the English; grammatical gender/number agree with the stated person; register natural for a patient/relative (not textbook-formal, e.g. अंडकोष, मासिक धर्म); standard spelling and matras/nukta; idioms natural (जी मचलना, बदन टूटना); no calques from English.
**Romanized Hindi** one consistent, readable transliteration; ambiguity between words ("he", "or", "hai" vs English words) resolved; same meaning as the Devanagari line; no Devanagari leakage.
**Hinglish** realistic code-switching (English nouns/medical terms inside Hindi grammar), not word-for-word substitution; must differ meaningfully from Romanized Hindi or be explicitly allowed to be close; common patient usage.
**English** grammatical, plain, no added or lost clinical detail versus the other three.
**All languages** same clinical content (symptoms, severity words, duration, onset, context); no added reassurance or alarm; same negations; no age or gender introduced unless in the scenario.

## 4. Reviewer procedure
1. Two native or fluent speakers per language, independent; one adjudicator for disagreements; record reviewer id (pseudonymous), date and qualifications.
2. Fill the Y/N/partial columns and `suggested_revision`; never overwrite the original text; revised text enters a new version with a change log.
3. Report inter-reviewer agreement (percent and Cohen's kappa) and the fraction of rows changed by language.
4. Only after this may a row be marked `linguistic_review.native_speaker_reviewed = true`; the dataset stays "AI-authored, human-reviewed in part" until all rows are done.

## 5. Uncertain translations (preserved, not corrected)
Flagged by term: दौरा / daura (seizure vs panic-attack "attack"); सुस्त / sust (drowsy vs lazy); जी मचलना / ji machal (nausea idiom); बदन / badan (body-ache idiom); ढीला / dheela (floppy infant); अंडकोष / andkosh and मासिक धर्म / maasik dharm (formal register); मुँहासे, मस्सा, घरघराहट (term choice). Texts remain as authored and are routed to reviewers; priority: U1/U2 families and any text whose meaning could change urgency.

## 6. Issue status
| Issue | Status |
|---|---|
| Automated checks defined and run | Resolved (limited) |
| Native-speaker validation | **Unresolved** (not done) |
| Uncertain translations preserved and routed | Resolved (preserved), review unresolved |
| Hinglish distinct from Romanized Hindi | Partially resolved (2 rows flagged) |
| Multilingual encoder validity for Romanized/Hinglish | Unresolved (cached MiniLM unsuitable; encoder selection needed) |
