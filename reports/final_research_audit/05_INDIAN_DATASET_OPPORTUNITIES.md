> **Update (same day):** see `04b_DISCOVERY_GAP_FILL.md`, which resolves Yale (hosted at GitHub yaleemmlc/admissionprediction and Zenodo 10.5281/zenodo.1308993; local copy matches the 560,486-row processed file; complaint = top-200 categories, no license stated) and verifies NHAMCS (IMMEDR 1-5 with 23% unknown in 2022; RFV codes; vitals; no license). It also covers sources not searched here (MyGov, ICMR, ABDM, state portals, UCI, Dryad, Dataverse), with only search-level coverage for some. No new Indian patient-level ED triage data were found.

# 05 Indian Dataset Opportunities

Access date: 2026-12-10. Labels: VERIFIED / REPORTED / UNKNOWN as in file 04.

## Bottom line
No publicly downloadable Indian patient-level ED triage dataset (triage label + chief complaint + vitals) was found. This is a negative result from a bounded search, not proof of absence. Coverage after Round 2: MyGov, ICMR, MoHFW, Mendeley and Figshare were searched through domain-restricted web search only (REPORTED level); data.gov.in, Kaggle, Hugging Face, PhysioNet, Zenodo, Dataverse and Google Dataset Search were searched on-site (first results only); NHA/ABDM and state portals only by web search; see `04b` and `04c` for logs and blocked pages (data.gov.in Suggest-Dataset form needs an image CAPTCHA and was not used). The only real Indian patient-level public dataset found is TITCO-I, which is trauma, admitted-only.

## Every Indian source checked

| Source | What it actually contains | Verdict |
|---|---|---|
| TITCO-I https://github.com/titco/titco-I (VERIFIED) | 16,000 admitted/died trauma patients, 4 urban public hospitals (AIIMS Delhi JPNATC, KEM, LTMGH, SSKM), 2013-2015, 193 columns, CC BY 4.0 + POLICY. Chief complaint and triage vitals not confirmed on page; codebook not read. | Best public Indian patient-level source; not ED triage; usable only as auxiliary. |
| TITCO POLICY (VERIFIED) | Free for researchers; no re-identification; per-hospital outcome analyses need that hospital's permission; IRB clearance before publication; annual report to consortium. | Legal academic use plausible, with obligations. |
| AIIMS Triage Protocol studies (REPORTED, PMC9639733; JETS 2025 doi 10.4103/jets.jets_127_24, 1,225 patients) | Published cohorts with chief complaints and 24h/72h outcomes; ATP is 3-tier colour (red/yellow/green). No public data. | Author-collaboration route. Best clinical match for chief complaint + urgency. |
| TTRIS, BMJ Open 2023 (REPORTED, PMC10173999) | 4,135 trauma patients triaged green, Mumbai secondary hospital; no deposit found. | Collaboration route; trauma-only. |
| KIMS peri-urban ED study, Kolkata ED vitals table (REPORTED, PMC4988108; PMC10940474 table) | Aggregate tables; 297 participants in Kolkata. | Aggregate only. Not data. |
| data.gov.in, AIKosh OPD datasets (REPORTED) | Aggregate HMIS OPD attendance, state-wise visit counts. | Aggregate; Not suitable. |
| NITI Aayog emergency care assessment (REPORTED) | Facility survey, one-day ED observation. | Background (Tier 4). |
| IEEE DataPort ICU vitals India (REPORTED) | 4,878 ICU vital records, 404 patients, govt hospital; subscription. | ICU, not ED; Not suitable. |
| NHA/ABDM, MoHFW, ICMR | Not found / not searched in depth. | UNKNOWN. |

## Best three Indian opportunities (ranked)
1. **AIIMS New Delhi ED (ATP validation cohorts, JETS 2025 chief-complaint cohort).** Real ED, chief complaint, vitals, outcomes; needs authors' data-sharing and IRB. Labels are ATP three-tier, so harmonization to Low/Medium/High/Critical requires mapping and loses a level; Critical must come from outcome or red-with-ICU criteria.
2. **TITCO-I (available now).** Use with trauma caveats: derive severity/outcome-based pseudo-urgency only as secondary analysis; confirm codebook has vitals. Not valid as triage external validation.
3. **Partner Indian hospital prospective or retrospective collection** (e.g., Graphic Era-affiliated or Uttarakhand hospital ED) under IRB; or authors of Indian ESI validation studies (Indian Journal of Emergency Medicine ESI study, REPORTED).

## Hindi / Hinglish verdict
No credible Hindi/Hinglish ED triage dataset with real patients exists publicly, as far as found. Real-world Indian-language triage-like text: Script Gap (five Indian languages + Nepali, maternal health queries; labels Emergency/Non-emergency/Insufficient; release not stated) is the only real-world item, UNKNOWN availability. Synthetic or non-triage items: HF Multilingual_medical_symptom_triage (synthetic, rule-based labels, Maharashtra regions, license unstated), Chhaaya (synthetic, intent labels, subscription), MedSumm (3,015 code-mixed queries, summarization), AIKosh hip-condition text (not triage). Realistic use: synthetic/translated test sets for robustness, clearly labelled as such, never as clinical validation.

## Realistic routes
1. Data request to authors of AIIMS/TTRIS cohorts (with IRB and DUA).
2. Direct collaboration with one Indian hospital ED; start with a de-identified extract of 6 vitals, complaint text, triage category, disposition.
3. Use TITCO-I for physiology distribution shift analysis only.
4. Translate a held-out MC-MED/MIMIC subset into Hindi/Hinglish for a robustness test (synthetic; label as such).

## Assumptions that could be wrong
Not every portal was searched; Kaggle pages could not be read; PMC pages blocked fetch, so study details are from snippets.

## Round 2 reconciliation (2026-12-10; details `04c_EXTENDED_SEARCH_ROUND2.md`, corrections in `04_DATASET_DISCOVERY_CATALOG.md`)
Confirmed unchanged:
- No verified public Indian all-comer ED triage dataset (triage label + complaint + vitals) was identified.
- TITCO-I is an admitted-trauma cohort (16,000 patients), not an all-comer ED triage dataset; its triage label and complaint fields remain unconfirmed.
- No verified genuine Hindi/Hinglish **patient-level** triage dataset was identified. Every Hindi/Hinglish hit is synthetic, translated, QA/MCQ, or of unstated provenance: HiMed (license conflict Apache-2.0 vs CC BY-NC-SA, real/synthetic UNRESOLVED), Tulsiandhare sets (synthetic, HF and Kaggle), Kaggle india_medical_triage_safety (LLM-style prompt-completion pairs), Zenodo 14599295 (translated), oss-codes Indic sets (undocumented), MedAidDialog and IndicMedDialog (synthetic; no release link seen).
New, non-Indian, relevant as analogues only (neither can validate an Indian or Hindi model):
- Kermanshah HAI (Iran, Zenodo 21777046): 119,743 records with triage level 1-5, vitals and free-text complaints; non-English (likely Persian, unverified), CC BY-NC 4.0. Its target is hospital-acquired infection, not urgency; triage-scale definition unverified. Useful at most as a non-English-text transfer probe if the triage definition checks out.
- Isfahan ED (Iran, 143,582 stays per snippets): repository, access, license and schema unverified.
Indian access routes (unchanged ranking): (1) AIIMS New Delhi triage-protocol / chief-complaint cohorts via authors + IRB/DUA; (2) a partner Indian hospital ED under IRB; (3) TITCO-I for auxiliary physiology analysis only (policy: per-hospital outcome analyses need that hospital's permission; IRB clearance before publication). ICMR's repository is query-based/air-gapped with no ED data found; the data.gov.in suggestion form is low-yield (aggregate data at best).
Correction history: see `04_DATASET_DISCOVERY_CATALOG.md` (C1-C10).
