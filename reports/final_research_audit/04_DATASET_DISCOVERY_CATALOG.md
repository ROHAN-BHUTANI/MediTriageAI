> **Update (same day):** see `04b_DISCOVERY_GAP_FILL.md`, which resolves Yale (hosted at GitHub yaleemmlc/admissionprediction and Zenodo 10.5281/zenodo.1308993; local copy matches the 560,486-row processed file; complaint = top-200 categories, no license stated) and verifies NHAMCS (IMMEDR 1-5 with 23% unknown in 2022; RFV codes; vitals; no license). It also covers sources not searched here (MyGov, ICMR, ABDM, state portals, UCI, Dryad, Dataverse), with only search-level coverage for some. No new Indian patient-level ED triage data were found.

# 04 Dataset Discovery Catalog (MediTriageAI)

Access date for every external claim: 2026-12-10. Read-only web research; nothing was downloaded, no accounts created, no access requested.

Evidence labels: **VERIFIED** = read on the official page/doc in this session (via WebFetch); **REPORTED** = secondary source or search snippet only; **UNKNOWN** = could not determine.

Tiers: 1 = direct triage training/external validation; 2 = multilingual clinical NLP / complaint text; 3 = vitals/structured prediction; 4 = background; NS = not suitable.

Important caveat: WebFetch summaries are produced by a small model over the fetched page. Items marked VERIFIED mean the official page was fetched and the fact stated there; exact numbers should still be re-read by the user before citing.

## Summary table

| # | Candidate | Origin | Patient-level? | Triage label | Access | Tier |
|---|---|---|---|---|---|---|
| 1 | MC-MED v1.0.1 | Stanford, USA | yes | ESI 1-5 | PhysioNet credentialed (user already has) | 1 (training) |
| 2 | MIMIC-IV-ED v2.2 | BIDMC, USA | yes | ESI 1-5 (acuity) | PhysioNet credentialed (user already has) | 1 (external val.) |
| 3 | Yale ED triage ("Y-MED"/Hong 2018) | Yale New Haven, USA | yes (REPORTED) | ESI | UNKNOWN host; user already holds a copy (per repo status: data/external_yale/) | 1 |
| 4 | TITCO-I trauma dataset | AIIMS Delhi, KEM, LTMGH Mumbai, SSKM Kolkata, India | yes | Not a triage label (admitted trauma; outcomes) | free GitHub download, policy conditions | 3/4 for India |
| 5 | NHAMCS ED public-use (to 2022) | CDC NCHS, USA | yes (survey microdata) | Triage/immediacy variable UNKNOWN (not confirmed) | public | 3 |
| 6 | MIETIC (official URL https://physionet.org/content/mietic/1.0.0/; the earlier `/triage-instruction-corpus/` address is a 404, see correction history) | PhysioNet (derived from MIMIC-IV-ED) | LLM-rewritten cases | ESI 1-5 | PhysioNet credentialed | 2/4 |
| 7 | eICU-CRD | Philips/MIT, USA | yes, ICU | none (ICU) | PhysioNet credentialed | NS (ICU) |
| 8 | Kaggle KTAS ("Emergency service triage application", uploader copy) | Korea, 2 EDs (Moon et al. 2019) | yes; 1,267 records, 24 variables (Round-2 agent read the Kaggle page; see 04c N8) | KTAS 1-5 | Kaggle account needed to download; license "Other (specified in description)"; this is an uploader re-share, original dataset identity and redistribution rights NOT verified | 1/3 (small) |
| 9 | Tulsiandhare/Multilingual_medical_symptom_triage (HF) | Individual uploader | SYNTHETIC | urgency Low/Med/High (rule-based) | open on HF | 2 (weak) |
| 10 | Chhaaya trilingual patient message (IEEE DataPort) | synthetic | SYNTHETIC | intent, not triage | IEEE DataPort subscription | NS/2 |
| 11 | AIKosh Multilingual Healthcare Text (Hi/En/Pa) | BHASHINI/DOST | unclear, page says no real patient records | no | CC0, free | NS (hip conditions) |
| 12 | MedSumm (IIT Patna code-mixed Hi-En queries) | IIT Patna | consumer queries | no | UNKNOWN | 2 |
| 13 | HF "rural_india_triage_protocols" | individual uploader | not patient-level | n/a | open | NS |
| 14 | ER-REASON (UCSF; arXiv 2505.22919; PhysioNet v1.1.0 https://physionet.org/content/er-reason/) | USA | 3,437 patients / 3,984 encounters (Round-2 agent read PhysioNet page) | ESI `acuitylevel` | PhysioNet credentialed + contributor review | 1/4 (restricted, small) |
| 15 | Script Gap data (Indian-language WhatsApp maternal queries) | arXiv 2512.10780 | queries | Emergency / non-emergency / insufficient | release not stated | 2 (not released?) |
| 16 | Korean NEDIS | Korea NEDIS | REPORTED in literature | KTAS | restricted national data, UNKNOWN | 4 |
| 17 | AIIMS Triage Protocol / JETS chief-complaint studies | AIIMS New Delhi | published cohorts, no public data found | ATP red/yellow/green | author request only | route, not dataset |

Credible candidates listed: 17 entries, of which 15 are credible datasets or data routes (rows 13 and 16 weak). Genuinely usable for ED triage training or validation: see section "Counts" at end.

---

## Detailed records

Field order: name; provider; country/setting; doc URL; download URL; size; patient-level vs aggregate; chief complaints; vitals; triage labels; triage system; specialist/department; outcomes; languages; Hindi/Hinglish; format; license; credentialing/ethics; genuinely downloadable; usefulness.

### 1. MC-MED v1.0.1  (Tier 1, training source)
- Provider: Stanford Health Care ED. Country: USA, single center, monitored ED beds, Sep 2020 to Sep 2022 (VERIFIED).
- Doc URL: https://physionet.org/content/mc-med/1.0.1/ (accessed 2026-12-10). Download: via PhysioNet after approval (not fetched).
- Size: 118,385 adult ED visits, 70,545 patients (VERIFIED). Disk size not stated on page.
- Patient-level: yes. Chief complaint: yes, free-text `CC` at triage. Vitals: triage temp, HR, RR, SpO2, SBP, DBP in `visits`; minute-level `numerics` (VERIFIED).
- Triage label: `Triage_acuity` ESI: 1: 1,066; 2: 27,880; 3: 77,259; 4: 10,973; 5: 680; unknown 527 (VERIFIED).
- Specialist/department: not stated on page for a department label (UNKNOWN). Outcomes: tables for orders, labs, rads, pmh, meds exist (VERIFIED); disposition fields in `visits` UNKNOWN from this page.
- Language: English. Hindi: no. Format: CSV, WFDB waveforms. Splits: predefined patient-level random and chronological 80/10/10 (VERIFIED).
- License: PhysioNet Credentialed Health Data License 1.5.0 + DUA; CITI "Data or Specimens Only Research" required (VERIFIED).
- Downloadable: only credentialed. Usefulness: primary training set; domain gap to India.

### 2. MIMIC-IV-ED v2.2  (Tier 1, external validation)
- Provider: MIT LCP / BIDMC, USA. Doc: https://physionet.org/content/mimic-iv-ed/2.2/ and https://physionet.org/content/mimic-iv-ed/ (2026-12-10).
- Size: ~425,000 ED stays 2011-2019; v2.2 removed 22,625 stay_ids from edstays (VERIFIED). Disk size UNKNOWN.
- Triage table fields: temperature, heartrate, resprate, o2sat, sbp, dbp, pain, acuity, chiefcomplaint (VERIFIED). Acuity 1 highest severity to 5 lowest (VERIFIED). Triage system named ESI in common usage (REPORTED; not stated in the fetched text).
- License/access: PhysioNet Credentialed Health Data License 1.5.0, DUA, CITI (VERIFIED). Published 2023-01-05 (VERIFIED).
- Language English only. Usefulness: already used as external test; remains sealed-test candidate. Same country as training, so not a geographic shift.

### 3. Yale ED triage dataset (Hong, Haimovich, Taylor 2018; "Y-MED")  (Tier 1)
- Paper: https://pmc.ncbi.nlm.nih.gov/articles/PMC6054406 (Hong et al., PLOS ONE 2018; REPORTED via search snippet). Three EDs, one Epic system, ESI, IRB 2000021295 (REPORTED).
- "Y-MED" described in ARTEMIS paper https://arxiv.org/pdf/2309.08865 as de-identified, publicly accessible, Mar 2014 to Jul 2017, with age, vitals, chief complaints, history, ESI acuity; ~0.1% level 1 and 44% level 3 (REPORTED).
- Official host, license, size: UNKNOWN (not confirmed in this session). The user's repository already contains data/external_yale/ (git status), so a copy was obtained earlier; its provenance should be recorded from the earlier work. I did not verify a Kaggle page exists.
- Caveat: Yale thesis on 1.8M chief complaints is embargoed and is a different dataset (REPORTED https://elischolar.library.yale.edu/ymtdl/3910).

### 4. TITCO-I  (India, Tier 3/4 for this project)
- Provider: Trauma Triage in India / TITCO consortium. Hospitals: JPNATC (AIIMS Delhi), KEM Mumbai, LTMGH Mumbai, IPGME&R/SSKM Kolkata (VERIFIED).
- Doc/download: https://github.com/titco/titco-I (VERIFIED); files `titco-I-full-dataset-v1.csv`, `titco-I-limited-dataset-v1.csv` (1,000-row sample), codebook PDF/CSV (VERIFIED).
- Size: 16,000 patients, 193 columns; enrolled Jul 2013 to Dec 2015 (VERIFIED). Patient-level, de-identified, dates shifted, age >89 grouped (VERIFIED).
- Population: admitted or died-before-admission trauma patients, all ages; isolated limb injuries and DOA excluded (VERIFIED). This is not all ED attendances.
- Chief complaint: the page does not list it; trauma mechanism/injury fields exist (VERIFIED); triage vitals presence UNKNOWN until codebook is read. Triage label: UNKNOWN (the GitHub page does not say). Outcomes: yes (mortality/admission context; exact fields UNKNOWN).
- Language: English. Hindi: no. Format: CSV.
- License: CC BY 4.0 plus POLICY (VERIFIED, https://raw.githubusercontent.com/titco/titco-I/master/POLICY.md): free download for researchers; do not re-identify; single-hospital analyses (especially outcomes) need that hospital's permission; IRB clearance before publishing; annual report back; authorship by ICMJE.
- Downloadable now: yes (public GitHub). Usefulness: only Indian patient-level public dataset found, but trauma-only and admitted-only; usable for vitals-to-severity/outcome auxiliary experiments and as Indian physiology reference, not as ED triage external validation.

### 5. NHAMCS ED public-use files  (Tier 3)
- Provider: CDC NCHS. Doc: https://www.cdc.gov/nchs/nhamcs/documentation/index.html (VERIFIED page exists). 2022 is the final NHAMCS data collection; files 1992-2022 public (VERIFIED). Formats: ASCII, SAS, Stata (VERIFIED). Successor NHCS ED file exists (REPORTED).
- Survey sample (weighted visit-level records), so patient-level microdata of sampled visits, but a national survey design. Triage level ("immediacy") and reason-for-visit coded variables are known from my background knowledge but were NOT confirmed in this session: UNKNOWN. Chief complaint is coded reason-for-visit, not free text (UNKNOWN here).
- License/terms: not stated on the page (UNKNOWN); restricted file via NCHS RDC. Downloadable: yes (public). Usefulness: coarse; useful as US population prior, not for text modelling.

### 6. MIETIC
- https://physionet.org/content/mietic/ (VERIFIED). 9,629 instruction-response records; GPT-4o-rewritten MIMIC-IV-ED cases with ESI decisions; 50 expert-validated samples; credentialed; derived from MIMIC-IV so leakage with MIMIC external test is certain. Class balance designed, not natural. Tier 4 / do not use as test.

### 7. eICU-CRD v2.0
- https://physionet.org/content/eicu-crd/ (REPORTED snippet). >200,000 ICU admissions, 2014-2015, credentialed (REPORTED). ICU, no ED triage label. Not suitable. Demo 130.6 MB open (REPORTED).

### 8. Kaggle KTAS dataset ("Emergency service triage application")
- Kaggle page could not be read (title only). Underlying study: Moon et al., PLOS ONE 2019 https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6730846/ ; two Korean EDs, Oct 2016 to Sep 2017; KTAS five-level, derived from CTAS (REPORTED). The 1,267-record figure was my search term, not confirmed as the dataset size. License UNKNOWN. Language of chief complaint field UNKNOWN. Tier 1/3 for a small structured cross-system check only.

### 9. HF Multilingual_medical_symptom_triage
- https://huggingface.co/datasets/Tulsiandhare/Multilingual_medical_symptom_triage (VERIFIED page). Synthetic, "not from real hospital records"; rule-based labels not clinician verified; 13,923 viewer rows vs 9,064 in description (inconsistent); license not stated; urgency Low/Medium/High; Hindi/English/Hinglish plus other Indian scripts, language field unreliable; 10 Maharashtra districts as region. Not clinical ground truth. Tier 2 for exploring code-mixed text robustness only; do not report as ED validation.

### 10. Chhaaya (IEEE DataPort)
- https://ieee-dataport.org/documents/chhaaya-trilingual-patient-message-dataset-hindi-english-hinglish (VERIFIED). Synthetic, ~887 KB, 1,020 intent messages, CC BY 4.0, but requires IEEE DataPort subscription. Intent labels not triage. Not suitable for triage; small Hinglish eval resource only.

### 11. AIKosh Multilingual Healthcare Text (Hi/En/Pa)
- https://aikosh.indiaai.gov.in/home/datasets/details/multilingual_healthcare_text_dataset_hindi_english_punjabi.html (VERIFIED). 4.39 MB, CC0, hip conditions (avascular necrosis, bone marrow edema); page contradicts itself on whether records are real; provenance incomplete. Not suitable for triage.

### 12. MedSumm
- https://arxiv.org/pdf/2401.01596 (REPORTED). 3,015 code-mixed Hindi-English medical queries with English summaries, multimodal; release terms UNKNOWN. Tier 2 weak (summarization task).

### 13. HF rural_india_triage_protocols
- https://huggingface.co/datasets/Saurabhkumarozp61/rural_india_triage_protocols (REPORTED snippet; described as protocols/scenarios). Not patient-level. Not read in detail.

### 14-16. ER-Reason, Script Gap, NEDIS
- ER-Reason https://arxiv.org/pdf/2505.22919 (REPORTED, benchmark for LLM reasoning, US).
- Script Gap https://arxiv.org/abs/2512.10780 (VERIFIED abstract): real-world user-generated health queries in five Indian languages and Nepali; dataset source and release not stated on the abstract page. Labels from a snippet: Emergency/Non-emergency/Insufficient (REPORTED). Closest real Indian-language triage-like text, but release UNKNOWN; contacting authors is the route.
- NEDIS: only appears in literature (REPORTED https://arxiv.org/pdf/2604.00215); access terms UNKNOWN.

### 17. AIIMS Triage Protocol (ATP) literature
- AIIMS New Delhi ED uses a three-tier colour protocol since 2010; adopted/modified at AIIMS Bhubaneswar, CMC Vellore, GTB Delhi (REPORTED snippet). Validation cohort PMC9639733 (REPORTED; page blocked to fetch). JETS 2025 study of 1,225 patients, chief complaints vs 72-h mortality/ICU admission, doi 10.4103/jets.jets_127_24 (REPORTED). TTRIS trauma triage BMJ Open 2023, 4,135 patients, PMC10173999 (REPORTED). No public data deposit found for any of these.

---

## Searched but nothing found log

| Search / site | Result |
|---|---|
| WebSearch "India emergency department triage dataset publicly available patient-level" | Only TITCO-I, summary-statistics papers (https://pmc.ncbi.nlm.nih.gov/articles/PMC4988108, PMC9639733), HF scenarios. No ED triage dataset. |
| data.gov.in / AIKosh OPD queries | Aggregate HMIS OPD counts (https://data.gov.in/catalog/annual-record-patient-opd-and-ipd-nih, https://aikosh.indiaai.gov.in/home/datasets/details/opd_attendance_all_quarter_2_2012.html), hospital PDF reports; no patient-level. (REPORTED snippets) |
| NITI Aayog emergency care assessment | https://niti.gov.in/sites/default/files/2023-03/A%20COUNTRY%20LEVEL%20ASSESSMENT%20OF%20CURRENT%20STATUS%20OF%20EMERGENCY%20AND%20INJURY%20CARE%20AT%20SECONDARY%20AND%20TERTIARY%20LEVEL%20CENTRES%20IN%20INDIA.pdf : assessment study with one-day ED observation, not a dataset (REPORTED). |
| Zenodo / Figshare / Mendeley India ED triage | Nothing surfaced. IEEE DataPort ICU vitals (404 patients, govt hospital India, https://ieee-dataport.org/documents/multivariate-icu-vital-signs-dataset) is ICU, subscription-gated (REPORTED). |
| Indian ED ML triage with open data | None found; no "data available on request" statement seen. |
| MyGov, MoHFW, NHA/ABDM, ICMR registries | Not found directly. Not specifically searched beyond data.gov.in queries: MARKED NOT EXHAUSTIVELY CHECKED. |
| Kaggle searches | Kaggle pages not readable via fetch (title only). Kaggle Yale/KTAS/triage-hospital sets UNVERIFIED. |
| UCI, Dryad, Harvard Dataverse, Google Cloud public datasets | Not searched individually in this session: UNKNOWN. |
| Hindi medical NLP: IndicMed, medical QA | Not specifically verified; MedMCQA is exam data (not patient data). |

---

## Counts (reconciled after Round 2; supersedes the earlier counts)
Evidence grading: **V** = read on the primary page by the primary author of this file or by the Round-2 agent (agent reads were not independently re-checked by me); **R** = snippet/secondary; **U** = unknown.
- Real-patient ED/hospital datasets with some triage information: MC-MED (V), MIMIC-IV-ED (V), Yale (V host; no explicit license), NHAMCS (V; coded complaints), KTAS Kaggle copy (V page; provenance unverified), Kermanshah HAI (V page; Iran; outcome is infection, not urgency), Isfahan ED (R only), ER-REASON (V page; credentialed, small), TITCO-I (V; trauma admissions, no triage label confirmed).
- Suitable for **urgency prediction** (training or external validation), by evidence: MC-MED and MIMIC-IV-ED (already used); Yale (structured; complaint is top-200 categories); NHAMCS (coarse, 23% unknown triage level); small/limited or unverified: KTAS Kaggle copy (1,267), Kermanshah HAI (triage 1-5 + vitals + free text, scale definition unverified, non-commercial license), ER-REASON (restricted). Isfahan: not assessable until the primary source is read.
- Suitable only for NLP or supporting work: MIETIC, TriageSim, MIMIC-IV-Ext CDS (referral; LLM-generated labels), EDEN-RICAPPS (taxonomy), HiMed, other Hindi/Hinglish sets (synthetic, translated or QA), GED3C, MDS-ED (no triage label), Danish ED set (no vitals/complaints).
- Indian patient-level and downloadable: 1 (TITCO-I), not an all-comer ED triage dataset. No verified Indian all-comer ED triage dataset and no verified genuine Hindi/Hinglish patient-level triage dataset.

## Correction history (documentation reconciliation, 2026-12-10)
Source of corrections: Round-2 search record `04c_EXTENDED_SEARCH_ROUND2.md` (agent-reported; primary pages named there). "Independently re-verified by me" is stated where true; otherwise treat as agent-read.
| # | Earlier statement | Corrected | Primary source | Status |
|---|---|---|---|---|
| C1 | TriageSim "22,238 dialogues / 3,428 visits" (04b) | Generated total 31,761 dialogues across 4,883 visits; credentialed release is 22,238 dialogues / 3,428 visits (train+dev); 9,523 dialogues / 1,455 visits private test. All dialogues are LLM-**simulated** nurse-patient conversations grounded in real MIMIC-IV-ED visits (source visits sampled 1,000 per ESI level, so not natural prevalence); they are not real clinical encounters or an independent hospital | https://physionet.org/content/mimic-iv-ed-ext-triagesim/1.0.0/ | Round-2 agent-read |
| C2 | MIETIC at `/content/triage-instruction-corpus/` | That URL returned 404; official page https://physionet.org/content/mietic/1.0.0/ (9,629 records, credentialed) | https://physionet.org/content/mietic/1.0.0/ | Round-2 agent-read |
| C3 | Kaggle KTAS page unread | Kaggle page read: 1,267 records, 24 variables, license "Other (specified in description)", account needed to download. The Kaggle item is an uploader re-share; original Moon et al. dataset identity, provenance and redistribution rights are **REQUIRES PRIMARY-SOURCE VERIFICATION**; do not treat as authorized public data | https://www.kaggle.com/datasets/ilkeryildiz/emergency-service-triage-application | Round-2 agent-read |
| C4 | Yale: "no Kaggle copy found" (04b) | A Kaggle copy (uploader Ma'alona Mafaufau, `5v_cleandf.rdata`, license "Unknown"), a Hugging Face copy and a PLOS Figshare record exist. The authoritative sources remain GitHub `yaleemmlc/admissionprediction` and Zenodo 10.5281/zenodo.1308993, neither with an explicit license. Redistribution rights of the third-party copies are unverified; not an additional dataset. (Yale and KTAS are different datasets) | https://www.kaggle.com/datasets/maalona/hospital-triage-and-patient-history-data | Round-2 agent-read |
| C5 | HiMed license/provenance | Hugging Face page shows Apache-2.0; the paper (arXiv 2605.24635) shows a CC BY-NC-SA 4.0 badge: **license conflict, verify before any use**. Real vs synthetic provenance: **UNRESOLVED** (not stated on either page). Hindi medical QA/MCQ, not patient complaints; Tier 2 weak | https://huggingface.co/datasets/FreedomIntelligence/HiMed | Round-2 agent-read |
| C6 | Indian conclusions | Unchanged: no verified public Indian all-comer ED triage dataset; TITCO-I is an admitted-trauma cohort; no verified genuine Hindi/Hinglish patient-level triage dataset | 04c section 0, 4, 5 | negative result of a bounded search |
| C7 | (new) Kermanshah HAI dataset | 119,743 records, triage level 1-5 (**scale/label definition not stated on page: unverified**), vitals, free-text complaint (language not stated on page; Persian suggested by a snippet only), license CC BY-NC 4.0 with a conflicting MIT line. **The prediction target is a binary hospital-acquired infection outcome (1.38% positive); it must not be confused with the triage level.** Tier 1/3 candidate only after label definition, language and license are verified | https://zenodo.org/records/21777046 | Round-2 agent-read |
| C8 | (new) Isfahan ED dataset | 143,582 stays reported by search snippets only (Data in Brief 2024, DOI 10.1016/j.dib.2024.110827). Repository, access, license, triage scale, vitals and complaint fields all **unverified** (paper page returned 403) | https://doaj.org/article/1cdede17ebda4a3084902852a9470ce9 | REPORTED only |
| C9 | (new) MIMIC-IV-Ext CDS | 9,149 cases (abstract says 9,150) with ESI and referral information; **specialty labels are LLM-generated** (Claude 3.5 Sonnet), **only 331 cases clinician-approved** (reported 81.5% judged correct, 97.0% acceptable on 419 reviewed). Credentialed; derived from MIMIC-IV-ED (leakage with MIMIC certain). Labels are not real clinician routing | https://physionet.org/content/mimic-iv-ext-cds/1.0.2/ | Round-2 agent-read |
| C10 | ER-REASON (row 14: UNKNOWN) | 3,437 patients (3,984 encounters), ESI `acuitylevel`, UCSF; PhysioNet credentialed **plus contributor review** | https://physionet.org/content/er-reason/ | Round-2 agent-read |
No claim here that any of these is suitable for training or external validation merely because it holds medical records; suitability is stated in the Counts section above and in 06.
