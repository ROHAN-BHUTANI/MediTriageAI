# 04b Discovery Gap Fill (MediTriageAI)

> **Correction history:** two statements below were corrected after Round 2 (TriageSim totals; Yale third-party copies). See `04_DATASET_DISCOVERY_CATALOG.md` (section 'Correction history') and `04c_EXTENDED_SEARCH_ROUND2.md`. Original wording is kept only where marked CORRECTED.

Access date for every claim: 2026-12-10. Read-only web research (WebSearch + WebFetch). Nothing downloaded to the project, no accounts, no access requests. Complements 04 and 05; items already covered there are not repeated.

Labels: **VERIFIED** = read on the official page in this session; **REPORTED** = search snippet or secondary source; **UNKNOWN** = not determined. Caveat as in file 04: WebFetch summaries come from a small model; re-read exact numbers before citing. Tiers: 1 direct triage; 2 multilingual NLP; 3 structured; 4 background; NS not suitable.

## 1. Headline findings

1. **No new Indian, patient-level, ED-triage dataset found.** Searched: data.gov.in, MyGov, ICMR repository, ABDM, state portals, Zenodo, HF, Dryad/Dataverse/UCI (search-level only). The Indian bottom line in file 05 stands.
2. **Yale ED dataset host resolved.** Official release is a GitHub repo plus Zenodo archive (not Kaggle/PhysioNet). Details in section 2.
3. **NHAMCS verified.** Has triage immediacy (IMMEDR, 5 levels), RFV codes, 6 initial vitals; but 23% of 2022 IMMEDR values are "Unknown". Section 3.
4. **One new credible but non-Indian item:** MIMIC-IV-ED-Ext-TriageSim (simulated English dialogues, credentialed). Tier 2/4, not Hindi.
5. TITCO-I has a second host on Zenodo (DOI 10.5281/zenodo.7832819 as reported by search; page fetched shows record 7832819).

## 2. Yale ED triage dataset (Hong, Haimovich, Taylor 2018)

| Field | Finding | Label | Source |
|---|---|---|---|
| Paper | PLOS ONE 13(7): e0201016, doi 10.1371/journal.pone.0201016; three EDs, Yale New Haven Health, IRB 2000021295 | REPORTED (PMC page blocked by reCAPTCHA; from search snippet and GitHub README citation) | https://pmc.ncbi.nlm.nih.gov/articles/PMC6054406 |
| Paper's data statement | Raw EHR data not public due to PHI; de-identified dataset and R scripts linked via S1 Text / repository | REPORTED (snippet; S1 Text not read) | same |
| Official host 1: GitHub | `yaleemmlc/admissionprediction`; processed file `Results/5v_cleandf.RData`; README: 560,486 rows x 972 columns, one row per visit | VERIFIED (README via WebFetch) | https://github.com/yaleemmlc/admissionprediction |
| Official host 2: Zenodo | "yaleemmlc/admissionprediction: ... Data and Scripts", v1.0, published 2018-07-10, last modified 2020-01-24, file `admissionprediction-v1.0.zip` 100.3 MB, md5 73bad18992d2ae4ae86122cd4e8305bd, DOI 10.5281/zenodo.1308993, access "Open" | VERIFIED | https://zenodo.org/records/1308993 |
| License | Zenodo: "Other (Open)", no text. GitHub README: no license stated; requests citation of the paper | VERIFIED (absence of explicit license) | both URLs above |
| Contents | ESI level, demographics, top-200 chief complaint values (rest binned as one "other"), cleaned triage and ED vitals (averaged if multiple), prior-visit/admission history, labs, ICD-9 comorbidity CCS groups, meds, procedures, imaging | VERIFIED from README script descriptions; no full data dictionary | GitHub URL |
| Third-party copies | CORRECTED by Round 2 (04 correction history C4): a Kaggle copy (license 'Unknown'), a Hugging Face copy and a PLOS Figshare record exist; redistribution rights unverified; no PhysioNet copy found | REPORTED by Round-2 agent | https://www.kaggle.com/datasets/maalona/hospital-triage-and-patient-history-data |

Implications for the project (analysis, not a sourced fact):
- Chief complaint is reduced to top-200 categories plus "other", so it is not free text. It cannot support the same text-model experiments as MC-MED or MIMIC-IV-ED. Check the held copy in `data/external_yale/` against this.
- The 560,486-row figure is the processed file; the paper's cohort size was not verified.
- No explicit license: cite the paper (the README requires it) and record the lack of license as a limitation.
- The 1.8M-complaint Yale thesis (file 04) is embargoed and is not this dataset.

## 3. NHAMCS ED public-use files (CDC NCHS)

Primary source read: 2022 ED micro-data documentation PDF https://ftp.cdc.gov/pub/HEALTH_STATISTICS/NCHS/Dataset_Documentation/NHAMCS/doc22-ed-508.pdf (fetched; text extracted locally from the saved PDF; 268 pages). Plus https://www.cdc.gov/nchs/nhamcs/documentation/index.html and the 2022 readme page.

| Item | Finding | Label |
|---|---|---|
| Years / status | Public-use files 1992-2022; 2022 is the last NHAMCS collection. Formats: SAS, Stata, ASCII via https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Dataset_Documentation/NHAMCS/ | VERIFIED (CDC documentation page) |
| 2022 ED file size | `ed2022.zip` 1.6 MB compressed, 37.3 MB uncompressed (per ftp readme page https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Dataset_Documentation/NHAMCS/readme2022.txt) | VERIFIED |
| 2022 records | 16,025 ED sample visit records, representing ~155,397,747 weighted ED visits | VERIFIED (codebook, doc22) |
| Unit | Visit-level survey microdata, weighted (PATWT); complex design, needs weights/masked design variables | VERIFIED |
| Triage label | `IMMEDR` "Immediacy with which patient should be seen" (from PRF triage level). Codes: 1 Immediate, 2 Emergent, 3 Urgent, 4 Semi-urgent, 5 Nonurgent; 0 no triage though ESA does triage; 7 ESA does not conduct nursing triage; -8 unknown; -9 blank | VERIFIED (codebook) |
| IMMEDR 2022 distribution | Immediate 139; Emergent 1,595; Urgent 5,340; Semi-urgent 2,826; Nonurgent 307 records; Unknown 3,788 (23.4% weighted); Blank 364; No triage 587; no-nursing-triage ESA 1,079 | VERIFIED (codebook table) |
| IMMEDR caveats | Not imputed since 2012; different treatment across years; documentation warns against naive trending. It is a 5-level scale but the documentation does not tie it to ESI specifically (hospitals use ESI, 3-level, 4-level, other); mapping to ESI is an assumption | VERIFIED (caveat text); ESI-equivalence UNKNOWN |
| Reason for visit | `RFV1`-`RFV5`: 5-digit coded reasons (NCHS Reason for Visit Classification, Appendix II code list), not free text. Code lists changed (COVID codes added 2020) | VERIFIED (codebook); 2020 change REPORTED (snippet) |
| Vitals | Initial: `TEMPF`, `PULSE`, `RESPR`, `BPSYS`, `BPDIAS`, `POPCT` (SpO2), `PAINSCALE`; 2016 pdf also shows "vitals taken after triage" block (BPSYSD etc., in the 2022 file) | VERIFIED |
| Missingness (2016 doc, REPORTED context; same variables in 2022) | In the 2016 documentation: vitals 5-11% missing, IMMEDR 27.8% (2016 doc via search listing, extracted from saved PDF at the 2022 doc page 11) | VERIFIED for the table in the PDF that was read; year of that table not separately confirmed |
| Other relevant fields | Age, arrival mode, injury flags, diagnoses, disposition, hospital admission etc. exist in the file; not individually checked in this session | UNKNOWN (not itemised) |
| License / terms | No license; data use terms: statistical reporting only, no attempt to identify persons or establishments, no linkage with identifiable data, do not research re-identification; Public Health Service Act 308(d) and CIPSEA cited; penalties stated on the readme page | VERIFIED (readme page) |
| Restricted variables | Some variables restricted to NCHS Research Data Center | VERIFIED (CDC page) |
| Downloadable | Yes, no registration | VERIFIED |

Tier: 3 (structured, coarse; US; no free text; one-fifth to one-quarter of triage labels missing). Possible use: US population prior and a sanity check of vitals-to-acuity relationships. Not suitable for text or Hindi work.

## 4. New candidates (beyond file 04)

| # | Name | Provider / country | Doc URL | Download | Verified size | Level | Content | Languages | License | Access | Downloadable | Tier |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | MIMIC-IV-ED-Ext-TriageSim v1.0.0 (published 2026-11-20) | PhysioNet; derived from BIDMC MIMIC-IV-ED, USA | https://physionet.org/content/mimic-iv-ed-ext-triagesim/1.0.0/ | PhysioNet, credentialed | CORRECTED (see 04 correction history C1): 31,761 LLM-simulated dialogues were generated across 4,883 MIMIC-IV-ED visits; the credentialed release is 22,238 dialogues from 3,428 visits (~342,700 utterances, ~5.55M words, whole generated corpus); 9,523 dialogues / 1,455 visits remain a private test set. Simulated, not real encounters (VERIFIED earlier; totals confirmed by Round-2 agent) | Simulated dialogues grounded in real visits | ESI label, chief complaint, vitals, pain, demographics, nurse triage record; LLM-generated nurse-patient dialogue | English only | PhysioNet Credentialed Health Data License 1.5.0 + DUA (VERIFIED) | Credentialed + CITI "Data or Specimens Only Research" | Credentialed only (user already has MIMIC access; separate DUA signature needed) | 2/4. Leakage with MIMIC-IV-ED test is certain. Not Hindi |
| B | TITCO-I on Zenodo (second host) | TITCO consortium, India | https://zenodo.org/records/7832819 | same page | `titco-I-v1.0.0.zip` 2.9 MB, 16,000 trauma patients (VERIFIED). Note: Zenodo says "published Sep 10, 2020" and license "Other (Attribution)", while GitHub (file 04) says CC BY 4.0 plus POLICY. Discrepancy; use the GitHub POLICY terms as the stricter | Patient-level | Trauma, admitted only (file 04) | English | Zenodo: "Other (Attribution)"; GitHub: CC BY 4.0 + POLICY | none | Yes | 3/4 (already in file 04 row 4) |
| C | IndicMedDialog (arXiv 2605.13292) | Authors not checked; India-oriented | https://arxiv.org/abs/2605.13292 | No dataset repository named on the abstract page | Not stated | Synthetic (LLM-generated consultations extending MDDial, then translated, checked by native speakers) (VERIFIED abstract) | Multi-turn medical dialogue; no triage label stated | English + 9 Indic languages incl. Hindi (Assamese, Bengali, Gujarati, Hindi, Marathi, Punjabi, Tamil, Telugu, Urdu) | Not stated for dataset (CC BY-NC-ND icon is for the paper) | UNKNOWN | UNKNOWN (no release link seen) | 2 (synthetic Hindi dialogue only; weak) |
| D | Noora Health WhatsApp maternal/newborn triage (arXiv 2609.09356) | Noora Health, India | https://arxiv.org/abs/2609.09356 | None stated | Operational figure only: ~152,421 triaged queries, 18.7% flagged as emergencies (VERIFIED abstract) | Real queries, but data not released as far as the abstract says | Emergency vs non-emergency triage of caregiver queries | Not stated on abstract page | Paper CC BY 4.0; data none | Contact authors | No | 2 route via authors (related to "Script Gap" in file 04 row 15; whether the same group is UNKNOWN) |
| E | EDEN-RICAPPS classification of ED presenting complaints (Manchester Triage inspired) | Kronikgune, affiliation only (country not stated; English, Spanish) | https://zenodo.org/records/19606710 | same page | 806.1 kB: PDF rules, XLSX classification, data dictionary, README (VERIFIED) | NOT patient-level ("does not contain patient-level data", VERIFIED) | Complaint taxonomy | English, Spanish | CC BY 4.0 on page; also "all rights reserved" notice, inconsistent | none | Yes | 4 (complaint taxonomy; could help harmonise complaint categories) |
| F | National Health Research Data Repository (NHRDR), ICMR | ICMR, India | https://nhrdr.icmr.org.in/ (redirect from https://data.icmr.org.in/) | Portal | 6 datasets listed, all clinical trials or cohorts (liver failure, nutrition, newborn, TB); none emergency/triage (VERIFIED) | Not stated; access via submitting code and receiving "a summarised result" (inference: no raw download) | n/a | English | Not stated | Registration; "Indian researchers" | Probably no raw data | NS for triage; note as precedent for ICMR data governance |
| G | NHAMCS ED 2022 | CDC NCHS, USA | see section 3 | see section 3 | 16,025 records, 37.3 MB | Visit-level survey | IMMEDR, RFV, vitals | English | none; use terms | none | Yes | 3 |

Items found but judged not credible for this project:
- HF `AmareshHebbar/hindi-medical-sft` https://huggingface.co/datasets/AmareshHebbar/hindi-medical-sft : 19,704 rows, Apache-2.0, derived from `FreedomIntelligence/medical-o1-reasoning-SFT` (en), exam-style MCQs and CoT; language mix uncertain (likely mostly English with Hindi system prompt). Medical QA, not patient complaints. NS.
- HF `OdiaGenAI/health_hindi_200` https://huggingface.co/datasets/OdiaGenAI/health_hindi_200 : 204 rows, no license stated, Hindi instruction/QA with obvious factual errors (typhoid described incorrectly). NS.
- Mendeley "Scenario Dataset - Can We Rely on Generative AI for Emergency Patient Triage Classification?" https://data.mendeley.com/datasets/dd359z6trk/2 : v2 2026-04-14, CC BY 4.0, Texas Tech; scenarios, no files listed in fetched page, label coding undocumented. NS until files are inspected.
- BigQuery public datasets: only synthetic FHIR (Synthea) and PubMed seen (REPORTED); no ED/triage data. NS.
- data.gov.in resources: "wardwise ambulance services Thane 2021" and "state/UT-wise treatment of road accident victims at private hospitals" appeared in search (REPORTED snippets; second page returned HTTP 403 on fetch, first not fetched). Aggregate only. NS. A National Hospital Directory entry exists on data.gov.in but showed "No Result Found" in a search listing (REPORTED). Hospital directory is facility data, not patient data.
- MyGov: no current health/triage dataset or challenge found (REPORTED, search-level).
- Kerala/Tamil Nadu/Maharashtra/Delhi: no open patient-level portal found; Delhi ICU dashboard is aggregate capacity; NIC e-Hospital (630+ hospitals, includes casualty registration) is an internal HMIS, not open data (REPORTED).

## 5. Gap-fill coverage table

| Source requested | What was done | Result |
|---|---|---|
| MyGov | WebSearch | Nothing relevant (REPORTED) |
| data.gov.in | WebSearch (emergency/trauma/casualty/hospital); one resource page fetch (403) | Aggregates only (REPORTED); direct portal keyword search not run (data.gov.in is a JS catalogue; UNKNOWN for the exhaustive list) |
| ICMR | Fetched NHRDR | 6 trial/cohort datasets, query-based access; no ED data (VERIFIED) |
| NHA/ABDM | WebSearch | Sandbox is for integrators, not research data; ORF commentary says little research-use emphasis; NHA/IIT Kanpur benchmarking platform reported, details unknown (REPORTED) |
| State portals | WebSearch | Nothing (REPORTED) |
| UCI | One combined search | Nothing surfaced (UNKNOWN; not searched on-site) |
| Dryad / Harvard Dataverse | One combined search | Nothing surfaced (UNKNOWN; not searched on-site) |
| Google Cloud public datasets | WebSearch | No ED data (REPORTED) |
| Google Dataset Search | Not directly usable (JS app); relied on web search. UNKNOWN | |
| Zenodo / Figshare | WebSearch x2 | Yale (found), TITCO-I, EDEN-RICAPPS; Figshare S1 dataset https://figshare.com/articles/dataset/S1_Data_set_-/27227764 surfaced for a triage query but fetch returned 403: UNKNOWN content |
| Hugging Face | WebSearch + 3 dataset pages | Only synthetic or QA data (above) |
| Yale ED | Zenodo + GitHub fetched | VERIFIED (section 2) |
| NHAMCS | CDC pages + codebook PDF read | VERIFIED (section 3) |

## 6. Indian + patient-level summary

Still only TITCO-I (trauma, admitted; English; file 04). Nothing new is Indian, real, patient-level, and ED triage. Routes unchanged: author data requests (AIIMS ATP cohorts, TTRIS), a partner hospital under IRB, and possibly Noora Health (real WhatsApp triage queries; no release stated). Hindi/Hinglish: still only synthetic or non-triage resources (IndicMedDialog synthetic, Chhaaya, HF symptom-triage synthetic, MedSumm).

## 7. Remaining UNKNOWN

- Yale paper's S1 Text and exact cohort size; PMC page blocked. Whether the user's `data/external_yale/` copy equals the GitHub/Zenodo file.
- Kaggle KTAS page, license, and the Figshare S1 dataset (both unreadable).
- Whether Script Gap (file 04) and Noora Health (above) share data or authors; release status of both.
- Full data.gov.in, UCI, Dryad, Dataverse and Google Dataset Search catalogues (only search-engine queries; no on-site search).
- NHAMCS: age/disposition/arrival-mode variable details, ESI mapping of IMMEDR, and the 2016 versus 2022 missingness table year.
- IndicMedDialog release location and license; MedSumm actual release.
- Any non-public Indian hospital datasets (not discoverable via web search).
