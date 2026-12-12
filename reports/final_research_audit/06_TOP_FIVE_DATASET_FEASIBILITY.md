> **Update (same day):** see `04b_DISCOVERY_GAP_FILL.md`, which resolves Yale (hosted at GitHub yaleemmlc/admissionprediction and Zenodo 10.5281/zenodo.1308993; local copy matches the 560,486-row processed file; complaint = top-200 categories, no license stated) and verifies NHAMCS (IMMEDR 1-5 with 23% unknown in 2022; RFV codes; vitals; no license). It also covers sources not searched here (MyGov, ICMR, ABDM, state portals, UCI, Dryad, Dataverse), with only search-level coverage for some. No new Indian patient-level ED triage data were found.

# 06 Top Five Dataset Feasibility

Access date: 2026-12-10. Labels VERIFIED / REPORTED / UNKNOWN. Steps only; none performed.

Ranking considers value for MediTriageAI (urgency Low/Medium/High/Critical from ESI-style labels, complaint text, 6 vitals, sex, arrival mode).

## Common mapping note
ESI 1-5 to four classes: the project's existing convention should be reused (not restated here since it is in the repo). Any non-ESI system (KTAS 5 levels, ATP 3 levels) needs an explicit documented crosswalk and sensitivity analysis.

## 1. MIMIC-IV-ED v2.2
- Access now: yes if the user's PhysioNet credentialing is active (VERIFIED requirements: credentialed + CITI + DUA).
- Approval: already held per project context (UNKNOWN if still valid).
- DUA: yes. Academic use: legal under DUA; no redistribution, no sharing with LLM APIs unless the DUA permits (PhysioNet has published guidance on this; not re-read here).
- External validation: yes, but US; project already uses it (sealed-test rules in memory).
- Local patient-level: yes. Harmonization: acuity 1-5 to 4 classes, same as MC-MED. Preprocessing: low (known fields).
- Next steps: confirm credential expiry; keep sealed test untouched.

## 2. Yale ED triage (Y-MED, Hong 2018)
- Access: REPORTED public; official host and license UNKNOWN. A local copy exists (data/external_yale/ per git status).
- Steps: locate the original source page and record license/DUA; verify the file's field list (age, vitals, chief complaints, history, ESI) against the ARTEMIS description (https://arxiv.org/pdf/2309.08865); document the provenance in the repo.
- External validation: yes (third US site), already analysed in repo commits. Harmonization: ESI direct. Effort: low (done).

## 3. MC-MED v1.0.1
- Training source (VERIFIED). Credentialed, DUA, CITI. Predefined random and chronological splits. Not an external set. Steps: nothing new, except citing v1.0.1 (published 2025-09-25) and its DOI 10.13026/wvyw-g663.

## 4. AIIMS New Delhi ED cohorts (ATP / chief-complaint 72h study)
- Access now: no (no public data found).
- Approval: author permission, institutional IRB/ethics, likely DUA.
- Legal academic use: depends on agreement; UNKNOWN.
- External validation: potentially the most valuable (Indian ED, chief complaints, vitals, outcomes; Hindi text possible but UNKNOWN).
- Harmonization: ATP red/yellow/green (REPORTED) to Low/Medium/High/Critical needs mapping; probable collapse to three classes or use outcome to split red into High/Critical. Annotation effort: high (translation, ATP crosswalk, vitals unit checks).
- Next steps: (1) read the JETS 2025 (doi 10.4103/jets.jets_127_24) and PMC9639733 data-availability statements; (2) email corresponding authors via the faculty advisor with a one-page protocol: variables needed, no identifiers, aggregate-only or on-site analysis options; (3) prepare IRB submission at Graphic Era and a data-sharing MoU; (4) request the data dictionary first, then a small pilot extract; (5) pre-register the crosswalk before seeing labels.

## 5. TITCO-I
- Access now: yes, public GitHub (VERIFIED), CC BY 4.0 + POLICY.
- Approval: none to download; IRB clearance needed before publishing (VERIFIED policy); single-hospital outcome analyses need that hospital's permission.
- Legal academic use: yes with conditions. External validation: no (trauma admissions, not ED triage; label absent/UNKNOWN). Auxiliary: Indian vitals distributions, severity/outcome.
- Harmonization: no triage label; would require outcome-derived proxy, weakly justified. Effort: medium (193 columns).
- Next steps: download the codebook only (PDF/CSV) and check for triage vitals, chief-complaint-like fields, mortality/ICU outcome; decide go/no-go; if used, report as distribution-shift analysis, not validation.

## Honorable mentions
NHAMCS 2022 (public, coarse, triage variable unconfirmed; check doc22-ed technical documentation); Kaggle KTAS uploader copy (1,267 records per the Kaggle page read in Round 2; original dataset identity, license and redistribution rights unverified; non-ESI crosswalk needed); HF synthetic multilingual triage (synthetic only).

## What could not be verified
Kaggle dataset pages, Yale official host/license, NHAMCS triage variable names, TITCO codebook content, PMC study details, Script Gap data release.

## Round 2 reconciliation (2026-12-10)
Top-five ranking is unchanged. Round-2 candidates and their feasibility status (details and URLs in `04c`; agent-read unless stated):
| Candidate | Suitable for | Access | Blocking unknowns |
|---|---|---|---|
| Kermanshah HAI (Iran) | possible urgency-label probe on non-English text | open Zenodo, CC BY-NC 4.0 (+conflicting MIT line) | triage-scale definition, complaint language, label meaning; target is infection, not urgency; non-commercial only |
| Isfahan ED (Iran) | UNKNOWN | UNKNOWN | everything beyond the snippet (403 on primary page) |
| ER-REASON (UCSF) | small ESI-labelled external check | PhysioNet credentialed + contributor review (not requested) | approval, size (3,437 patients) |
| MIMIC-IV-Ext CDS | referral/specialty **NLP** experiments (LLM-generated labels; 331 clinician-approved) | credentialed, separate DUA | not independent of MIMIC-IV-ED; not real routing labels |
| TriageSim, MIETIC | dialogue/LLM-text NLP only (simulated/derived from MIMIC) | credentialed | not independent hospitals; do not use as external validation |
| KTAS Kaggle copy | small non-ESI cross-system check | Kaggle login (not attempted) | provenance/redistribution rights |
None of these changes the five best opportunities: MIMIC-IV-ED, Yale, MC-MED, AIIMS cohorts (access route, not data), TITCO-I (auxiliary).
Yale note: the Kaggle/HF/Figshare copies are third-party re-shares of the GitHub/Zenodo release; the authoritative source has no explicit license.
