# Phase 7B: Citation verification register

Verification basis codes: **V-NOW** = public page read in this project session (Phase 7A or 7B), details copied from the page; **V-EARLIER** = verified against arXiv or Crossref by an earlier project phase per the named report, not re-checked in 7B (metadata-level; content statements limited to abstracts as noted). **PENDING** = not verified; appears in the manuscript only as a `[CITE-PENDING]` marker, with no bibliographic details. No title, author, DOI or status was invented. Where an author given name was not recorded in the project reports it is left as "et al." with the surname only.

## A. References cited by name in the manuscript (18)
| # | Reference as cited | Basis | Evidence | Caveat |
|---|---|---|---|---|
| 1 | Kansal A, Chen E, Jin T, Rajpurkar P, Kim D. MC-MED v1.0.0, PhysioNet, 2025, doi:10.13026/jz99-4j81 | V-NOW | PhysioNet page (published March 3, 2025; version 1.0.0) | The accompanying Scientific Data paper (cited in project docs as Sci Data 12:1094, doi:10.1038/s41597-025-05419-5) has **not** been read or verified in 7B and is not cited. Standard PhysioNet citation (doi shown on the page as 10.1038/s44360-026-00096-z) must be added with full author list from the page |
| 2 | Johnson A, Bulgarelli L, Pollard T, Celi LA, Mark R, Horng S. MIMIC-IV-ED v2.2, PhysioNet, 2023, doi:10.13026/5ntk-km72 | V-NOW | PhysioNet page (published Jan. 5, 2023; v2.2) | Same PhysioNet standard citation needed |
| 3 | Qiang G, Chen Y, Liu T, Rotenberg D, Kim EH, Fang F. CRS-Triage, arXiv:2608.03862 (v1 4 Aug 2026; v2 22 Nov 2026) | V-NOW | arXiv abs page; HTML text searched | Abstract-level content only; MC-MED appears in HTML tables; protocol and numbers unread |
| 4 | Mai X, Liu Y, Ning Y, Wacker DA, Lin M, et al. FairED, Research Square, doi:10.21203/rs.3.rs-9161309/v1 | V-NOW | Research Square abstract page | Preprint; abstract only; the two datasets are not named |
| 5 | Bora et al. (Zendal), Appl Sci 16(14):7263, 2026, doi:10.3390/app16147263 | V-EARLIER | `docs/GAP_ANALYSIS.md` (DOI via Crossref); full text unread | Description limited to the abstract-level summary; first name of first author not recorded |
| 6 | Ismukhamedova et al., Front Med Technol 8:1902843, 2026 | V-EARLIER | `docs/GAP_ANALYSIS.md` round 3 (Crossref) | Abstract-level; spelling of surname follows the project note |
| 7 | Siddappa et al., arXiv:2611.28968 | V-EARLIER | `docs/GAP_ANALYSIS.md` | Abstract-level |
| 8 | Yang, Mitr. arXiv:2604.09905, 2026 | V-EARLIER | `docs/GAP_ANALYSIS.md` ("read (abstract)") | Do not use the earlier `07` attribution ("modality dropout" etc.) beyond what the abstract states |
| 9 | Solaiman et al., arXiv:2602.20168, 2026 | V-EARLIER | `docs/GAP_ANALYSIS.md` ("read") | |
| 10 | Vovk V. Mach Learn 92(2-3):349-376, 2013, doi:10.1007/s10994-013-5355-6 | V-EARLIER | `reports/v62_independent_review/PRIMARY_SOURCE_LITERATURE_AUDIT.md` (arXiv text; Crossref) | |
| 11 | Dunn R, Wasserman L, Ramdas A. JASA 118(544):2491-2502, doi:10.1080/01621459.2022.2060112 | V-EARLIER | same audit (Crossref; issue year from IDEAS, not re-checked) | |
| 12 | Angelopoulos AN, Bates S, Candès EJ, Jordan MI, Lei L. Learn then Test, arXiv:2110.01052 | V-EARLIER (arXiv); venue **conflicting** | same audit vs `reports/research/NOVELTY_AND_RELATED_WORK_AUDIT.md` | Cited as arXiv only |
| 13 | Kladny K-R, Schölkopf B, Koch L, Baumgartner CF, Muehlebach M. arXiv:2512.14727, 2025 | V-EARLIER | same audit (full text read) | |
| 14 | Shahid et al., arXiv:2606.20115, 2026 | V-EARLIER | `docs/GAP_ANALYSIS.md` round 4 | Imaging; abstract-level |
| 15 | You L, Ou D, Shi H, Dai S. arXiv:2609.30781, 2026 | V-EARLIER | PRIMARY_SOURCE_LITERATURE_AUDIT (all but last 8k characters read) | Mortality, not triage |
| 16 | Wilks SS, Ann Math Stat 12:91-96, 1941, doi:10.1214/aoms/1177731788 | V-EARLIER | `reports/research/NOVELTY_AND_RELATED_WORK_AUDIT.md` (Crossref) | Exact title not verified in 7B; the title in the manuscript is from memory and **must be checked** |
| 17 | Clopper CJ, Pearson ES, Biometrika 26:404-413, 1934, doi:10.1093/biomet/26.4.404 | V-EARLIER | same | Exact title not verified in 7B; check |
| 18 | Becerra Pabon et al., Rev Cienc Biomed 14(4):216-227, 2025, doi:10.32997/rcb-2025-5945 | V-EARLIER | `docs/GAP_ANALYSIS.md` (Crossref/OpenAlex) | Abstract-level |

Strict reading of "verified": entries 1-4 were verified in this project's session on public pages; 5-18 rely on earlier project phases' verification (Crossref/arXiv) and must be re-checked by the authors against the primary pages before submission. The titles of refs 16 and 17 are the only title strings not backed by a project record and should be confirmed first.

## B. Placeholders in the manuscript (not verified; no details given)
| Marker | Topic | Candidate noted in project reports (UNVERIFIED) | Priority |
|---|---|---|---|
| `[CITE-PENDING: ESI handbook]` | ESI definition | none recorded | High |
| `[CITE-PENDING: ESI inter-rater variability]` | label noise | Mistry et al., Ann Emerg Med 2018 (PMID 29174836), abstract-level | High |
| `[CITE-PENDING: recalibration across hospitals]` | standard practice | eICU generalisability study PMC9931319, abstract-level | High |
| `[CITE-PENDING: further ESI/acuity prediction studies; definitions of under-triage]` | literature on triage ML and under-triage definitions | Hong 2018 (PMC6054406); Moon 2019; Sax 2023 (PMC10337523); not searched for definitions | High |
| `[CITE-PENDING: MICCAI 2025 ...; arXiv 2607.16662; 2305.02504; 2508.21793; 2403.06197]` | multimodal/missing-modality | snippet-level only | High (nearest fusion overlap) |
| `[CITE-PENDING: temperature scaling; EM/BBSE label shift; cumulative-link ordinal]` | recalibration methods | Guo 2017; Saerens 2002; Lipton 2018; Vargas arXiv:1905.13392; Kook arXiv:2010.08376 | Medium |
| `[CITE-PENDING: Yu 2024; Jung 2026; Cochran 2019; Levin e-triage]` | outcome-supervised triage | PMIDs 38509133, 42691868; PMC6684361; PMID 28888332 (abstract/snippet-level) | High |
| `[CITE-PENDING: MiniLM / multilingual sentence encoder]` | text encoder | none recorded (project names "paraphrase-multilingual-MiniLM") | High |

## C. Referenced items deliberately not cited
TIER-MoE (not found); the Scite "LLM pairwise ranking on MC-MED/MIMIC-IV-ED" lead (could not be located); the withdrawn medRxiv 2025.07.22.25332000; Korn and Graubard 1998 (inaccessible); QA-MoE and DyMo (not triage); the authors' own `paper/triagesafe.tex` (named in the text as a separate manuscript, not as a cited work).

## D. Mandatory checks before submission
1. Re-open each of refs 5-18 on arXiv/Crossref and record the date.
2. Obtain the Scientific Data MC-MED paper and the PhysioNet standard citation with full author list.
3. Read CRS-Triage in full (also decide whether a quantitative comparison is appropriate).
4. Replace every `[CITE-PENDING]` with a verified reference or delete the supported sentence.
5. Run and document a literature search (databases, terms, dates, inclusion rules) before any statement about absence of prior work. The manuscript makes none.
