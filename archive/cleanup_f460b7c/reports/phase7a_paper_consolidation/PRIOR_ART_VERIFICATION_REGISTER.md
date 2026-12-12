# Phase 7A: Prior-art verification register

**Scope and honesty statement.** No systematic review was conducted by this project. `docs/GAP_ANALYSIS.md` calls its own search "screening-grade" across five rounds (web search, Perplexity, Elicit, Consensus, Scite, SciSpace, arXiv, Crossref), and says a systematic search "is still required before the paper claims novelty". This phase added exactly two live checks (below). Nothing in this register is a comprehensive literature review, and absence of a paper here means "not found by a limited search", not "absent". I invented no title, author, DOI or publication status; every entry comes from a project report and carries the status that report supports, adjusted only where this phase checked a public page.

**Status codes.**
- **V-NOW**: public page read in this phase (2026-12-10); only what is stated was read.
- **V-EARLIER**: checked on a primary page or registry in an earlier phase, per the named project report; not re-checked now.
- **UNVERIFIED**: snippet-level, memory, or never opened. Must not be cited as confirmed prior art.
- **WRONG-IN-REPO**: a project document attributes content to it incorrectly (fix before use).

Source files: A = `docs/GAP_ANALYSIS.md`; B = `reports/oald_48h/NOVELTY_AND_LIMITATIONS.md`; C = `reports/phase6a_safety_calibration/NOVELTY_AND_PRIOR_ART_AUDIT.md`; D = `reports/research/NOVELTY_AND_RELATED_WORK_AUDIT.md`; E = `reports/v62_independent_review/PRIMARY_SOURCE_LITERATURE_AUDIT.md`; F = `reports/recovery/03_NOVELTY_AND_PRIOR_WORK.md`; G = `reports/final_research_audit/07_RESEARCH_POSITIONING_AND_NEXT_STEPS.md`.

## 1. Priority item: CRS-Triage, arXiv:2608.03862
| Aspect | Status |
|---|---|
| Existence, title, authors, dates | **V-NOW**: arXiv abstract page read. "CRS-Triage: Confidence- and Reliability-Aware Selective Triage under Incomplete Clinical Evidence"; Guan Qiang, Yushen Chen, Tianlong Liu, David Rotenberg, Ethan H. Kim, Fang Fang; cs.LG; v1 4 Aug 2026, v2 22 Nov 2026 |
| Content stated in the abstract (v2) | Selective triage that predicts acuity with a confidence score and defers below a threshold; scores reliability of structured data and text separately plus cross-modality consistency; penalises under-triage so the model prefers over-triage; "Experiments on the MIMIC-IV-ED dataset", better risk-coverage trade-off, robust to incomplete or degraded data |
| MC-MED in the paper | **V-NOW (text-search only)**: the v2 HTML text contains "MC-MED" 16 times and "conformal" 2 times; I did not read the surrounding text beyond one table fragment. The abstract names only MIMIC-IV-ED, so the MC-MED use is **not stated in the abstract** |
| Split protocol, numbers, "no conformal method", "70/10/20 independent splits", under-triage 9.6% / 11.2% | **V-EARLIER only** (A, round 2); one fragment seen this phase (a CRS-Triage row with "9.6 ± 0.1") is consistent but not a verification. **Not re-verified** |
| Overlap with this paper | Partial and probably moderate: same two datasets, under-triage penalisation, robustness to missing modality, selective deferral. Different: this paper studies transfer between hospitals and recalibration; CRS-Triage (per A) trains within each dataset. **A reviewer familiar with it will expect a comparison or at least a clear contrast. Full text must be read before any novelty or "first" wording.** |

## 2. Second live check: Research Square rs-9161309
**V-NOW (abstract only).** Title "FairED: An Open Benchmarking Framework for Reproducible Evaluation of Algorithmic Fairness in Emergency Care Across Clinical Sites"; authors listed Xinnie Mai, Yunqian Liu, Yilin Ning, David A. Wacker, Mingquan Lin and 3 more; preprint, not peer reviewed, CC BY 4.0. Abstract: fairness benchmark on two public datasets from distinct healthcare systems (datasets not named in the abstract), four ML models plus NEWS, subgroup fairness by age, gender, race. **It is not a cross-hospital triage-transfer or recalibration study.** Earlier notes (B: "possibly strong; not opened") are superseded at abstract level. Whether its two datasets are MIMIC-IV-ED and MC-MED is unconfirmed. Low overlap with this paper's claims; cite, if at all, as a related fairness benchmark after reading the full text.

## 3. Register by topic

### 3.1 ED triage, under-triage, ESI as a target
| Ref (as recorded) | Source | Status | Needed before citing |
|---|---|---|---|
| Kansal et al., MC-MED, Sci Data 12:1094, 2025 (PMID 40593787; 118,385 adult visits) | A, B | UNVERIFIED (cited, not read; abstract-level via Europe PMC) | Read dataset paper; reconcile 118,385 vs 106,293 local rows |
| MIMIC-IV-ED 2.2 documentation (triage acuity "assigned by care provider") | B | V-EARLIER (docs page) | Cite data dictionary and PhysioNet DUA terms |
| Mistry et al., Ann Emerg Med 2018 (PMID 29174836): ESI accuracy 59.2%, alpha 0.73 | B | UNVERIFIED (abstract only) | Read; support for ESI label noise |
| Hong et al., PLOS ONE 2018 (Yale; PMC6054406) and Moon et al., PLOS ONE 2019 (KTAS) | F, G | UNVERIFIED (snippet) | Read both |
| Sax et al., JACEP Open 2023 (PMC10337523), 21 EDs | B | UNVERIFIED (abstract) | Read |
| Levin et al. e-triage (PMID 28888332) | B | UNVERIFIED (snippet) | Read |
| Yu et al., Sci Rep 2024 (PMID 38509133): outcome-supervised score, 3 Korean hospitals | B | UNVERIFIED (abstract) | Read; relevant to outcome-supervision negative result |
| Jung et al., Int J Med Inform 2026 (PMID 42691868): outcome-derived 3-level acuity on MIMIC-IV-ED | B | UNVERIFIED (medium confidence) | Read; "partial-strong" overlap on outcome-defined acuity |
| Cochran et al., Stat Med 2019 (PMC6684361): binary latent need anchored on outcomes | B | UNVERIFIED (abstract) | Read |
| Becerra Pabon et al., Rev. Cienc. Biomed. 14(4):216-227, 2025 (doi 10.32997/rcb-2025-5945); Zhao et al., IEEE ICIEA 2026 (doi 10.1109/iciea69691.2026.11760503; author spelling to check) | A | V-EARLIER (Crossref/OpenAlex metadata) | Read; MIMIC-IV-ED-only baselines |
| Bora et al. (Zendal), Appl. Sci. 16(14):7263, 2026 (doi 10.3390/app16147263) | A | V-EARLIER (DOI via Crossref; full text not read) | Read; leave-one-site-out ESI 1-2 escalation |
| Solaiman et al. arXiv:2602.20168 (MIMIC-IV-ED deterioration benchmark) | A | V-EARLIER ("read") | Confirm |
| Ivanov and Wolf arXiv:2004.05184 (ESI as label) | A | UNVERIFIED (snippet) | Read |
| ED-triage under-/over-triage evaluation literature and definitions | C | UNVERIFIED, **not searched** | Required: verify the definition of under-triage used here against primary sources |
| Wong and Wong, JMIR Med Inform 14:e82026 (2026) (RAG LLM triage) | A | V-EARLIER (Crossref) | Read if cited |
| Lee et al., arXiv:2504.16273 / J Healthc Inform Res 10(3):689-709, 2026 (doi 10.1007/s41666-026-00241-z) | A | V-EARLIER (abstract; DOI Crossref) | Read if cited |

### 3.2 Cross-hospital generalisation and transfer
| Ref | Source | Status | Needed |
|---|---|---|---|
| CRS-Triage arXiv:2608.03862 | A, B, C | see section 1 | Full text |
| Research Square rs-9161309 (FairED) | B | see section 2 | Full text if cited |
| Ismukhamedova et al., Front. Med. Technol. 8:1902843 (2026): MIMIC-IV to MC-MED ICU mortality | A | V-EARLIER (Crossref) | Read; closest adjacent transfer paper (different outcome) |
| Siddappa et al., arXiv:2611.28968 (model updating on MC-MED / MIMIC-IV-ED for ICU/admission) | A | V-EARLIER | Read; adjacent |
| medRxiv 2025.07.22.25332000 (MIMIC-IV to MC-MED validation; marked withdrawn) | A | UNVERIFIED, withdrawn | Do not cite |
| PMC9931319 (eICU generalisability; calibration slope/intercept recalibration across hospitals) | B | UNVERIFIED (abstract) | Read; supports "recalibration is standard" |
| Scite leads ("LLM pairwise ranking on MC-MED and MIMIC-IV-ED", AUROC 0.892 to 0.807) | A | UNVERIFIED, could not be found; **do not cite** | Drop |

### 3.3 Multimodal and missing-modality clinical prediction
| Ref | Source | Status | Needed |
|---|---|---|---|
| MICCAI 2025 paper 0666 (multimodal ED triage, conditional imputation, early/late fusion) | F, G | UNVERIFIED (snippet); G attributes content that B says is wrong. **WRONG-IN-REPO risk** in G section 7 | Read in full; nearest overlap for the fusion comparison |
| arXiv:2604.09905 (Yang and Mitr): late-fusion ESI, adult to pediatric zero-shot, QWK 0.351 | A, F | V-EARLIER (abstract read, A); G section 7 cites it as modality-dropout work: **WRONG-IN-REPO risk** | Read; correct attributions |
| arXiv:2607.16662, 2305.02504, 2508.21793 (MoE), 2403.06197 (DrFuse) | F | UNVERIFIED (snippet) | Read before any claim on gating/MoE/dropout |
| DyMo arXiv:2601.22853; QA-MoE (IJCAI-26 #766); TIER-MoE | B | DyMo, QA-MoE: abstract-level, not triage; **TIER-MoE UNVERIFIED (not found)** | Drop TIER-MoE; QA-MoE is a length-of-stay paper, not triage |

### 3.4 Ordinal classification and recalibration
| Ref | Source | Status | Needed |
|---|---|---|---|
| Vargas et al. arXiv:1905.13392; Kook et al. arXiv:2010.08376 (cumulative-link deep ordinal models) | B | UNVERIFIED (abstract) | Read; baseline for OALD discussion |
| Guo et al. 2017 (temperature scaling); Saerens et al. 2002 (EM prior shift); Lipton et al. 2018 (BBSE) | C | UNVERIFIED (memory) | Cite from primary sources; the project's own EM check found EM invalid for class-weighted models |
| Elkan 2001 (cost-sensitive thresholds) | C | UNVERIFIED (memory) | Verify |

### 3.5 Conformal and risk control
| Ref | Source | Status | Needed |
|---|---|---|---|
| Wilks 1941 (AMS 12:91-96, doi 10.1214/aoms/1177731788); Clopper and Pearson 1934 (Biometrika 26:404-413) | D | V-EARLIER (Crossref) | None beyond citation check |
| Vovk 2013, Mach. Learn. 92(2-3):349-376 (doi 10.1007/s10994-013-5355-6) | D, E | V-EARLIER (arXiv text + Crossref) | none |
| Dunn, Wasserman, Ramdas, JASA 118(544):2491-2502 (doi 10.1080/01621459.2022.2060112; arXiv:1809.07441) | E | V-EARLIER | none |
| Angelopoulos et al., Learn then Test, arXiv:2110.01052 | D, E | **Conflicting**: D says Ann. Appl. Stat. 19(2):1641-1662 (doi 10.1214/24-AOAS1998), verified on Crossref; E says venue unconfirmed | Resolve; cite arXiv until resolved |
| Angelopoulos et al., Conformal Risk Control, arXiv:2208.02814 | D | V-EARLIER (listed); C cites from memory | Verify |
| Lee, Barber, Willett arXiv:2306.06342; Shahbazi et al. arXiv:2601.01223; You et al. arXiv:2609.30781; Kladny et al. arXiv:2512.14727 | E | V-EARLIER (parts via summary; E flags which) | Read PDFs for any claim beyond abstract |
| Shahid arXiv:2606.20115 (naive pooled CRC violates site-level FNR at 8/20 sites) | A | V-EARLIER (arXiv) | Read |
| Korn and Graubard 1998 | E | **UNVERIFIED** (403, no Crossref record) | Library access |
| Rigollet and Tong 2011; Tong et al. 2016 (Neyman-Pearson classification); Geifman and El-Yaniv 2017; Madras et al. 2018; Tibshirani et al. 2019 | C | UNVERIFIED (memory) | Verify all bibliographic details |
| Angelopoulos et al., Conformal Triage for Medical Imaging, medRxiv 10.1101/2024.02.09.24302543; Mehrtens et al. arXiv:2506.18162; Kwon and Kim, Sci Rep 16:10016 (2026); Abdulai et al. 2025; arXiv:2605.20956; PMC10760294 | A | V-EARLIER or snippet as recorded in A | Read before citing |
| Project's own `triagesafe/crc.py` and `paper/triagesafe.tex` | C | V (local code read) | Cite as the authors' own earlier work; avoid duplicate-publication overlap |

### 3.6 Outcome-supervised triage
Yu 2024, Jung 2026, Cochran 2019, Levin e-triage, Sax 2023 (all UNVERIFIED, abstract-level, section 3.1). The project's negative result (admission head improves admission AUROC, not triage) should be positioned against these only after reading them.

### 3.7 MC-MED and MIMIC-IV-ED research
CRS-Triage, FairED, Ismukhamedova, Siddappa, Becerra Pabon, Zhao, Solaiman, Bora (sections above). No complete list of MC-MED/MIMIC-IV-ED papers has been compiled.

## 4. Statements that must not appear in the manuscript unless verified
1. "No prior work transfers ED triage models between MIMIC-IV-ED and MC-MED" (rounds 3-5 found nothing; search was limited and snippet-heavy; CRS-Triage uses both datasets).
2. Any novelty claim for recalibration, cutpoint matching, prior-shift correction, CRC, LTT or order-statistic rules.
3. "Systematic review", "comprehensive review", "to our knowledge first".
4. TIER-MoE, the Scite "pairwise ranking" paper, and the withdrawn medRxiv preprint.

## 5. Minimum verification before submission
1. Read CRS-Triage v2 in full and decide whether to compare against it. 2. Read MICCAI 0666 and arXiv:2604.09905 and correct `07` section 7. 3. Resolve the LTT venue. 4. Read Jung 2026, Yu 2024, Cochran 2019. 5. Obtain Korn and Graubard only if that line is cited. 6. Run a documented search (databases, terms, dates, inclusion rules) before writing "we found no prior work".
