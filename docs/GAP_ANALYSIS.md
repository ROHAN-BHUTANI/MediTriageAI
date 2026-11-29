# Gap analysis (searched 2026-11-28; web search + two papers read in full by a subagent)

**Status of claims:** "read" = abstract/intro fetched; "snippet" = only a search-result summary (verify before citing).
Searches were limited (4 web queries + 2 paper reads). A systematic search (Google Scholar, PubMed, arXiv listing, IEEE Xplore) is still required before the paper claims novelty.

## Closest existing work
| Work | What it does | Overlap with TriageSafe | Status |
|---|---|---|---|
| Abdulai et al. 2025 (conformal "don't know" ED model) | XGBoost + conformal abstention; predicts disposition, not ESI; no under-triage guarantee found | conformal in ED | snippet |
| arXiv:2605.20956 (Li et al., 2026) | Conformal triage (release/flag/defer) under prevalence shift; lung-cancer mortality, N=420 source / 123 target; shows scarce event labels break calibration (n1 <= 8 at alpha 0.10) | same failure mode (scarce critical labels), different domain/task, no ESI, no ED | read |
| arXiv:2602.20168 (Solaiman et al., ICHI 2026) | MIMIC-IV-ED deterioration benchmark (mortality/ICU), 10k cohort, no conformal, no external site | same data source | read |
| arXiv:2604.09905 (Yang & Mitr, 2026) | Late-fusion ESI prediction, adult->pediatric zero-shot, QWK 0.351 | cross-population ESI, no safety guarantee | read (abstract) |
| arXiv:2504.16273 (Lee et al., 2025) | LLM triage, shift/missing-data robustness, bias | robustness, no guarantee | read (abstract) |
| medRxiv 2025.07.22.25332000 | MIMIC-IV -> MC-MED validation of ICU/death model; marked withdrawn | uses MC-MED externally, different outcome | snippet, withdrawn |
| PMC10760294 (transport to new hospitals) | weighted conformal under covariate shift, no new labels | label-free adaptation idea | snippet |
| Sci. Rep. 2026 s41598-026-40637-w | conformal selective prediction / cost-aware deferral (sepsis) | conformal deferral in clinical care | snippet |
| Ivanov & Wolf arXiv:2004.05184 | ESI as a prediction label | ESI-as-target precedent | snippet |

## Gap supported by this search (not proven absent)
No paper found that (a) targets the ESI label, (b) controls the critical (ESI 1-2) under-triage rate with a finite-sample conformal guarantee, and (c) tests that guarantee across two hospitals with a label-efficient recalibration curve.

## Positioning (what we can honestly claim)
1. First (to our limited knowledge) cross-hospital study of a conformal under-triage guarantee on ESI (MIMIC-IV-ED -> MC-MED).
2. Empirical finding: score/discrimination degrades strongly across sites; a source-calibrated threshold overshoots the target miss rate moderately; a few hundred local labels restore the average guarantee but flag ~80% of patients.
3. Calibration-scarcity rule for critical labels (parallels arXiv:2605.20956 in a different domain).
4. Clarification: the ordinal-quantile rule is a threshold on P(ESI<=2); the value is guaranteed calibration.
5. Added ablation: label-free score-weighted CRC (covariate-shift style) vs zero-shot vs local recalibration.

## Not claimable
New loss, new conformal method, clinical validity, "Hindi triage", accuracy beyond the label-noise ceiling.

## Update 2026-11-29: YILA AI gap validation (screening-grade, abstracts/metadata only; DOIs verified via Crossref)
Closer prior work than the first search found:
- **Bora et al., Zendal, Appl. Sci. 16(14):7263, 2026 (doi:10.3390/app16147263)**: within-dataset federated simulation on 558,029 public ED encounters, ESI 1-2 escalation, leave-one-site-out transfer (held-out AUROC 0.846-0.876; low-prevalence site PPV 0.107, negative net benefit). No conformal guarantee; no independently collected hospitals.
- **Lee et al., J. Healthc. Inform. Res. 10(3):689-709, 2026 (doi:10.1007/s41666-026-00241-z)** (journal version of arXiv:2504.16273): best LLM methods selected similar prior cases (retrieval precedent for in-context prompting).
- Kansal et al., Sci. Data 12:1094, 2025: MC-MED dataset paper (118,385 adult visits, one academic centre).
Remaining open (not proven absent): CRC on the ESI 1-2 miss rate across two independent hospitals with a local-label budget; explicit complaint-embedding features vs translation/direct embeddings. YILA's advice adopted: report escalation (flag) rate and compare with escalate-everyone baselines; state ESI 1-2 counts at the target site.
Caveat: YILA's own claims (e.g. "verified") were not independently audited beyond DOI/metadata checks; full texts of Bora and Lee were not read.

## Update 2026-11-29 (round 2): Perplexity + Elicit sweep, verified against arXiv/Crossref
- **CRS-Triage, arXiv:2608.03862 (Qiang et al., v1 4 Aug 2026, v2 22 Nov 2026)**: MIMIC-IV-ED + MC-MED, each split 70/10/20 independently (no train-on-one/test-on-other), evidential fusion with asymmetric under-triage penalty and selective deferral, NO conformal method; under-triage 9.6% (MIMIC) / 11.2% (MC-MED) at full coverage; future work: adaptive reliability under changing distributions. Closest competitor on the dataset pair.
- **Kwon and Kim, Sci. Rep. 16:10016 (2026)**: conformal selective prediction with cost-aware deferral; data = PhysioNet/CinC 2019 sepsis challenge (Crossref ethics statement), not ED triage.
- **Lee et al. (arXiv:2504.16273; J. Healthc. Inform. Res. 2026)**: KATE retrieves similar cases with BioBERT chief-complaint embeddings (+ vitals re-ranking) for in-context LLM triage; KTAS two-hospital transfer (689 train / 580 test); MIMIC temporal split; stage-1 preclinical; future work RAG/fine-tuning.
Still open (not proven absent): zero-shot MIMIC-IV-ED -> MC-MED transfer with CRC for ESI 1-2 under-triage and a local-label budget curve; multilingual-embedding features ablated against non-retrieval alternatives with index extension.
Caveat: Perplexity/Elicit outputs were treated as leads only; every item above was checked on primary pages (abstract/html for arXiv, Crossref metadata for the journal paper).
- Elicit sweep (verified via Crossref/OpenAlex): Becerra Pabon et al., Rev. Cienc. Biomed. 14(4):216-227, 2025, doi:10.32997/rcb-2025-5945 (ordinal logistic, MIMIC-IV-ED, accuracy 65.76%, kappa 0.3258; calls for cross-hospital validation); Zhao et al., IEEE ICIEA 2026, doi:10.1109/iciea69691.2026.11760503 (tabular + chief-complaint fusion, MIMIC-IV-ED only, macro-F1 0.4918 / balanced accuracy 0.6342 in the modality comparison; author spelling to be checked on the PDF). Neither uses conformal control or a second hospital.
- Round 3 (Perplexity targeted search, verified via Crossref/arXiv): no paper found that transfers an ESI/triage model between MIMIC-IV-ED and MC-MED without retraining, or applies CRC / label-efficient recalibration across hospitals. Adjacent only: Ismukhamedova et al., Front. Med. Technol. 8:1902843 (2026), MIMIC-IV -> MC-MED transfer for ICU mortality (AUROC 0.774 on MC-MED, structured model); Siddappa et al., arXiv:2611.28968 (MMMDA @ IEEE BigData 2026), model updating on MC-MED/MIMIC-IV-ED for ICU/admission outcomes; Wong and Wong, JMIR Med. Inform. 14:e82026 (2026), RAG LLM triage, 236 single-centre encounters, QWK 0.902.
- Loop status: round 2 found a closer paper (CRS-Triage); round 3 found nothing closer -> one more clean round (Scite/SciSpace/Consensus/ResearchRabbit once signed in) would satisfy the stopping rule of two consecutive rounds with nothing closer.
- Round 4 (Consensus, Pro, 20 papers read; items verified on arXiv): **Shahid, arXiv:2606.20115 (v1 18 Jun 2026, DeCaF @ MICCAI 2026)**: FeTS-2022 brain-tumour segmentation, 20 institutions; naive pooled CRC violates the site-level FNR target at 8/20 sites (worst +7.8 pp); risk-curve shrinkage (n0=19) between local and pooled calibration gives 2.7/20 violations. **You et al., arXiv:2609.30781 (25 Sep 2026)**: missingness-aware Mondrian calibration, eICU across hospitals + MIMIC-IV across units, mortality; median worst-group gap reduction 1.9 pp; gains not uniform across hospitals. => cross-site failure of CRC is NOT new in itself; our novelty narrows to: ESI under-triage in two independently collected EDs (zero-shot MIMIC-IV-ED -> MC-MED), naive-vs-corrected threshold by local sample size, matched-miss baselines, embedding-feature ablation. Also noted by Consensus (not cited): Kladny 2026 on small calibration sets (m=10 -> 19% of sets below 85% conditional coverage), Tibshirani 2019 weighted CP.
- Stopping rule status: round 4 found a closer methodological precedent (Shahid) but none for ESI triage between MIMIC-IV-ED and MC-MED -> the ED-specific gap stands; methodological novelty claim reduced accordingly.

## Round 5 (Scite + SciSpace, 2026-11-29)
- Scite assistant: no study meets all criteria (ESI model trained at one hospital, tested at another, with conformal control). Its leads were NOT confirmed: an "LLM pairwise ranking validated on MC-MED and MIMIC-IV-ED, XGBoost AUROC 0.892 -> 0.807" paper could not be found by arXiv API or web search (nearest: "Can LLMs Rank? A Tale of Triads and Triage", AIES, MIMIC-IV-ED, ranking consistency, no MC-MED seen); Scite's author attributions looked unreliable. Treat both as unverified; not cited.
- SciSpace (146 unique records after merging SciSpace, Google Scholar and PubMed; 0 rated highly relevant; 31 partial incl. one MIMIC-IV-ED -> MC-MED external-validation record); conformal pass: 72 unique papers, 0 highly relevant; local-recalibration pass: 131 records after deduplication, 0 highly relevant, 39 partial. SciSpace's own targeted extraction over all three result sets (Lite plan, abstract/full-text screening) confirmed NO exact match for: an ESI/acuity model evaluated on an independent hospital, formal conformal under-triage control, or a quantified local-sample restoration of calibration.
- New verified precedents (imaging): Angelopoulos et al., "Conformal Triage for Medical Imaging AI Deployment", medRxiv 10.1101/2024.02.09.24302543 (2024): PPV/NPV guarantees need a representative calibration set from the testing environment; preprint only as far as checked. Mehrtens, Bucher, Brinker, "Pitfalls of Conformal Predictions for Medical Image Classification", arXiv:2506.18162 (2025): unreliable under input/label shift. => "recalibrate locally" is an established principle; the ED-triage quantification remains the contribution.
- Stopping rule: rounds 3, 4 and 5 found nothing closer for ESI/ED transfer between MIMIC-IV-ED and MC-MED.

## Third setting added by us (2026-11-29): NHAMCS 2019-2021 (public domain, CDC)
Not a literature result: an evaluation we ran (scripts/ts_nhamcs_rfv.py, ts_nhamcs_shift.py). Adults with usable IMMEDR (1-5) and a coded reason for visit mapped to NCHS classification titles: 25,072 visits, 442 hospital-year clusters, critical share 0.189. Caveats: IMMEDR is "immediacy" (ESI-like, not guaranteed ESI); text is a standardized coded title (7% verbatim overlap with MIMIC complaints); survey weights unused; per-hospital analysis infeasible (~74 labeled visits per hospital-year).
