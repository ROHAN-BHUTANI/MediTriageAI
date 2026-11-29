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
