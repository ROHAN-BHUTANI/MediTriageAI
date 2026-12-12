# 07 Research positioning and next steps

Based on the verified audit (01-03) and the dataset search (04, 04b, 05, 06). Date 2026-12-10.

## 1. Strongest defensible contribution
An **empirical, reproducible external-validation study** of multimodal (complaint text + triage vitals + sex + arrival) ED urgency models, with:
- a patient-grouped in-domain evaluation (MC-MED) and a frozen, zero-shot external evaluation on a second hospital (MIMIC-IV-ED, 355k stays), with every checkpoint and metric independently re-verified;
- a controlled ablation of fusion type (concatenation vs gate), missing-indicator inputs and mask augmentation under a shared training loop and 3 seeds;
- a clear negative/cautionary finding: in-domain macro-F1 0.55-0.56 does not transfer (0.29-0.40 externally), and critical recall (0.05-0.09) and under-triage (0.65-0.77) are unacceptable at the default decision rule.
Framing: "how well do lightweight text+vitals triage models transfer between US EDs, and which design choices matter", not "a new triage architecture". No architecture novelty is claimed: modality dropout, gated/MoE fusion and joint severity-department triage have prior work (search-snippet level only, see below).

## 2. Claims already supported
- Fusion > text-only > vitals-only in-domain (paired, all seeds); fusion > text externally by a small margin (+0.022).
- Gate vs concatenation: no advantage for the plain gate in-domain; a small (+0.012) edge only in the indicator+augmentation matched pair.
- Mask augmentation: consistent +0.02 macro-F1 externally in three matched comparisons, neutral in-domain (exploratory).
- Removing age costs about 0 to 0.02 macro-F1 for text-containing models; 0.045 for vitals-only.
- Large external degradation, with unsafe critical recall/under-triage under argmax decisions; AUROC degrades less (0.81 -> 0.75).
- Prevalence reweighting explains only about 0.02 of the 0.14-0.19 macro-F1 drop (label-shift assumption).

## 3. Claims needing more experiments
- Any specific cause of the external drop (labelling practice, vocabulary, vitals cleaning, arrival mix). Needs controlled tests, e.g. re-evaluating on MIMIC after re-cleaning MC-MED vitals, label-agreement/ESI-distribution analysis, complaint-normalisation (e.g. mapping to a shared taxonomy), per-complaint-group results.
- That mask augmentation is a robust benefit (needs more seeds, a third dataset such as Yale, and ablation of its components).
- Whether score ranking can support a safe operating point (needs recalibration/threshold study on a held-out external split, e.g. MIMIC sealed test or a new hospital; the sealed test must be used once).
- Any statement about age (age-free retrains only).
- Specialist recommendation: admitted-only labels, selection bias; not externally evaluated.
- Any clinical-safety, deterioration or mortality statement: ESI is a nurse-assigned triage label; no outcome analysis here.
- Hindi/Hinglish: untested (below).

## 4. Could an Indian dataset support genuine external validation?
Yes in principle, and it would be the most valuable addition, but **no suitable data is currently obtainable**. The only public Indian patient-level dataset found (TITCO-I, 16,000 admitted trauma patients, 4 hospitals, CC BY 4.0 + policy) is not an all-comer ED triage set (admitted/died trauma only, triage label and complaint text not confirmed). The best clinical matches (AIIMS New Delhi triage-protocol cohorts, a 1,225-patient chief-complaint cohort) are described in papers with no public data; the route is an authors' request plus IRB/DUA, using a three-tier colour protocol that needs a documented crosswalk to Low/Medium/High/Critical (with Critical only definable via outcome). Time and approval are outside this project's control.

## 5. Is Hindi/Hinglish validation currently possible?
**No.** No credible real-patient Hindi/Hinglish ED triage dataset was found. The multilingual encoder is multilingual by design but has been tested only on English data; this must be described as "multilingual-capable encoder, English-only validation". Possible limited substitutes, clearly labelled non-clinical: a translated/transliterated held-out subset of MC-MED or MIMIC complaints (synthetic robustness test, a lower bound on difficulty, not validation), or the existing synthetic Hugging Face and Chhaaya sets (rule-based or intent labels; not ground truth). Real-world Indian-language queries (Script Gap, maternal health) have no confirmed release.

## 6. Most valuable next experiment if a suitable dataset is found
A frozen, pre-registered zero-shot evaluation of the existing 24 age-free checkpoints on the Indian ED cohort (or, until then, the sealed MIMIC test partition and Yale), reporting the same metrics, plus a pre-specified small recalibration/threshold study using a held-out calibration fraction of the new site, with patient-grouped bootstrap and seed-level reporting. Before obtaining Indian data, the best doable step is the controlled cause analysis in section 3 on existing data.

## 7. Prior research that may overlap (to be read in full before any novelty claim)
- Modality dropout / mask augmentation, gated or mixture-of-experts fusion and missing-modality clinical models: MICCAI 2025 paper 0666, arXiv 2604.09905, MoE-Health, DrFuse (found only as search snippets in the earlier recovery audit: NOT verified against full texts).
- Joint severity/department triage and ED triage ML: Hong et al. PLOS ONE 2018 (Yale cohort), Moon et al. PLOS ONE 2019 (KTAS), MC-MED and MIMIC-IV-ED dataset papers and benchmark/ESI-prediction papers on them; LLM-based ESI work (e.g. MIETIC, ER-Reason). Their details were not read in this audit.
- Indian ED triage validation studies (AIIMS Triage Protocol, ESI validation, TTRIS): clinical validations of protocols, not ML transfer studies, as far as snippets show.
A proper related-work table with primary-source reading is still owed.

## 8. Do-not-claim list
No novel architecture; no multilingual validation; no deterioration/mortality claim; no clinical safety from macro-F1; no universal generalisation (two US centres, English only); no statement about age's effect on transfer.

## 9. Round 2 reconciliation: did the positioning change? (2026-12-10)
No substantive change. Specifically:
- Strongest contribution (external-validation / negative-transfer study), supported and unsupported claims, and the do-not-claim list stand.
- Indian external validation: still not possible with public data; no verified Indian all-comer ED triage dataset; TITCO-I is an admitted-trauma cohort. AIIMS cohorts and a partner hospital remain the routes.
- Hindi/Hinglish validation: still impossible; all Hindi/Hinglish items found are synthetic, translated, QA or unknown provenance (HiMed license conflict and provenance unresolved). The multilingual-encoder claim stays "capable, English-validated only".
- New nuance 1: a non-English triage-labelled real dataset may exist publicly (Kermanshah HAI, Iran: triage 1-5 + vitals + free text, CC BY-NC). If its triage definition and complaint language verify, it could support a **non-English text transfer probe**; it is not Indian, not Hindi, and its prediction target is infection, so it does not substitute for Indian validation.
- New nuance 2: for the specialist/referral objective, MIMIC-IV-Ext CDS is the only labelled source found, but its specialty labels are LLM-generated (331 clinician-approved), so it supports referral NLP experiments, not clinical validation of routing.
- Simulated/derived MIMIC resources (TriageSim, MIETIC, CDS) are not independent external datasets.
- Claims still awaiting verification: Kermanshah triage scale/language/license; Isfahan existence of access and schema; KTAS Kaggle provenance and rights; HiMed license/provenance; all Round-2 agent-read facts (not independently re-fetched by me); Persian-language claim; primary-source reading of the prior-work list in section 7.
