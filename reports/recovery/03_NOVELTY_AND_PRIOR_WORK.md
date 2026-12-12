# 03 Novelty assessment (focused; from search results, full texts not all read)

Candidate: missingness-aware gated multimodal multi-task triage (text + vitals + missingness indicators, gate conditioned on the mask, two heads, escalation).

## Closest prior work found
- Multimodal ED triage with conditional imputation and early/late fusion, severity and department branches (MICCAI 2025, paper 0666): https://papers.miccai.org/miccai-2025/paper/0666_paper.pdf
- Pediatric ED triage with modality dropout in late fusion (arXiv 2604.09905): https://arxiv.org/abs/2604.09905
- Multimodal attention model for emergency triage with EHR (arXiv 2607.16662): https://arxiv.org/pdf/2607.16662
- Modality-aware attention for missing-modal EHR (arXiv 2305.02504): https://arxiv.org/pdf/2305.02504
- Mixture-of-experts for robust multimodal healthcare prediction (arXiv 2508.21793): https://arxiv.org/html/2508.21793v1
- DrFuse, EHR + chest X-ray with missing modality (arXiv 2403.06197): https://arxiv.org/html/2403.06197v1
- Admission prediction from triage text + structured data: Hong et al. 2018, https://pmc.ncbi.nlm.nih.gov/articles/PMC6054406 ; 2023 deep learning on triage notes, https://pmc.ncbi.nlm.nih.gov/articles/PMC10337523
- MC-MED dataset: https://physionet.org/content/mc-med/1.0.0/ (paper: Sci Data 2025, doi 10.1038/s41597-025-05419-5)

## Verdict
Every ingredient is published: modality dropout, gated / attention / mixture-of-experts fusion, imputation for missing vitals, joint severity-and-department prediction, admission prediction from chief complaint plus vitals. Combining them is **not a novel method**, and the search found no head-to-head benchmark of gated mask-conditioned fusion against simple concatenation plus modality dropout on one ED dataset with an admitting-service target. Any claim here must therefore be an **empirical comparison** (does the mask-conditioned gate add anything over concatenation with the same augmentation?), reported even if the answer is no. The honest design test is the ablation `concat_ind_aug_mt` vs `proposed_mt`.

## Limits of this search
Standard web search, titles and snippets only; I did not verify these papers' claims, datasets or code. MICCAI 0666 is the nearest overlap and should be read in full before any novelty wording is used.
