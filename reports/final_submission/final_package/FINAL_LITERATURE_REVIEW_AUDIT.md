# Final Literature Review and Reference Audit (2026-12-12)

Basis: primary-record checks from the audit and closure stages (`FINAL_CITATION_AUDIT.md`). **No new web verification was done in this stage**, and no new reference was added. Wikipedia was not used as an authority.

| Ref | Authors / title / year / venue / DOI | Type | Verification | Supports in manuscript | Residual issue |
|---|---|---|---|---|---|
| 1 | Conneau et al. *Unsupervised Cross-lingual Representation Learning at Scale*. ACL 2020, pp. 8440–8451. DOI 10.18653/v1/2020.acl-main.747 | Primary research | ACL Anthology record opened | XLM-R = multilingual masked-LM pretrained on 100 languages (§4, §10) | Full author list abbreviated to "et al." (acceptable); claims about SentencePiece vocabulary come from general knowledge of the model and the tokenizer files, not from this reference |
| 2 | Khanuja, Dandapat, Srinivasan, Sitaram, Choudhury. *GLUECoS*. ACL 2020, pp. 3575–3585. DOI 10.18653/v1/2020.acl-main.329 | Benchmark paper | ACL Anthology opened | code-switched English–Hindi benchmark (§1, §4) | none |
| 3 | Qin, Ni, Zhang, Che. *CoSDA-ML*. IJCAI 2020, pp. 3853–3860. DOI 10.24963/ijcai.2020/533 | Primary research | IJCAI proceedings opened | synthetic code-switching augmentation (§4) | none |
| 4 | ACEM. *Policy on the Australasian Triage Scale (P06)*, v5, Nov 2023 | Standard/policy | Primary page opened | ATS uses clinical discriminators; five levels (§1, §4) | G24 companion version **unverified** (policy-site URL 404; triage page links v04 July 2016). G24 is not cited for any claim |
| 5 | Gilboy N, et al. *Emergency Severity Index Implementation Handbook v4*, AHRQ 12-0014, 2012 ed. | Standard/handbook | GovInfo record opened; PDF unreadable here | ESI uses resource estimate plus vitals (§1, §4) | only first author confirmed; the specific claims about resource use were not checked against the full text |
| 6 | WHO *Paediatric emergency triage, assessment and treatment* (2016, ISBN 9789241510219); *ETAT manual* (2005) | Guideline / training material | WHO record pages opened | ETAT three-tier scheme (§4) | full documents not read |
| 7 | Zachariasse et al. *Validity of the Manchester Triage System in emergency care*. PLoS ONE 2017;12(2):e0170811. DOI 10.1371/journal.pone.0170811 | Primary research | PMC article opened | validity differs by setting/outcome (§4) | none |
| 8 | Zachariasse et al. *Performance of triage systems in emergency care: a systematic review and meta-analysis*. BMJ Open 2019;9(5):e026471. DOI 10.1136/bmjopen-2018-026471 | Systematic review | PMC article opened | same (§4) | none |
| 9 | Bullard et al. *Revisions to the CTAS Guidelines 2016 [CAEP Position Statement]*. CJEM 2017;19(Suppl 2):S18–S27. DOI 10.1017/cem.2017.365 | Position statement | Cambridge Core opened | CTAS five-level scale (§1) | official CTAS text itself unverified |
| 10 | NHSRC/MoHFW. *Operational Guidelines for Management of Common Emergencies, Burns and Trauma at Primary Care Level* | Government guideline | **Unverified**: PDF unreadable; year/edition unknown | Indian primary-care guidance uses fewer tiers (§4) | **Must be resolved or flagged before submission** |

## Claims in the manuscript without a supporting reference (by design)
- XLM-R tokenisation by SentencePiece and the model's parameter counts: taken from the model's own cached config and tokenizer files in this project (`results/xlmr_base_hx_urgency/config.json`), not from a citation.
- TF-IDF and logistic regression are described as standard methods without a citation. A citation (for example Spärck Jones 1972 for TF-IDF; Devlin et al. 2019 for BERT-style fine-tuning) could be added, but **I did not add one because I have not opened those records in this project**; verify them yourself before citing.
- Prior art on Hinglish health text: deliberately not cited (unverified).

## Gaps a strict evaluator may press
1. The literature review is short and does not survey clinical NLP triage, medical code-mixed NLP, or transformer calibration work. The manuscript says so (§4).
2. No reference supports the claim that frozen-embedding fine-tuning is acceptable; it is presented as a hardware-driven compromise.
3. Ref 10's year/edition must be confirmed or the line should be marked "undated".
