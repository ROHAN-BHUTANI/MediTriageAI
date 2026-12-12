# Historical Claims Audit: original 12-page report (2026-12-12)

Source: `C:\Users\bhuta\Downloads\internship_report (3).pdf` (12 pages, SHA-256 prefix `6f4a2654871f6841`). Not modified, moved or deleted. A text extract and copies of its embedded images (certificate, signature, Fig. 3.1) are in `original_extract/` for reference only.

Verdict key: **VERIFIED** (code/artifact confirms) · **PARTLY** (exists but differs) · **UNVERIFIED** (no artifact found; not reproducible) · **CONTRADICTED** (current evidence says otherwise) · **OFFICIAL** (institutional content; not audited, preserved).

## A. Official / institutional content (preserved exactly, not audited)
| Item (page) | Original content | Status |
|---|---|---|
| Title page (1) | "Industrial Interaction Report on MediTriageAI: Multilingual Emergency Triage Framework"; B.Tech CSE; Rohan Bhutani, Roll No. 2023571; Graphic Era (Deemed to be University), Dehradun; 2026-27 | OFFICIAL |
| Candidate's declaration and signature (2) | Text as printed, signature image | OFFICIAL |
| Certificate (4) | Internship Completion Certificate, No. MLRG/2026/CB/09, dated July 30, 2026, signed by Mr. Chitransh Bose, project mentor, MLRG | OFFICIAL |
| Organizational personnel details (5), Acknowledgment (6) | As printed | OFFICIAL |

**Inconsistencies inside the official content that I did not change but you should clarify with your mentor/department:**
1. Internship dates: the Acknowledgment (p. 6) says **1 June 2026 to 15 July 2026**; Chapter 2 (p. 8) says **15 June 2026 to 30 July 2026**; the certificate is dated **30 July 2026**. Only one can be right.
2. The Declaration (p. 2) contains the placeholder wording "Company Name Machine Learning Research Group (MLRG)" and the tense "shall be carried out".
3. The report is titled an "Industrial Interaction Report" while the certificate is an internship completion certificate.
4. The Contents page lists section numbers for subsections without page numbers (cosmetic).
5. Chapter 1 describes MLRG as "an advanced research hub"; I did not verify organisational claims.

## B. Technical claims
| # | Original claim (page) | What the code/artifacts show | Status |
|---|---|---|---|
| 1 | 17,996 medical case logs (15,996 train / 2,000 validation), colloquial Hinglish and English (pp. 8, Fig. 3.1) | No file with 17,996 rows exists (final delivery audit: "17,996-row file not on disk"). Legacy files: `data/clinical_triage_clean.csv` 4,593 rows, `data/clinical_triage_hinglish.csv` 13,779 rows (union 18,372; 15,141 unique texts); closest processed file `data/processed/improved/dataset_improved.csv` 16,030 rows (audit split 12,853 train / 1,587 validation / 1,590 test; 13,684 Hinglish and 2,346 English rows; severity source `regex_heuristic_v0`, confidence "low" for every row), derived from 19,996 raw rows built from 4,999 public, de-identified MTSamples transcriptions (1 English + 3 synthetic Hinglish-perturbed variants each). The Hinglish text is **synthetic**; department labels come from mapped MTSamples specialty metadata; **severity labels come from a regex heuristic** and are about 96% one class. They are not "medical case logs" from patients | **UNVERIFIED (count), CONTRADICTED (nature of data)** |
| 2 | 7 custom phonetic tokens injected: drd, bkar, shans, bhut, darad, tabiyat, shikayat (p. 9, Eq. 3.1, Fig. 3.1) | `src/vocab_injection.py` builds its list from a variant table: **39 variant tokens are initialised (42 chunks planned)**, e.g. nahin→nahi, nhi→nahi. Of the seven named words, only "bhut" (from bahut/bohot), "darad" (from dard) and "tabiyat/tabiyyat" appear; **"drd", "bkar", "shans", "shikayat" do not**. The base tokenizer does split "drd" into "▁dr","d" and "bkar" into "▁b","kar" (verified), which matches the problem described | **CONTRADICTED (count and list); motivation VERIFIED** |
| 3 | Warm-start anchoring: v_drd←v_pain, v_bkar←v_fever, v_shans←v_breath (Eqs. 3.2–3.4) | The mechanism exists (`inject_vocabulary_and_init_embeddings` clones an anchor token's embedding into the new token). But the anchors are **canonical Hinglish spellings of the same word** (variant→canonical), **not English translations** such as pain/fever/breath | **PARTLY (mechanism verified; mappings contradicted)** |
| 4 | Dual-head multi-task network on XLM-RoBERTa-base, d_model 768, [CLS] pooling | `src/model.py`: encoder + dropout + two heads, [CLS] pooling, backbone `xlm-roberta-base` (checkpoint metadata) | **VERIFIED** |
| 5 | Heads described as MLPs "Linear 768→256 → ReLU" (Fig. 3.1) | `src/model.py` heads are **single `nn.Linear(hidden_size, …)`**, no 256-d layer, no ReLU | **CONTRADICTED** |
| 6 | Specialist head predicts **10** departments (p. 9, Fig. 3.1) | Code defines **13** specialist classes (CARDIO_PULM, ED, ENT_OPHTHALMO, GEN_MED, GI, NEURO, OBGYN, ONCOLOGY_HEME, ORTHO, PEDS, PSYCH, RENAL_URO, SURGERY) | **CONTRADICTED** |
| 7 | Severity head predicts 5 urgency levels | `SEVERITY_LABELS = S1..S5` | **VERIFIED** |
| 8 | Joint loss L = 1.0·L_spec + 1.2·L_sev | `DEFAULT_ALPHA = 1.0`, `DEFAULT_BETA = 1.2` in `src/model.py` | **VERIFIED (defaults exist); effect UNVERIFIED because no run completed** |
| 9 | Pipeline: MAX_LEN 64, batch size 8 (Fig. 3.1) | MAX_LEN 64 is used in the prototype; `configs/production_xlm_roberta.yaml` has batch_size 32; batch 8 not found | **PARTLY / UNVERIFIED** |
| 10 | Real-time dashboard with Python `rich` showing gradient convergence (p. 8) | `src/dashboard.py` uses `rich` progress and tables; never exercised in a completed training run | **PARTLY (component exists)** |
| 11 | "Validation performance ∼89.9% specialist accuracy and ∼88.0% severity accuracy" (p. 12) | **No checkpoint reproduces these.** The only XLM-R checkpoint is untrained (epoch 0, step 0); a 25-step checkpoint scores specialist 0.185 / severity 0.192 on 800 rows. On the legacy data the majority class alone gives severity accuracy **0.9559** and specialist accuracy 0.3214, so an "88% severity accuracy" would be uninformative even if reproduced; a TF-IDF baseline gives severity accuracy 0.9748 (macro-F1 0.6626) and specialist accuracy 0.3516 (macro-F1 0.2482) | **UNVERIFIED and not reproducible; misleading as a headline** |
| 12 | "Establishing a robust baseline for low-latency emergency healthcare routing" (p. 12) | No latency measurement, no trained model, no routing validation | **CONTRADICTED / unsupported** |
| 13 | "Bridges the semantic gap between raw conversational Hinglish patient inputs and accurate dual-head triage classification" | No evidence of accuracy; input was synthetic perturbation of English transcriptions | **CONTRADICTED / unsupported** |
| 14 | "Modifying the structural vocabulary matrix of XLM-RoBERTa to support unsegmented rural Hinglish clinical slang" | The code resizes the embedding matrix for the variant list; "rural slang" is not evidenced (variants are hand-written spelling alternatives) | **PARTLY** |
| 15 | Skills: "mock simulation profiles for CPU-constrained live deployment" (p. 10) | Not audited; no such component identified in this review | **UNVERIFIED** |
| 16 | Fig. 3.1 architecture diagram | Matches the *proposed* design in part; differs from the implementation at points 5, 6, 9 | **PARTLY** |

## C. Claims in the original that remain true in spirit
- A real problem: informal Hinglish spelling fragments in the XLM-R tokenizer.
- A vocabulary-extension and embedding-initialisation mechanism was implemented in PyTorch.
- A dual-head, joint-loss architecture was implemented and loads a checkpoint (untrained).

## D. How the new report handles each class
- Official items: reproduced unchanged in Part 0; original pages should be inserted from the PDF itself when the final document is assembled.
- Proposed / implemented / experimental / current: each historical component is labelled under the "Project history" section with its status above.
- Contradicted or unverified numbers (17,996; 89.9%; 88.0%; 10 classes; 7 tokens; 256-d heads; drd←pain): stated once with the corrected value or "not reproducible"; they are not used as results.

## E. What I could not check
Whether an earlier training run existed on another machine (for example the DGX audit mentioned in `docs/DGX_TRAINING_AUDIT.md`) and produced those percentages; if you hold logs, they would change items 1, 9 and 11 from UNVERIFIED to verifiable. Do not state those figures without such a log.
