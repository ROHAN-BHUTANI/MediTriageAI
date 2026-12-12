# Claim verification register: submitted Industrial Interaction Report

**Source of truth:** `internship_report (3).pdf` (12 PDF pages; "MediTriageAI: Multilingual Emergency Triage Framework"; Rohan Bhutani, Roll No. 2023571). Nothing from the later MC-MED / MIMIC / OALD research is used here.

**How I read it.** Text extracted from all 12 pages; the architecture diagram (Fig. 3.1, PDF p.9) and the certificate (PDF p.4) were opened as images; the PDF metadata was read (LaTeX, created 30 July 2026, 19:37 UTC).

**Page numbers.** PDF page = printed page + 1. I give both: "PDF p.10 (printed 9)".

**Classes.**
- **A** = explicitly supported by the report (text or figure).
- **B** = technically plausible and explainable from established ML knowledge (not proof it was done).
- **C** = not documented; only your own code/logs can answer. I do not fill these in.
- **D** = potentially inconsistent, ambiguous or open to committee attack.

**Honest size check.** The technical content of the report is about 1.5 pages (PDF p.9–10) plus one figure and one results sentence (PDF p.12). Everything else is certificate, acknowledgement, organisation and skills text. The committee will therefore ask about things the report never says. That is the main risk, and it is why most items below are C or D.

---

## 1. Everything the report actually states (complete inventory)

| ID | Statement (as written) | Where | Class | Comment |
|---|---|---|---|---|
| S1 | 17,996 medical case logs, 15,996 train / 2,000 validation, "colloquial Hinglish and English clinical inputs" | PDF p.8 (printed 7); split repeated in Fig. 3.1 ("dataset.csv 15,996 train / 2,000 val") | A | Arithmetic is consistent: 15,996 + 2,000 = 17,996; validation = 11.1% of data. Source, labelling and split method: C/D (Section 2, items 4 and 7). |
| S2 | Examples of informal input: "drd ho rha hai", "bkar aa rha hai" | PDF p.9 (printed 8) | A | Two examples only. |
| S3 | "Standard tokenizers fail by breaking these words into meaningless sub-word characters" | PDF p.9-10 | A (stated) / D | No tokenisation output is shown. "Meaningless" is a judgement. You can test this yourself in minutes (see facts file). |
| S4 | 7 custom phonetic tokens "injected directly into the XLM-RoBERTa dictionary lookup table"; Eq. 3.1: V_new = V_base ∪ {drd, bkar, shans, bhut, darad, tabiyat, shikayat} | PDF p.10 (printed 9) | A | The seven are listed. "Phonetic" is never defined; no phonetic algorithm is described (D). |
| S5 | "Newly added tokens default to uninitialized random vector weights. To prevent loss spikes and accelerate convergence, PyTorch weight-cloning routines were developed" | PDF p.10 | A (claim) / B (plausible) / D | No loss curve or ablation shows that spikes occurred or that cloning helped. "Uninitialized random" is loose wording (Section 2, item 2). |
| S6 | Eq. 3.2-3.4: v_drd ← v_pain, v_bkar ← v_fever, v_shans ← v_breath | PDF p.10 | A | Only three of the seven tokens have a stated anchor. |
| S7 | Backbone is "XLM-RoBERTa"; in the text typeset as a math symbol (XLM−RoBERTa), no variant named | PDF p.8, 10, 11 | A / D | Variant ("base") appears only in Fig. 3.1 ("xlm-roberta-base"). |
| S8 | Fig. 3.1: "Resized Token Matrix, xlm-roberta-base" → "cloned weights" → "Semantic Anchoring" | PDF p.9 figure | A (figure only) | Shows that resizing happened; how (API, order, which row ids) is C. |
| S9 | d_model = 768; Fig. 3.1: "Shared Backbone ... 768-d hidden state" → "[CLS] Token Pooling, last_hidden_state[:, 0, :]" | PDF p.9 figure, p.10 | A (figure) / B | CLS pooling is in the figure only; the text never mentions pooling. |
| S10 | Text: "two independent linear classification heads", h_spec (dim = 10) and h_sev (dim = 5) | PDF p.10 | A | **Conflicts with the figure** (next row). |
| S11 | Fig. 3.1 heads: "Linear 768→256 → ReLU → 10 classes" and "Linear 768→256 → ReLU → 5 levels" | PDF p.9 figure | A | A one-hidden-layer MLP, not a single linear layer. Text and figure disagree: D. |
| S12 | 10 specialist departments; figure example outputs "GP, Cardio, Derm, etc." | PDF p.9 figure, p.10 | A (partial) | Only 3 of 10 named, and only as examples. Full list: C. |
| S13 | 5 triage urgency levels; figure output "Level 1 → Level 5" | PDF p.9 figure, p.10 | A | No definitions, no direction (is 1 most urgent?), no mapping to ESI or any standard: C/D. |
| S14 | L_total = 1.0 · L_spec + 1.2 · L_sev (Eq. 3.5), described as "custom gradient scalar weights" | PDF p.10 | A | Component loss type (cross-entropy? weighted? masked?) is not stated: C. "Gradient scalar weights" is loose; they are loss weights that scale each task's gradient. No justification or ablation: D. |
| S15 | Pipeline details (figure only): Hinglish Tokenizer "+7 custom tokens"; Sequence Padding MAX_LEN = 64; PyTorch DataLoader batch size = 8; "MediTriageDataset"; "Patient / Frontend: input text prompt" | PDF p.9 figure | A (figure only) | Optimiser, learning rate, epochs, seed, hardware: not stated anywhere (C). |
| S16 | Result: "~89.9% specialist accuracy and ~88.0% severity accuracy", "high validation performance", "a robust baseline for low-latency emergency healthcare routing systems" | PDF p.12 (printed 11) | A (numbers) / D (interpretation) | Validation accuracy only. No baseline, class balance, per-class metrics, confusion matrix, confidence interval, seed count or table. "Robust baseline" and "low-latency" are not supported in the report. |
| S17 | "Real-Time Live Dashboarding: low-overhead tracking feeds using the Python rich library to present gradient convergence during active presentation environments" | PDF p.8 | A (activity) / D | Reads as a terminal training monitor, not a clinical dashboard. No screenshot, no overhead measurement. |
| S18 | "CPU-safe model optimization" (organisation's focus), "Hardware-Conscious Deployment: Designing mock simulation profiles for CPU-constrained live deployment environments" (skills), "low-latency ... routing systems" (conclusion) | PDF p.7, p.11, p.12 | A (statements) / D | The first is the organisation's description, not your claim. The second says "mock simulation profiles". No latency, memory or CPU figure anywhere. |
| S19 | "Multilingual" in the title; "cross-lingual representation alignment in XLM-RoBERTa" (skills); data are "Hinglish and English" | Title; PDF p.11 | A / D | Only Hinglish + English is described. Nothing shows cross-lingual alignment was measured. |
| S20 | "constructing, refining, and fine-tuning deep NLP models" | PDF p.12 | A | Which parameters were trained (all layers? frozen encoder? only heads?) is not stated: C. |
| S21 | Three internship date ranges (see item 11) | PDF p.6, p.8, p.4 | A | Inconsistent: D. |
| S22 | Mentor and faculty guide are the same person (Mr. Chitransh Bose, "Lead Researcher"); organisation is MLRG, "operating within Graphic Era (Deemed to be University)" | PDF p.5, p.7 | A | A committee may ask what is "industrial" about an internal research group, and who independently reviewed the work: D. |
| S23 | Declaration reads "shall be carried out by the undersigned" and contains the leftover template words "Company Name Machine Learning Research Group (MLRG)"; supervisor listed under "Department of Computer Science" while elsewhere "CSE" | PDF p.2 | A | Presentation hygiene, easy to fix in a corrected copy if the university allows; D. |
| S24 | No reference list, no results table, no training curve, no confusion matrix, no code listing | whole report | A (absence) | Every technical statement is therefore uncited and unevidenced inside the report. |

---

## 2. The twelve specific issues you asked me to investigate

### 1. Seven tokens added, only three embedding mappings shown
- **Report:** Eq. 3.1 lists seven tokens; Eq. 3.2-3.4 anchor three: drd→pain, bkar→fever, shans→breath.
- **The four without a stated anchor:** bhut, darad, tabiyat, shikayat.
- **Distinction to be able to explain.** *Adding a token* creates a new vocabulary id and a new row in the embedding matrix. *Anchoring a token* chooses what numbers that row starts with. Adding does not require anchoring; a row can be left at the library's default initial values.
- **What I cannot tell:** whether the other four (a) were also cloned from some other token (the report would then be incomplete), (b) were left at the default initialisation, or (c) were handled some other way. **You must verify this from your code.** My reading of the words (bhut ≈ "very/much", darad ≈ "pain", tabiyat ≈ "condition/health", shikayat ≈ "complaint") is general Hindi knowledge, not something the report says. Note that "darad" and "drd" are both plausible spellings of the same concept; a committee may ask why they get different treatment.
- **Class:** A for the list, C for the remaining four.

### 2. Backbone named XLM-RoBERTa; resizing details missing
- **Report text:** "XLM-RoBERTa" only (math font). **Figure:** "xlm-roberta-base", "Resized Token Matrix", "cloned weights".
- **Supported:** a resized matrix exists in the pipeline (figure). 768 dimensions is consistent with the base model (general knowledge; large is 1024).
- **Missing:** whether tokens were added with the tokenizer's add-tokens call or substituted in preprocessing; the resize call; the new vocabulary size; how new rows were initialised before cloning; whether the cloning happened before or after training started; which row ids were copied (single token vs the average of several sub-tokens of "pain").
- **Class:** A (resizing occurred, figure), C (everything else).

### 3. 768-d representation and CLS pooling: what is missing
- **Supported (figure):** 768-d hidden state; pooling = `last_hidden_state[:, 0, :]`; the same vector feeds both heads.
- **Missing:** pooling alternatives tried; whether dropout is applied before the heads; whether the pooled vector goes through any extra layer; max sequence length handling beyond MAX_LEN = 64 (truncation); whether the encoder is frozen or fine-tuned and with what learning rate; padding/attention mask handling; sequence length statistics (how many inputs exceed 64 tokens after token expansion).
- **Class:** A (diagram), C (rest).

### 4. Data provenance and annotation of the 17,996 logs
- **Report:** "medical case logs ... containing colloquial Hinglish and English clinical inputs" (p.8). Nothing else.
- **Missing:** where the logs came from (real patients? a public corpus? generated?); whether they are real or synthetic; who labelled the departments and urgency levels, with what guideline; whether labels came from clinicians, from rules, or from a model; any inter-annotator agreement; consent/de-identification; language mix (share Hinglish vs English); duplicates; how "rural Hinglish clinical slang" was sourced.
- **Why this is the single most dangerous gap:** if the committee asks "who labelled the urgency?", every accuracy figure depends on the answer. **Do not describe the data as real patient or field data unless you can document it.** See the repository note in `PERSONAL_IMPLEMENTATION_FACTS_TO_VERIFY.md`, Part 2.
- **Class:** C/D.

### 5. Five urgency classes not defined
- **Report:** "5 triage urgency levels", figure "Level 1 → Level 5".
- **Missing:** names, clinical definitions, ordering, class counts, whether based on ESI (which also has five levels, but the report never says ESI), and whether "Level 1" is most or least urgent.
- **Class:** C/D. Say plainly in the viva that the report does not define them and give the real definition only if you can show where it came from.

### 6. Ten departments not listed
- **Report:** 10 medical departments; the figure shows "GP, Cardio, Derm, etc.".
- **Missing:** the full list of ten, counts per department, how labels map to departments, how an inpatient/ED "specialist routing" label was assigned.
- **Class:** A (the number 10 and three examples), C (the list).

### 7. Validation split methodology
- **Report:** 15,996 train / 2,000 validation (11.1%).
- **Missing:** random vs grouped split; grouping unit (patient, source note, case template); stratification; seed; whether near-duplicates or perturbed variants of one case can sit on both sides; whether there is a separate test set; whether the validation set was used to choose the best epoch, the loss weights or the thresholds.
- **Risk:** with augmented or templated text, a random row-level split can put near-copies of the same case in training and validation and inflate accuracy. The report does not exclude this.
- **Class:** C/D.

### 8. Accuracy without class-wise performance
- **Report:** two accuracies, nothing else.
- **What accuracy hides:** with 10 and 5 classes, chance is 10% and 20% only if classes are balanced. If one class holds most of the data, a model that always predicts it scores that share. For severity, **88.0% only means something if the most frequent class is clearly below 88%.** Likewise for 89.9% on departments. The report gives no class balance, so the committee cannot judge it and neither can you until you compute it.
- **Missing:** majority-class baseline, precision/recall/F1 per class, macro-F1, confusion matrix, count of dangerous errors (urgent predicted as non-urgent), confidence intervals, number of seeds.
- **My arithmetic from the report's own numbers (not in the report):** with n = 2,000 and independent samples, the 95% binomial interval is about ±1.3 points for 89.9% (≈ 88.6% to 91.2%) and ±1.4 points for 88.0% (≈ 86.6% to 89.4%). This ignores seed variance and any dependence between near-duplicate rows, so it is a lower bound on the real uncertainty.
- **Class:** D.

### 9. Loss weights 1.0 and 1.2 without justification
- **Report:** Eq. 3.5 only. No reason, no ablation, no sensitivity study.
- **General knowledge (B):** weighting a task higher scales its gradient into the shared encoder. 1.2 means severity counts 20% more than specialist. It is a design choice, not a result.
- **What you can honestly say:** it is a modest, hand-picked weight to prioritise severity; it was not tuned or ablated in the report. If your code or notes contain a reason, bring it. Do not invent one.
- **Class:** A (the values), D (justification).

### 10. No baseline comparison or statistical uncertainty
- **Report:** none. "A robust baseline" in the conclusion describes the model itself, not a comparison.
- **Needed for defence:** at least (i) majority-class and (ii) TF-IDF + logistic regression baseline, and (iii) the same XLM-RoBERTa without the added tokens (the only comparison that would test your core idea), each on the same validation split, with several seeds.
- **Class:** D.

### 11. Conflicting internship dates
| Source | Dates | Length (inclusive) |
|---|---|---|
| Acknowledgment (PDF p.6) | 1 June 2026 to 15 July 2026 | 45 days |
| Work Responsibilities (PDF p.8) | 15 June 2026 to 30 July 2026 | 46 days |
| Certificate (PDF p.4) | issued 30 July 2026 (no start date) | n/a |
- The two ranges overlap by 31 days (15 June to 15 July) but start and end 14-15 days apart. The certificate date matches the end of the second range.
- The PDF metadata shows the report was generated on 30 July 2026, the same day as the certificate.
- **You must decide which range is correct, confirm it with the certificate/mentor, and correct the report or be ready to explain it.** Do not argue; say "that is an inconsistency in my write-up; the correct dates are ... as confirmed by ...".
- **Class:** D (and a credibility risk out of proportion to its technical weight).

### 12. Real-time dashboarding and CPU-safe optimisation: evidence needed
- **Dashboard claim (S17).** To defend "real-time live dashboarding with `rich`": a screenshot or screen recording of the training monitor; the code that updates it; what is shown (loss per step? per epoch? "gradient convergence" must mean something concrete, e.g. loss curve or gradient norm); a measured overhead (training step time with and without it); and a clear statement that it is a training-time console display, not a clinical interface.
- **CPU-safe / low-latency claim (S18).** To defend it you would need: CPU model and thread count; batch size 1 and 8; input length (64); warm-up excluded; p50 and p95 latency over hundreds of requests; peak memory; model size on disk (an XLM-RoBERTa-base checkpoint in fp32 is roughly 1.1 GB, a general figure to verify against your file); and a comparison point (for example the same model after dynamic quantisation). The report says only "mock simulation profiles", so **do not claim measured latency unless you have the numbers.**
- **What "low-latency" in the conclusion needs:** a target (for example under a stated number of milliseconds) and a measurement against it.
- **Class:** D.

---

## 3. Items the committee may raise that are not on your list

- **Hinglish exposure of the base model (B, verify):** the CC-100 corpus used to pre-train XLM-R includes some romanised South-Asian text, so the claim that "standard tokenizers fail" should be shown, not assumed (S3).
- **"Phonetic" tokens (D):** the seven are spelling variants/abbreviations plus standard romanisations. The report does not explain how they were chosen (frequency list? manual?). Be ready to say how.
- **Added-token behaviour (B):** whole-word added tokens bypass the subword model; how they match inside longer words depends on tokenizer settings you must check.
- **"Multilingual" in the title (D):** the work is Hinglish + English. Say so.
- **Safety framing (D):** the report says "emergency healthcare routing systems"; it contains no clinical validation, no false-low-urgency analysis and no deployment evidence.
- **No references (A, absence):** be ready to name XLM-R (Conneau et al., 2020) and your other sources from memory, and say honestly that the report has no reference list.
