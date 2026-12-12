"""Derive the typeset-ready Markdown source from the reviewed report text.
Reads ../FINAL_INTERNSHIP_PROJECT_REPORT.md (unchanged) and ../HISTORICAL_CLAIMS_AUDIT.md,
writes report_source.md in a small dialect understood by build_docx.py:
  CAPTION: text        table caption (above the table)
  IMG: path | caption  figure (caption below)
  EQ: text | (n)       numbered display equation
"""
import re, pathlib

HERE = pathlib.Path(__file__).parent
PKG = HERE.parent
src = (PKG / "FINAL_INTERNSHIP_PROJECT_REPORT.md").read_text(encoding="utf-8")
audit = (PKG / "HISTORICAL_CLAIMS_AUDIT.md").read_text(encoding="utf-8")

# ---- 0. keep the Mermaid sources used for the original diagram drafts
ms = HERE / "mermaid_sources"; ms.mkdir(exist_ok=True)
for k, blk in enumerate(re.findall(r"```mermaid\n(.*?)```", src, flags=re.S), 1):
    (ms / f"figure_6_{k}.mmd").write_text(blk, encoding="utf-8")

# ---- 1. drop the old title block and Part 0 (replaced by facsimile pages)
body = src[src.index("# PART 1: ABSTRACT"):]

# ---- 2. heading renames
ren = {
    "# PART 1: ABSTRACT AND READER'S GUIDE": "# 1. Abstract and reader's guide",
    "# PART 2: ORGANISATION AND ROLE (original content, qualified)": "# 2. Organisation and role (original content, qualified)",
    "# PART 3: PROJECT HISTORY AND STATUS OF EACH COMPONENT": "# 3. Project history, evolution and status of each component",
    "# PART 4: PROBLEM, MOTIVATION AND LITERATURE REVIEW": "# 4. Problem, motivation and literature review",
    "# PART 5: METHODOLOGY": "# 5. Methodology",
    "# PART 7: RESULTS": "# 7. Results",
    "# PART 8: DISCUSSION": "# 8. Discussion",
    "# PART 9: LIMITATIONS": "# 9. Limitations",
    "# PART 10: ETHICS AND SAFETY": "# 10. Ethics and safety",
    "# PART 11: FUTURE WORK": "# 11. Future work",
    "# PART 12: SKILLS LEARNED (original Chapter 4, with the current evidence)": "# 12. Skills learned (original Chapter 4, with the current evidence)",
    "# PART 13: CONCLUSION": "# 13. Conclusion",
    "# REFERENCES": "# References",
    "# APPENDIX A: Evidence index": "# Appendix A. Evidence index",
    "# APPENDIX B: Items for the student to complete personally": "# Appendix B. Items for the student to complete personally",
}
for k, v in ren.items():
    assert k in body, k
    body = body.replace(k, v)

# ---- 3. Part 3 restructure
body = body.replace("Table 3.1", "Table 3.3")           # old audit table becomes 3.3
a = "The project had three lineages. They are described separately because the original report merged them.\n"
assert a in body
body = body.replace(a, "## 3.1 Three lineages and the status of each component\n" + a + "\nCAPTION: Table 3.1 Lineages of the project and the status of each\n")
old_h = "## Table 3.3 Historical claims audit (summary of `HISTORICAL_CLAIMS_AUDIT.md`)\n"
assert old_h in body
evolution = '''## 3.2 Project evolution: from the initial architecture to the final prototype
The work went through six stages. They are listed in logical order; calendar dates are deliberately not given, because they were not independently verified and the original report's own dates are inconsistent (see the document-status page).

IMG: assets/fig_3_2_evolution.png | Figure 3.2 Project evolution in six stages (logical order, no calendar dates)

CAPTION: Table 3.2 Project evolution, evidence and outcome of each stage
| Stage | What was done | Where the evidence is | Outcome and status |
|---|---|---|---|
| 1. Initial architecture | Dual-head XLM-R-base design with extended Hinglish vocabulary and warm-start embedding initialisation, as described in the original report | `src/model.py`, `src/vocab_injection.py`, original Fig. 3.1 | Implemented as code; proposed details partly differ (Section 6.2). Never trained to a reportable result |
| 2. Historical audit | Each technical claim of the original report was checked against code, data files, checkpoints and earlier audit reports | Appendix C; `HISTORICAL_CLAIMS_AUDIT.md` | Record count, token list, head design and class count not confirmed; 89.9% / 88.0% not reproducible and not used |
| 3. Dataset reconstruction | MEDiTRIAGEAI-HX: 86 hand-authored concept families rendered in four language forms; label rules fixed before wording; shortcut audit; family-level split S2 | `data/meditriageai_hx/`, `scripts/hx/`, `DATA_CARD.md` | Synthetic, AI-authored, automated review only; all partitions exposed, no sealed test set |
| 4. TF-IDF baseline | Word and character TF-IDF with logistic regression, plus majority, structure-only and label-permuted controls, on split S2 | `reports/final_submission/experiments/results.json` | Urgency macro-F1 0.489 (development) and 0.537 (evaluation); transparent floor for any later model |
| 5. XLM-R experiment | One CPU fine-tuning run of `xlm-roberta-base` (word embeddings frozen, 85,650,439 trainable parameters), selection on development, evaluation scored once | `results/xlmr_base_hx_urgency/`, `scripts/xlmr/` | Macro-F1 0.525 / 0.625 with overlapping intervals; one seed; duplicate-process incident; under-triage and INSUFF errors remain |
| 6. Final prototype | Streamlit research prototype (Track A) with input validation, rule-based red-flag screen, TF-IDF model and abstention; separate English ED application (Track B) | `prototype/`, `dashboard/`, `frontend/` | Demonstrator only. The fine-tuned XLM-R checkpoint is not integrated into either track |

'''
body = body.replace(old_h, evolution + "## 3.3 Historical claims audit (summary; the full audit is Appendix C)\nCAPTION: Table 3.3 Historical claims audit (summary)\n")
body = body.replace("The numbers 89.9% and 88.0% are **not** used anywhere else in this report as results.",
                    "The numbers 89.9% and 88.0% are **not** used anywhere else in this report as results. They appear only where the original claim is quoted, and are marked there as unverified.")

# ---- 4. Part 5: equations (before Part 6)
eqs = '''## 5.5 Metric definitions
Five formulas are used repeatedly (Equations 5.1 to 5.5). The TF-IDF weight of term t in document d, with N training documents and document frequency df(t), is the sublinear term frequency times a smoothed inverse document frequency, and each document vector is then scaled to unit length:

EQ: tfidf(t, d) = (1 + ln tf(t, d)) · [ ln((1 + N) / (1 + df(t))) + 1 ] @@ (5.1)

Macro-F1 averages the per-class F1 score over the set C of classes present in the true labels of the split being scored, so a class with no true documents does not enter the average:

EQ: F1_c = 2 · P_c · R_c / (P_c + R_c) @@ (5.2)

where P and R with subscript c are the precision and recall of class c, and

EQ: macro-F1 = (1 / |C|) · Σ_(c∈C) F1_c @@ (5.3)

The XLM-R model was trained with cross-entropy in which each training document is weighted by the weight of its true class, set inversely proportional to the class frequency n(c) in the training partition (in the formula, y with subscript i is the true class of document i, and p with subscript i of c is the predicted probability of class c):

EQ: L = −(1 / N) · Σ_i w(y_i) · ln p_i(y_i),   w(c) ∝ 1 / n(c) @@ (5.4)

Under-triage is the project's own safety-oriented definition. A document is urgent when its true level is U1 or U2; it is under-triaged when it is predicted U3, U4 or U5 (severe under-triage: U4 or U5):

EQ: under-triage = #{ i : y_i ∈ {U1, U2} and ŷ_i ∈ {U3, U4, U5} } / #{ i : y_i ∈ {U1, U2} } @@ (5.5)

'''
body = body.replace("# PART 6: ARCHITECTURE (as implemented)", eqs + "# PART 6: ARCHITECTURE (as implemented)")

# ---- 5. Part 6 rewritten wholesale (diagrams rendered as images)
p6a = body.index("# PART 6: ARCHITECTURE (as implemented)")
p6b = body.index("# 7. Results")
part6 = '''# 6. Architecture: proposed versus implemented
The architectures are described as drawn from the code and artifacts, not as originally proposed. The proposed design of the original report is reproduced in Section 6.2 and compared with the implementation component by component. The diagrams were redrawn for this report; their text is the same as the Mermaid sources kept with the build files.

## 6.1 Implemented architecture
Figure 6.1 shows the two application tracks and the separate research experiment. Figure 6.2 shows how the dataset and the evaluation were produced. Figure 6.3 shows the XLM-R classification model as trained in the experiment.

IMG: assets/fig_6_1_tracks.png | Figure 6.1 Two application tracks and the research experiment (as implemented)

IMG: assets/fig_6_2_dataset_pipeline.png | Figure 6.2 Dataset and evaluation pipeline (MEDiTRIAGEAI-HX, split S2)

IMG: assets/fig_6_3_xlmr_model.png | Figure 6.3 XLM-R classification model used in the experiment

## 6.2 Proposed versus implemented architecture: technical comparison
Figure 6.4 reproduces, unmodified, the architecture figure of the original report (its Fig. 3.1). It shows the **proposed** design. Table 6.1 compares it with what the code implements (lineage A) and with the model used in the current experiment (lineage C).

IMG: ../original_extract/page09_img0_Im7.png | Figure 6.4 Original Fig. 3.1 of the report, reproduced unmodified. It shows the proposed design, not the implementation

CAPTION: Table 6.1 Proposed (original report), implemented (legacy code) and experimental (current) architecture
| Component | Proposed in the original report | Implemented in the code (lineage A) | Current experiment (lineage C) |
|---|---|---|---|
| Backbone | XLM-RoBERTa-base, d_model 768 | `xlm-roberta-base` (checkpoint metadata); verified | Pretrained `xlm-roberta-base`, 278,049,031 parameters |
| Vocabulary extension | 7 custom tokens | 39 variant tokens initialised (42 chunks planned) | None; tokenizer and vocabulary unchanged |
| Embedding initialisation | drd←pain, bkar←fever, shans←breath | Clone of the embedding of a canonical Hinglish spelling (for example nahin→nahi); mechanism verified, mappings differ | Not used; the word-embedding matrix is frozen |
| Pooling | [CLS] token | [CLS] token | Standard sequence-classification head on the first-token representation |
| Output heads | Two MLPs, Linear 768→256, ReLU | Two single `nn.Linear` layers | One 7-way classification head |
| Tasks and classes | 10 departments and 5 severity levels | 13 departments and S1–S5 | Urgency only: U1–U5, INSUFF, OOS (7 classes); no transformer specialist task |
| Loss | 1.0·L_spec + 1.2·L_sev | Defaults α = 1.0, β = 1.2 in `src/model.py`; no completed run | Class-weighted cross-entropy, Eq. (5.4) |
| Data | dataset.csv, 15,996 train / 2,000 validation | 16,030-row processed file (12,853 / 1,587 / 1,590); synthetic perturbation of public transcriptions | MEDiTRIAGEAI-HX split S2: 2,532 / 956 / 1,404 documents |
| Labels | Not described | Department from mapped specialty; severity from a regex heuristic, 96.1% S4 | Urgency fixed by the concept-family specification; not clinician-reviewed |
| Batch size and length | 8 and 64 | 32 in `configs/production_xlm_roberta.yaml` (8 not found); length 64 | 16 and 64 |
| Evidence of training | About 89.9% and 88.0% accuracy | None reproducible: only an untrained step-0 checkpoint and a 25-step checkpoint | One CPU run, epoch 3 selected; macro-F1 0.525 (development), 0.625 (evaluation) |
| Monitoring | Live `rich` dashboard | `src/dashboard.py` exists; not exercised in a completed run | Training log (JSON and text); no live dashboard |
| Integration | Not described | `prototype/engine.py` loads the untrained step-0 checkpoint | Checkpoint not loaded by any application |

Three points matter most. First, the proposed model and the implemented model agree on the backbone, the pooling and the idea of two heads, so the original design was real but was not trained. Second, the numeric details (7 tokens, 10 classes, 256-unit heads) differ from the code and should not be quoted. Third, the experiment of Chapter 7 is a different, simpler model that does not use the vocabulary extension at all; it does not test the original proposal.

## 6.3 Red-flag screen versus classifier
The classifier is weak and can under-triage, so emergency messaging does not depend on it. The screen is a transparent keyword rule, unvalidated and with no measured sensitivity, whose only role is to show escalation text. When it fires and the classifier disagrees (for example a Devanagari chest-pain complaint flagged by the screen and rated U3), the interface tells the user to follow the emergency warning.

There is no database, authentication layer or cloud deployment in either track.

'''
body = body[:p6a] + part6 + body[p6b:]

# ---- 6. caption-ify old "## Table ..." / "## Figure ..." headings that remain
body = re.sub(r"^## (Table [\d.]+ .*)$", r"CAPTION: \1", body, flags=re.M)

# ---- 7. references: bracket numbering and verification tags
refs_start = body.index("# References")
refs_end = body.index("# Appendix A.")
refs = body[refs_start:refs_end]
tags = {
    1: "[Verified at the primary record.]", 2: "[Verified at the primary record.]", 3: "[Verified at the primary record.]",
    4: "[Policy P06 verified at the primary record. Companion guideline G24: current version UNVERIFIED.]",
    5: "[Record page verified; additional authors UNVERIFIED.]",
    6: "[Record pages verified only; contents not re-read.]",
    7: "[Verified at the primary record.]", 8: "[Verified at the primary record.]", 9: "[Verified at the primary record.]",
    10: "[UNVERIFIED: document could not be read; year and edition unconfirmed.]",
}
lines = []
for ln in refs.split("\n"):
    m = re.match(r"^(\d+)\. (.*)$", ln)
    if m:
        n = int(m.group(1)); txt = m.group(2)
        txt = txt.replace(" **Unverified:** the PDF could not be read; year and edition unconfirmed.", "")
        ln = f"[{n}] {txt} **{tags[n]}**"
    lines.append(ln)
refs = "\n".join(lines)
refs = refs.replace("Verification status of each reference: `FINAL_LITERATURE_REVIEW_AUDIT.md`.",
    "The bold tag after each entry states how far the bibliographic details were verified. \"Verified at the primary record\" means the publisher, DOI or issuing-body page was opened and the title, authors, venue and year were compared; it does not mean that every claim in the source was re-checked. Entries tagged UNVERIFIED must be confirmed by the student before submission. Full status: `FINAL_LITERATURE_REVIEW_AUDIT.md`.")
body = body[:refs_start] + refs + body[refs_end:]

# ---- 8. Appendix C: the audit
ap = audit.split("\n", 2)[2]                      # drop title line and blank
ap = ap.replace("**Inconsistencies inside the official content that I did not change but you should clarify with your mentor/department:**", "**Inconsistencies inside the official content. They were not changed and need confirmation from the student, the mentor or the department:**")
ap = ap.replace("I did not verify organisational claims.", "organisational claims were not verified.")
ap = ap.replace("- Official items: reproduced unchanged in Part 0; original pages should be inserted from the PDF itself when the final document is assembled.", "- Official items: reproduced as unmodified images of original pages 1, 2, 4, 5 and 6 in the front matter of this document.")
ap = ap.replace('each historical component is labelled under the "Project history" section with its status above.', "each historical component is labelled in Chapter 3 with its status above.")
ap = ap.replace("(I did not change", "(not changed")
ap = re.sub(r"^## ", "## C.", ap, flags=re.M)
ap = ap.replace("## C.A. ", "## C.1 ").replace("## C.B. ", "## C.2 ").replace("## C.C. ", "## C.3 ").replace("## C.D. ", "## C.4 ").replace("## C.E. ", "## C.5 ")
appendix_c = ("# Appendix C. Historical claims audit (supporting document)\n"
              "This appendix reproduces `HISTORICAL_CLAIMS_AUDIT.md`, the claim-by-claim audit of the original 12-page report. "
              "Source: the original PDF (SHA-256 prefix `6f4a2654871f6841`), which was not modified, moved or deleted. "
              "References to sections A to E of the audit file appear here as C.1 to C.5.\n\n" + ap)
body = body.rstrip() + "\n\n" + appendix_c

# ---- 9. remove horizontal rules
body = re.sub(r"^---\s*$", "", body, flags=re.M)
body = re.sub(r"\n{3,}", "\n\n", body)
(HERE / "report_source.md").write_text(body, encoding="utf-8")
print("source written", len(body.splitlines()), "lines")
