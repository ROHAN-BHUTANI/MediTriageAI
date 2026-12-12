# Final Report Changelog (document-production stage, 2026-12-12)

This file now has two parts. Part A records the document-production stage (this stage). Part B is the earlier content-stage changelog, reproduced unchanged (a separate copy is in `previous_versions/FINAL_REPORT_CHANGELOG_content_stage.md`).

Original report: `C:\Users\bhuta\Downloads\internship_report (3).pdf` (12 pages, SHA-256 prefix `6f4a2654871f6841`). **Unchanged, not moved, not deleted**; the hash was re-checked at the end of this stage.

## Part A. Document-production stage

### Deliverables (in `reports/final_submission/final_package/`)
- `FINAL_INTERNSHIP_PROJECT_REPORT.docx` (editable) and `FINAL_INTERNSHIP_PROJECT_REPORT.pdf` (36 pages: 6 front-matter pages, then 30 numbered pages). Both come from one source; the PDF was exported from the DOCX by Word.
- `FINAL_DOCUMENT_VERIFICATION.md` (checks and results), this changelog.
- `FINAL_INTERNSHIP_PROJECT_REPORT.md` (the content source) is **unchanged** from the previous stage.
- Build files and intermediate artifacts are kept in `document_build/` (scripts, rendered diagrams, original page images, intermediate DOCX/PDF versions, verification JSON, Mermaid sources).

### Front matter (official material)
| Page | Content | How it was preserved |
|---|---|---|
| 1 | Original title page (original p. 1) | Unmodified. In the PDF it is the original PDF page itself; in the DOCX it is a lossless image of that page |
| 2 | Candidate's declaration and signature (original p. 2) | Same |
| 3 | **Contents (new)** | Replaces original p. 3, which listed the old 12-page report. A note on the page says so |
| 4 | Copy of certificate (original p. 4) | Same as page 1 |
| 5 | Organizational personnel details (original p. 5) | Same |
| 6 | Acknowledgment (original p. 6) | Same |

The five original pages keep their original printed page numbers (1, 3, 4, 5 in the originals) and are not renumbered. No text, date, signature, certificate number or contact detail was retyped, corrected or redrawn.

### Added or changed in the typeset edition
1. **Document-status page** (first numbered page): states what was preserved and lists seven items awaiting confirmation: internship dates, declaration wording, report title versus certificate title, AI-assistance statement, personal contribution, unverified reference details, and the unverified 89.9% / 88.0% figures. These are flagged, not changed.
2. **Contents page and numbering**: a Word contents field (two levels, 47 entries, clickable in the PDF), body pages numbered 1 to 30, front matter unnumbered. Page numbers were refreshed after all sections were final.
3. **Section 3.2 Project evolution**: six stages (initial architecture, historical audit, dataset reconstruction, TF-IDF baseline, XLM-R experiment, final prototype) as Figure 3.2 and Table 3.2, with evidence location and outcome for each. No calendar dates are given.
4. **Section 6.2 Proposed versus implemented architecture**: the original Fig. 3.1 reproduced unmodified (Figure 6.4) and a 12-row comparison table (Table 6.1) across the proposed design, the legacy code and the current experiment.
5. **Diagrams**: the three Mermaid diagrams were redrawn as clean images (Figures 6.1 to 6.3). Their text is the same as the Mermaid sources, which are kept in `document_build/mermaid_sources/`.
6. **Section 5.5 Metric definitions**: five numbered formulas (TF-IDF weight, F1 per class, macro-F1, weighted cross-entropy, under-triage). The original report's joint loss is recorded in Table 6.1 as a design intent with no demonstrated effect.
7. **XLM-R results and limits** are carried over from the content stage unchanged in substance (Chapter 5.4, 7.2 to 7.5, 9).
8. **References**: bracket numbering, and a bold verification tag after each entry. Reference [10] is tagged UNVERIFIED; the G24 version and the further authors of [5] are tagged as unverified.
9. **Appendix C** reproduces `HISTORICAL_CLAIMS_AUDIT.md` (sections A to E as C.1 to C.5). First-person wording and two stale statements ("insert original pages", "Project history section") were updated to match the final document; the findings were not changed.
10. The 89.9% and 88.0% figures appear only where the original claim is quoted or audited, each time marked as unverified or not reproducible (22 mentions on 9 pages, all checked).

### Wording changes made to the content-stage text
- Part headings renamed to chapter numbers (for example "Part 5: Methodology" became "5. Methodology"); "Table 3.1" (claims audit) became Table 3.3 so that new Tables 3.1 and 3.2 could be added; Table 6.1 was replaced by the larger comparison table.
- Chapter 6 was rewritten so that its text refers to the rendered figures.

### Not done, by design
- No dates, approvals, personal experiences or internship activities were invented.
- The declaration, date and title discrepancies were not resolved.
- No commit and no push. Nothing was deleted; two throw-away test documents used to debug Word start-up were removed.

### Technical note on the build
Word re-compressed two of the five page images as JPEG when exporting the PDF. To avoid any alteration of the certificate and title page, the five front-matter pages of the final PDF were replaced by the original PDF pages themselves (`document_build/swap_original_pages.py`); the Word export is kept as `document_build/word_export_raw.pdf`.

---

## Part B. Content-stage changelog (earlier, unchanged)

Original text of the earlier `FINAL_REPORT_CHANGELOG.md`:

**Preserved exactly (Part 0).** Title page, candidate's declaration (including its original wording and signature image reference), certificate (Certificate No. MLRG/2026/CB/09, dated July 30, 2026, unmodified image), organizational personnel table, acknowledgment, student and mentor details. Not recreated, retyped into a new design, or corrected.

**Preserved with a status label.** Original Chapter 1 (organisation), Chapter 2 (responsibilities), Chapter 3 (architecture, tokens, anchoring, heads, loss), Chapter 4 (skills), Chapter 5 (conclusion).

**Corrected or qualified.**
| Original | Now |
|---|---|
| 17,996 records, 15,996/2,000 | Not found on disk; legacy files and closest processed file described; data are synthetic perturbations of public transcriptions; severity regex-derived, 96.1% one class |
| 7 custom tokens | 39 variant tokens in code; four of the seven named words not in the code's list |
| Warm-start anchors drd←pain etc. | Mechanism real; anchors are canonical Hinglish spellings |
| MLP heads (768→256→ReLU) | Single linear layers |
| 10 departments | 13 |
| 89.9% / 88.0% | Not reproducible; majority baseline gives 0.9559 severity accuracy; not used as results |
| "Robust low-latency routing baseline" | Removed as unsupported |

**Added.** Abstract; project-history lineage table; literature review; dataset methodology and quality limits; TF-IDF results; XLM-R experiment; two-track architecture with three diagrams; discussion, limitations, ethics, future work; references; evidence index.

**Editing.** Repetition removed; terms defined at first use; evidence, interpretation and plans separated; no personal anecdotes invented (Appendix B lists what the student must add); no AI-detector or evasion use.

**Flagged for the student (then).** Date inconsistency and declaration placeholder (still open); contents page not rebuilt (now done in Part A); diagrams as Mermaid text (now rendered in Part A); organisational statements not audited; unknown whether an earlier training log exists; reference 10, G24 and ESI co-authors unverified (still open).
