# Final Document Verification (2026-12-12)

Files checked: `FINAL_INTERNSHIP_PROJECT_REPORT.docx` and `FINAL_INTERNSHIP_PROJECT_REPORT.pdf` in this folder. Checks were run by `document_build/verify_document.py` (raw results: `document_build/verification_results.json`, `verification_figure_contexts.json`) plus visual inspection of rendered pages. Result key: PASS / PASS with note / OPEN (needs the student).

## 1. Original and official material
| Check | Result |
|---|---|
| Original PDF `internship_report (3).pdf` unchanged (SHA-256 prefix `6f4a2654871f6841` before and after) | PASS |
| Original pages 1, 2, 4, 5, 6 appear in the final PDF as pages 1, 2, 4, 5, 6. Each final page renders pixel-for-pixel identical to the original page (160 dpi) and has identical extracted text | PASS |
| Same five pages in the DOCX are images rendered from the original PDF. The render is reproducible (fresh render equals the stored image) and the image bytes inside the DOCX equal the stored images | PASS |
| Certificate (Certificate No. MLRG/2026/CB/09, dated July 30, 2026, mentor signature) and personnel table: reproduced only as the original page, nothing retyped | PASS |
| Original Fig. 3.1 (Figure 6.4) equals the image embedded in the original PDF and the unmodified extract file | PASS |
| Original p. 3 (old contents) replaced by a new contents page, and the page says so | PASS with note: a deliberate change to non-official material |
| Dates, declaration wording and title: not changed, flagged on the document-status page (Table S.1, 7 items) and in Appendix C.1 | PASS. The items themselves are **OPEN** |

## 2. DOCX and PDF content parity
| Check | Result |
|---|---|
| Both files come from one source: the PDF was exported from the DOCX by Word | PASS |
| 506 DOCX paragraphs and table cells compared with the PDF text (whitespace-insensitive; contents entries compared without page numbers) | PASS: 505 found; 1 paragraph is split by a page break (running header and page number fall inside it) and its text is present on the two pages |
| Same page structure: 4 DOCX sections; 13 tables; 10 pictures (5 original pages, original Fig. 3.1, four redrawn diagrams) | PASS |
| Word counts differ only by extraction artefacts (contents page numbers joined to titles in the DOCX; list numbers separated in the PDF) | PASS with note |
| The five front-matter PDF pages are the original PDF pages, while the DOCX holds lossless images of the same pages. Word's own export had JPEG-compressed two of them, so they were swapped for the originals | PASS with note: content identical; representation differs |

## 3. Layout, numbering and contents page
| Check | Result |
|---|---|
| 36 PDF pages: 6 unnumbered front-matter pages, then body pages numbered 1 to 30 in sequence | PASS |
| Contents page: 47 entries (two levels). Every entry's page number matches the page where its heading is printed | PASS |
| Contents entries are clickable links in the PDF (47 links); the PDF outline has 47 bookmarks | PASS |
| No blank pages. One page is a full-width figure (Figure 6.2) | PASS |
| No text outside the page margins on body pages | PASS |
| Tables: header row repeats and rows do not split across pages; long tables (Tables 3.2, 6.1, C.2) continue correctly | PASS (visual) |
| Appendix C.2 audit table starts on a new page, so its header row is not left alone at the bottom of a page | PASS |
| In the DOCX the contents is a live Word field. If it is opened with other fonts or edited, select all and press F9 to refresh page numbers | PASS with note |

## 4. Equations and diagrams
| Check | Result |
|---|---|
| Equations (5.1) to (5.5) present, numbered, subscripts and symbols rendered (visual check of the page) | PASS with note: typeset as formatted text (Cambria Math), not as editable Word equation objects |
| Figures 3.2, 6.1, 6.2, 6.3 are rendered images with captions; text in each box is legible at print size | PASS (visual) |
| Figure content matches the implementation as audited (Track A/B, untrained step-0 checkpoint for `engine.py`, experiment not integrated, 85,650,439 of 278,049,031 trainable parameters) | PASS |
| Figures are images, so they are not searchable text; each has alt text in the DOCX | PASS with note |

## 5. Claims and safety wording
| Check | Result |
|---|---|
| The figures 89.9% and 88.0%: 22 mentions on 9 PDF pages. Every one is a quotation of the original claim or part of the audit and is marked unverified, not reproducible or not used. None is presented as a result | PASS |
| Proposed, implemented, experimental and current components separated (Chapter 3; Table 6.1) | PASS |
| XLM-R section: CPU, frozen embeddings, 85,650,439 trainable parameters, epoch 3, macro-F1 0.525 / 0.625 with overlapping intervals, under-triage, 66 of 160 INSUFF predicted U1, duplicate-process incident, single seed | PASS (numbers copied from the content stage, which was checked against saved metric files) |
| No claim of clinical validity, deployment readiness, generalisation, native-speaker or clinician review | PASS |
| No personal experiences, dates, approvals or internship activities added | PASS |
| References: verification tag after every entry; [10] tagged UNVERIFIED; G24 version and further authors of [5] tagged | PASS. Items **OPEN** for the student |

## 6. Repository safety
| Check | Result |
|---|---|
| `git status`: only ` M README.md` among tracked files (earlier intentional change); `git stash list` empty; HEAD still `f22047c` | PASS: nothing committed, pushed or discarded |
| Intermediate artifacts kept in `document_build/` (scripts, assets, intermediate DOCX and PDF versions, Mermaid sources). Previous changelog preserved in `previous_versions/` | PASS |
| Two throw-away test files made while debugging Word start-up were removed (`bis_*.docx`, `v_*.docx`, `tiny_test.docx`, lock file) | Disclosed |

## 7. Not verified
- The DOCX was verified through Word's own PDF export and file inspection, not by opening it in other word processors (LibreOffice, Google Docs); layout may differ there.
- Visual checks were done at reduced resolution for most pages; the facsimile pages were checked pixel by pixel.
- The accuracy of the technical numbers rests on the content-stage audit; this stage did not re-run any experiment.
- Spelling and style were not reviewed by a human reader.

## 8. Open items for the student or institution
1. Confirm the internship period (1 June to 15 July 2026 versus 15 June to 30 July 2026; certificate dated 30 July 2026).
2. Confirm the declaration wording ("Company Name", "shall be carried out") and the title "Industrial Interaction Report" versus the internship certificate.
3. Add an AI-assistance declaration if the institution requires one, in your own words.
4. Add your personal contributions in your own words (Appendix B).
5. Resolve or remove reference [10]; confirm the G24 version and the further authors of [5].
6. Supply a training log for the original 89.9% / 88.0% claim only if one exists; otherwise leave it out.
