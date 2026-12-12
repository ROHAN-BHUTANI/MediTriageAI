# Revised Internship Report: Changelog

Files: `MediTriageAI_Final_Internship_Report.pdf` (17 pages) and `.docx`. Original: `original_report_backup/internship_report_ORIGINAL.pdf` (SHA-256 prefix 6f4a2654871f6841, unchanged).
No LaTeX source exists and no LaTeX compiler is installed, so the original PDF was the immutable reference.

## Preserved exactly (pixel-identical to the original, checked at 150 dpi)
Title page (p1), declaration (p2), certificate with image and signature (p4), personnel details (p5), acknowledgment (p6), Chapter 1 (p7). Internship dates, organisation, mentor and institutional details were not touched.
The DOCX carries these pages as lossless page images.

## Regenerated in the same style
- Contents (p3): same entries and organisation; page numbers updated; sub-sections 3.5-3.7 and References added.

## Technical sections changed
| Section | Change |
|---|---|
| Ch. 2 bullets | Data bullet no longer claims 17,996 logs; 13 classes; 39 tokens; dashboard not used in a completed run; one bullet added for the baseline and fine-tuning work. Dates sentence unchanged. |
| 3.1 | Fig. 3.1 kept unchanged as proposed/historical design; text lists the five differences found in the audit; original dual-head model separated from the current single-task experiments. |
| 3.2 | Legacy provenance (MTSamples-derived, regex severity), Table 3.1 of datasets, 39 tokens vs original 7 (3 overlap). |
| 3.3 | Mechanism confirmed; anchors are canonical Hinglish spellings, not pain/fever/breath. |
| 3.4 | 13 specialist classes, single linear heads, loss weights 1.0/1.2; 89.9% / 88.0% stated as not reproducible. |
| 3.5 (new) | TF-IDF and XLM-R experiments, Table 3.2, intervals, pipeline figure (Fig. 3.2). |
| 3.6 (new) | Two separate applications; Fig. 3.3 (Streamlit/HX prototype). |
| 3.7 (new) | Under-triage, 66 of 160 INSUFF predicted U1, one seed, duplicate-process disclosure, exposed partitions, no clinical claim. |
| Ch. 4 | Kept; two bullets reworded to match the experiments. |
| Ch. 5 | Technical conclusion rewritten; tone and structure kept. |
| References | New short list: Conneau et al. 2020 (XLM-R), Pedregosa et al. 2011 (scikit-learn). |

## Page changes
Original 12 pages -> 17 pages (+5: sections 3.5-3.7, two figures, references).
