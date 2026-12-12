# Final Manuscript Changelog (2026-12-12)

Base documents (preserved unchanged): `MEDITRIAGEAI_RESEARCH_PAPER.md`, `MEDITRIAGEAI_RESEARCH_PAPER_REVISED.md`, `MEDITRIAGEAI_RESEARCH_PAPER_REVISED_v2_xlmr.md`.
New file: `final_package/MediTriageAI_Final_Research_Paper.md`.

| Area | Change | Reason |
|---|---|---|
| Title | "…Synthetic English–Hindi–Hinglish Dataset, a Shortcut Audit, and Exploratory TF-IDF and XLM-R Baselines" | Title now matches the contents, including the transformer run |
| Abstract | Rewritten to include XLM-R results, intervals, under-triage for both models, INSUFF→U1 finding, exposed partitions | Earlier abstract said no transformer was trained |
| Disclosure | Added AI-assistance and responsibility statement | Academic integrity |
| §1–§3 | New introduction, problem statement, motivation and objectives (previously compressed) | Requested structure; "understanding" not claimed as a goal |
| §4–§5 | Related work and gap kept, wording tightened; prior art explicitly not cited | Unverified sources not cited |
| §6 | Taxonomy section expanded; INSUFF/OOS policy explained | Needed for XLM-R class policy |
| §7 | Dataset methodology consolidated; "why synthetic" added | Requested explanation |
| §8 | Architecture updated: fine-tuned XLM-R is a separate experiment, not integrated; untrained Streamlit checkpoint distinguished | Avoid implying integration |
| §9 | TF-IDF baseline section (method, why, results) | Requested |
| §10 | NEW: XLM-R methodology; pretrained vs fine-tuned; frozen embeddings and CPU as constraints; duplicate-process incident | Requested; incident must be disclosed |
| §11 | NEW: results table with identical-record check; interval-overlap reasoning; CI-resampling discrepancy | Prevents superiority overclaim |
| §12 | NEW: error and under-triage analysis with definitions; INSUFF→U1 breakdown (3 families, 40 style variants) | New finding from saved predictions |
| §13–§16 | Discussion, limitations (13 items), ethics, conclusion rewritten; negative findings retained | Consistency with new experiment |
| References | Unchanged set (10), annotated with source type and verification state; no additions | No unverified new citations |
| Removed | "Submission-readiness note" and self-assessment phrases from the body (moved to checklist) | Not manuscript content |
| Numbers | Every figure re-checked against artifacts (matrix) | Accuracy |
| Not changed | Original data, results, checkpoints, earlier reports, institutional documents | Preservation |

Open items: reference 10 year/edition, G24 version, ESI co-authors; clean re-run of XLM-R; institutional template, declarations and older report.
