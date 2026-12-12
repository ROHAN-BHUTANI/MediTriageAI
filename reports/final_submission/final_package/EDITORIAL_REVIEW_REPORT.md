# Editorial Review Report (2026-12-12)

## Scope and what this review is
An editorial and accuracy review of the manuscript and project documents. It is **not** an attempt to defeat plagiarism or AI-detection software, and no detector, humanizer or external service was used or consulted. No score, "human-ness" percentage or Turnitin outcome is promised or implied. Text that the student cannot explain will not survive an oral examination whatever its wording, so the real safeguard is understanding (see `STRICT_EVALUATOR_QA.md`).

**AI-assistance disclosure.** The project code, analysis and drafts were produced with AI assistance. Check your institution's rules and declare this as required. I did not alter or invent any declaration, certificate, signature or approval, and none exists in the project folder.

## The older research report
Not provided in this session. Candidate files exist in the student's Downloads folder (hashed only, not opened; see `ORIGINAL_INVENTORY_AND_HASHES.md`), including a "MediTriageAI Research…" PDF dated 10 Dec, a "Major Project Progress Report" and a "GUIDELINES FOR THE REPORT PREPARATION" PDF. **Consequences:** (1) institutional section order, cover pages, declaration/certificate pages and formatting were not applied; (2) nothing from the older report was imported; (3) the final manuscript is a Markdown file ready to be moved into the institutional template. Please tell me which file is the older report and whether I may read it, and I will map its history and structure into the manuscript.

## What was checked
- Every numerical statement in the final manuscript against `results.json`, `metrics_{dev,eval}.json`, saved predictions and `config.json` (see `CLAIMS_AND_EVIDENCE_MATRIX.md`).
- The 18 requested sections are all present (Abstract; Introduction; Problem statement; Motivation and objectives; Related work; Research gap; Clinical standards and taxonomy; Dataset methodology; Architecture; TF-IDF; XLM-R; Results; Error and under-triage; Discussion; Limitations; Ethics; Conclusion; References).
- The "why" questions you listed are answered in the text: difficulty of the task (§1), why synthetic data (§7), why not clinically validated (§6–7, 14), why TF-IDF (§9), why XLM-R (§10), why frozen embeddings (§10), why CPU (§10), duplicate-process meaning (§10), why overlapping intervals block a superiority claim (§11), why INSUFF→U1 matters (§12), why cross-language generalisation is unestablished (§12–13).

## Findings that changed the manuscript
1. **INSUFF→U1 was analysed, not just quoted.** The 66 errors come from only three INSUFF families; 40 are third-person style counterfactuals. This links the new result to the earlier shortcut audit. It is reported as a pattern consistent with the observer-wording shortcut, not as a proven cause.
2. **Confidence-interval discrepancy.** TF-IDF intervals in `results.json` and in the XLM-R comparison files differ by up to about 0.02 (different resampling random states). Both are disclosed; the point estimates are identical.
3. **Old sections contradicted the new experiment.** Earlier text said no transformer was trained ("no multilingual transformer was trained or evaluated"). Rewritten to separate (a) the untrained Streamlit checkpoint, (b) the separate fine-tuned research run, and (c) the fact that the latter is not integrated.
4. **Embedding freeze and CPU framed as constraints, not design.**
5. **The duplicate-process incident is stated in the main text**, not only in an appendix.

## Prose changes (genuine editing, not disguise)
- Opening paragraphs rewritten to state the research question directly; generic framing removed.
- Long, multi-clause sentences split; abbreviations and terms (TF-IDF, pretraining, fine-tuning, macro-F1, under-triage, family-level bootstrap) defined at first use.
- Evidence, interpretation and plans are separated by section: results (§9, §11–12), interpretation (§13), plans (§16).
- Repetition of the limitations paragraph reduced; the full list is kept once (§14), with short references elsewhere.
- Marketing-style phrases and "defensible" self-assessments removed from the manuscript body.
- I did not add errors, anecdotes, invented first-person experiences or fake citations. First person appears only for factual procedural statements (the process I stopped).

## Residual editorial risks
- **Voice uniformity.** Technical documents in `reports/final_submission/` share a compact, bullet-heavy style. The student should read the final paper aloud, change anything that does not sound like their own explanation, and add their own account of design decisions that only they know (why this project, what they found hardest). Do not copy invented anecdotes.
- **Literature section is thin** (see `FINAL_LITERATURE_REVIEW_AUDIT.md`).
- **Redundant documents.** `reports/final_submission/` contains several overlapping reports (e.g., `FINAL_*`, `XLMR_*`, `PROJECT_*`). The final package indexes the current ones; submitting everything risks contradictions with older, superseded files.
- **Reference 10, G24 version and ESI authors remain unverified.**

## Documents rewritten or created in this stage
See `FINAL_MANUSCRIPT_CHANGELOG.md`.
