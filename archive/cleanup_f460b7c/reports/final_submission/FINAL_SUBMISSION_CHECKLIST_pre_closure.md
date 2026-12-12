# Final Submission Checklist and Decisions (2026-12-12)

## A. Consistency audit (paper / architecture / README / prototype / demo)
| Artefact | Describes which system | Consistent with final package? |
|---|---|---|
| `MEDITRIAGEAI_RESEARCH_PAPER_REVISED.md`, `SYSTEM_ARCHITECTURE.md`, `API_DOCUMENTATION.md`, `PROTOTYPE_STATUS.md`, `DEMO_SCRIPT.md`, `PROJECT_PRESENTATION_OUTLINE.md` | A (HX Streamlit) and B (FastAPI+React) kept separate | **Yes** (corrected in this audit where needed) |
| `README.md` (root) | **Only TriageSafe (track B)**; no mention of HX or Prototype A; still says "sealed MIMIC test" although the Phase 7F/7G audits found all partitions exposed | **No – do not present as the project README** without a note |
| `DEMO_README.md` | legacy Prototype A (untrained checkpoint, label-audit story); no mention of red-flag screen or HX baseline | **Partly stale** |
| `presentation/MediTriageAI_Committee_Presentation.pptx` (14 slides) | **legacy lineage**: MTSamples + synthetic Hinglish, regex urgency labels, TF-IDF baselines 0.248, normalisation experiment | **Inconsistent** with the paper (no HX dataset, S2 results, red-flag screen or under-triage findings) |
| Root `SYSTEM_ARCHITECTURE.md`, `PROJECT_STATUS.md`, `DEPLOYMENT.md`, `API_REFERENCE.md` | generic multi-task trainer / `scripts/serve_api.py`; "fully operational DDP training" etc. | stale/generic; do not use as evidence of a trained system |
| Gate 2 Source Register S5/S6 | mislabels two Zachariasse papers | known error; left unedited (history) |

## B. Decisions
1. **Can the prototype be demonstrated?** **Yes** (Prototype A), with the presenter cautions in `FINAL_DEMO_READINESS.md`. Prototype B only as a separate English extra.
2. **Can the architecture be presented?** **Yes**, using `SYSTEM_ARCHITECTURE.md` (two separate tracks; no database; no cloud; no auth). Not the root `SYSTEM_ARCHITECTURE.md`.
3. **Can the preliminary baseline results be reported?** **Yes**, as exploratory diagnostics on exposed, synthetic partitions with family-level CIs; all numbers independently reproduced. Report both TF-IDF variants and the under-triage rates; never as evidence of understanding or safety.
4. **Is the manuscript defensible as a preliminary methodology/system study?** **Yes, the revised copy**, with its limitations retained. No as an experimental or clinical study.
5. **Limitations that must appear in the abstract and conclusion:** synthetic AI-authored data with lexicon-derived labels; no clinician review; no native-speaker review; all partitions exposed (no sealed test); weak baseline with substantial under-triage; XLM-R checkpoint untrained and no multilingual transformer evaluated; no demonstrated cross-language generalisation or clinical safety. (All now present in the revised copy.)
6. **Must not be claimed in the presentation:** clinical validation or safety; that it triages patients or replaces a clinician; that labels are clinician-reviewed; that Hindi/Hinglish text is native-validated; that a multilingual transformer was trained or that 89.9% / 88.0% were achieved; that there is a sealed test set; cross-language generalisation or consistency-learning (H1) benefit; novelty; that the FastAPI app handles Hindi/Hinglish by inference; that A and B are one trained system; that the red-flag screen is machine learning or validated.
7. **Mandatory before submission:**
   - [ ] Submit `MEDITRIAGEAI_RESEARCH_PAPER_REVISED.md` (not the original); open primary pages for references 4–10 and fill author lists (`FINAL_CITATION_AUDIT.md`).
   - [ ] Fix the slide deck: either present from `PROJECT_PRESENTATION_OUTLINE.md` or update the deck so it matches the paper (HX dataset, S2 results, under-triage, red-flag screen, two tracks). Do not present the legacy deck's story as the current project.
   - [ ] Amend `DEMO_SCRIPT.md` with the four presenter cautions in `FINAL_DEMO_READINESS.md` §2/§4.
   - [ ] Add a short note to the root `README.md`/`DEMO_README.md` pointing to `reports/final_submission/` (or tell the examiner which documents are current).
   - [ ] Start the prototype 10 minutes early; keep CLI and screenshots as backup.
   - [ ] Re-run `python -m pytest tests/test_prototype_demo.py tests/test_prototype_safety.py tests/test_hx_pilot.py tests/test_hx_gate4b.py -q` on the demo machine (33 passed here).
   - [ ] Confirm nothing is committed/pushed unintentionally (all new work is untracked; decide deliberately whether to commit).
   Optional: confirm G24 version and the NHSRC document year.

## C. Verification log of this audit
Metrics recomputed independently (inference only; no training); checkpoint status read from the file (epoch 0, step 0, base backbone, SHA matches); three citations opened at primary records; four demo cases + disagreement executed against the real app; original paper unchanged; no data or reports deleted; nothing committed or pushed; no servers left running.

## D. Verdict
**Ready to demonstrate and to submit as a preliminary, honestly bounded methodology/system report — conditional on the mandatory items above (mainly: use the revised paper, verify references 4–10, and align the slide deck).** Not ready, and must not be presented, as a validated or trained multilingual triage system.
