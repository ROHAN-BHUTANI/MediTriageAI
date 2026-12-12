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

---

# E. CLOSURE UPDATE (2026-12-14) – supersedes sections A, B7 and D where they differ

## E1. Closure items
| Item | Status |
|---|---|
| Root `README.md` rewritten (both tracks, actual TF-IDF baseline, XLM-R untrained, no sealed-test or clinical claims, launch/test commands); old copy in `docs/legacy/README_TriageSafe_pre_closure.md` | **Done** |
| `DEMO_README.md` rewritten (five tested cases, disagreement script, which model is trained); old copy in `docs/legacy/DEMO_README_pre_closure.md` | **Done** |
| New 14-slide deck `MediTriageAI_Final_Presentation.pptx` (built by `build_final_deck.py` from `experiments/results.json`; rendered and visually checked; numbers cross-checked against the confusion matrix and `DATASET_AND_METHODOLOGY.md`); legacy deck untouched | **Done** |
| `DEMO_SCRIPT.md` presenter cautions added (nine items); old copy `DEMO_SCRIPT_pre_closure.md` | **Done** |
| Citations 4–10 opened at primary records (`FINAL_CITATION_AUDIT.md`, closure section); revised paper updated, † marks removed | **Done, with 3 residual unverified details** (below) |
| Consistency check across revised paper, README, DEMO_README, deck, architecture, demo script, results | **Done** – no contradictions found (all say: synthetic data, TF-IDF only trained HX model, XLM-R untrained, rule-based red flag, exposed partitions, two separate tracks) |

## E2. Remaining mandatory corrections (small)
1. **Ref 10 (NHSRC/MoHFW guidelines):** year/edition unverified (PDF unreadable). Confirm on the document's cover page or cite as "undated".
2. **Ref 4 (ACEM G24):** version unverified (policy site returns 404; triage page links the July 2016 v04). Confirm or cite only P06 v5.
3. **Ref 5 (ESI v4):** only the first author (Gilboy N) is confirmed from the GovInfo record; confirm the remaining authors from the PDF or cite as "Gilboy N, et al."
4. Submit the **revised** paper (`MEDITRIAGEAI_RESEARCH_PAPER_REVISED.md`), not the original, and present from the **new** deck.
5. The original paper `MEDITRIAGEAI_RESEARCH_PAPER.md` and `PROJECT_PRESENTATION_OUTLINE.md` (12-point outline) are retained as history; the outline predates the 14-slide deck.

## E3. Residual limits (unchanged, must stay disclosed)
Synthetic AI-authored data; lexicon-derived labels; no clinician or native-speaker review; all partitions exposed (no sealed test set); weak baseline (28–36% of urgent documents under-triaged); XLM-R untrained; no cross-language generalisation, H1 result, or novelty claim; red-flag screen not validated. Stale root docs (`SYSTEM_ARCHITECTURE.md`, `PROJECT_STATUS.md`, `DEPLOYMENT.md`, `API_REFERENCE.md`) remain generic/legacy and are not part of the submission.

## E4. Closure verification
33 tests passed (`tests/test_prototype_demo.py`, `test_prototype_safety.py`, `test_hx_pilot.py`, `test_hx_gate4b.py`); `git stash list` empty; only tracked-file modification is the intended `README.md` rewrite; no data, checkpoints, results or reports deleted; no training, dataset generation, commit or push; no servers left running.

## E5. Final verdict
- **Ready to demonstrate?** Yes (Track A Research demo tab; follow `DEMO_SCRIPT.md` cautions).
- **Ready to submit as a preliminary project/research report?** Yes, with the three residual reference details noted or flagged.
- **Not ready** and must not be presented as a validated, clinically safe or trained multilingual triage system.

---

# F. FINAL ACADEMIC QUALITY STAGE (2026-12-12) – supersedes earlier sections where they differ

## F1. What changed
- XLM-R-base fine-tuned research run added (separate from both apps; not integrated). Documents updated: README, DEMO_README, DEMO_SCRIPT, SYSTEM_ARCHITECTURE, TECHNOLOGY_JUSTIFICATION, DATASET_AND_METHODOLOGY, EXPERIMENTAL_RESULTS, RESEARCH_LIMITATIONS, SETUP_AND_RUN_GUIDE (pre-update copies in `final_package/previous_versions/`).
- New final manuscript `final_package/MediTriageAI_Final_Research_Paper.md` (supersedes `MEDITRIAGEAI_RESEARCH_PAPER_REVISED*.md`, which are kept).
- New deck `MediTriageAI_Final_Presentation_v2_xlmr.pptx` (16 slides; supersedes the 14-slide `MediTriageAI_Final_Presentation.pptx`, kept).
- New: evidence matrix, literature audit, editorial report, changelog, data card, strict evaluator Q&A, inventory with hashes.

## F2. Mandatory before submission
1. Provide the older research report and the institutional guidelines; adapt the manuscript to the institutional template, cover page, certificate/declaration pages (none were created or edited).
2. Add your institution's AI-assistance declaration if required.
3. Resolve or flag reference 10 (year/edition), G24 version, ESI co-authors.
4. Read the paper and Q&A aloud; rewrite passages you cannot explain in your own words.
5. Decide whether to repeat the XLM-R run cleanly (single launch; ideally unfrozen embeddings and several seeds); until then state the duplicate-process incident.
6. Submit the current files listed in `final_package/FINAL_PACKAGE_INDEX.md`, not superseded copies.

## F3. Current decisions
- Ready to demonstrate (Track A, Research demo tab): yes.
- Ready to submit as a preliminary report: yes, once items 1–3 above are handled.
- Must not be claimed: clinical validity/safety; XLM-R superiority (intervals overlap); app uses fine-tuned XLM-R; cross-language generalisation; H1; sealed test; native-speaker or clinician review.

