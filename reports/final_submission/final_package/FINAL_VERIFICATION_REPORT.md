# Final Verification Report (12 December 2026)

| Check | Result |
|---|---|
| Original PDF unchanged | SHA-256 prefix 6f4a2654871f6841, identical to backup in `original_report_backup/` |
| Preserved pages (title, declaration, certificate, personnel, acknowledgment, Chapter 1) | Pixel-identical to original at 150 dpi (pages 1, 2, 4, 5, 6, 7 of the revised PDF) |
| Certificate image in DOCX | Byte-identical to the lossless render of original page 4 |
| Internship dates sentence | Kept exactly in Chapter 2 |
| Revised report PDF | 17 pages, renders; contents page numbers match actual pages |
| Deck | 16 slides built; exported to PNG through PowerPoint and viewed; speaker notes on every slide |
| Diagrams | 5 `.drawio` files parse as valid XML; 5 PNG exports present and viewed |
| Existing tests | `pytest tests/test_prototype_demo.py tests/test_prototype_safety.py tests/test_hx_pilot.py tests/test_hx_gate4b.py`: 33 passed |
| Streamlit start | `/_stcore/health` returned 200 on localhost:8791; stopped by PID |
| FastAPI start | `GET /api/health` returned 200 `{"ok":true}` on 127.0.0.1:8000; stopped by PID |
| `scripts/pipeline_demo.py` | ran; prints a prediction (untrained checkpoint, mechanics only) |
| Metric consistency (`verify_consistency.py`) | report, deck and viva notes all contain the same values as `metrics_*.json`: CONSISTENT |
| Demo cases | Chest pain: red flag shown, baseline U3 (under-triage example); Hinglish chest pain + breathing: two red flags, baseline abstains; vague text: INSUFF 0.846 |

## Known limits
- No LaTeX source or compiler exists, so the report revision is a controlled page-level edit, not a recompile. DOCX carries the preserved pages as images.
- The diagram PNGs are rendered by `diagrams/make_diagrams.py` from the same geometry as the `.drawio` files; draw.io Desktop is not installed, so the PNGs were not exported by draw.io. Open the `.drawio` files in diagrams.net to edit.
- Deck was viewed as slide images only; it was not rehearsed on a projector. Some diagram slides are dense: the PNG/drawio files are the legible versions.
- Fine-tuned XLM-R results were not re-run (as instructed); they come from the saved metrics JSON.
- Nothing was committed or pushed. No files were deleted or moved.

---
# Viva closure addendum (12 December 2026)
| Item | Result |
|---|---|
| Slides 10 and 13 | Rebuilt as native large-text cards (8-step pipeline; two-track comparison). Same order, same facts; viewed after export. Previous deck kept in `previous_versions/MediTriageAI_Final_Viva_Presentation_v1_before_closure.pptx` |
| Level 2 (19) and Level 3 (15) answers | Every answer has Spoken, Technical, Source, Follow-up; every code path cited was checked to exist (`verify_consistency.py`) |
| Scripts vs report | Cross-reference table appended to `viva_preparation/SPEAKING_SCRIPTS.md`; no mismatch found |
| Limitation page | `viva_preparation/WHAT_TO_SAY_IF_EVALUATOR_IDENTIFIES_A_LIMITATION.md` (9 limitations) |
| Setup checklist | `FINAL_SETUP_CHECKLIST.md`. Finding: `prototype/engine.py` loads the xlm-roberta-base tokenizer with `local_files_only=True`, so a new machine needs one online download for the XLM-R tabs; Track B cannot run elsewhere (credentialed-derived local artifacts) |
| Metric and model-description consistency | Report, deck and viva notes agree on all values in `metrics_*.json`, parameter counts, seed, epochs, frozen embeddings, 66 of 160, duplicate-process disclosure. TF-IDF dev under-triage (27.9%) appears in deck and viva notes, not in the report (report tables only eval); not a conflict |
| Constraints | No deletion, retraining, commit or push |
