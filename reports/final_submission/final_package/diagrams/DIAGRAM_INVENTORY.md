# Diagram inventory

**Single PDF for submission:** [`../MediTriageAI_Complete_Architecture_Diagrams.pdf`](../MediTriageAI_Complete_Architecture_Diagrams.pdf) (12 pages: cover, contents and all 10 diagrams, each with a short explanation). It is drawn directly from the `.drawio` XML by `render_drawio_pdf.py` and is **not a draw.io export**; arrows are re-routed by a simple rule and may differ slightly from draw.io's own routing. The `.drawio` files remain the editable source. Regenerate it with `python render_drawio_pdf.py` in this folder.

Each diagram has an editable `.drawio` file (open it at https://app.diagrams.net or in draw.io Desktop) and a matching `.png` preview.

**How they are made.** `make_diagrams.py` holds one description of every diagram and writes both the `.drawio` XML and the PNG from it, so the two always show the same boxes and arrows. In draw.io the arrows are re-routed automatically, so they may look slightly different from the PNG. draw.io Desktop is not installed on this machine, so the PNGs were drawn by the script and were **not** exported by draw.io itself. `validate_drawio.py` checks every `.drawio` file (valid XML, unique ids, no dangling arrows, no overlapping boxes, PNG present). To edit a diagram, open the `.drawio` file, change it, and export a new PNG from draw.io; if you change `make_diagrams.py` instead, run `python make_diagrams.py` and then `python validate_drawio.py`.

| Diagram (editable source / preview) | Purpose | Status |
|---|---|---|
| `OVERALL_SYSTEM_ARCHITECTURE` | The whole project on one page: offline research pipeline, Track A, Track B | Current |
| `STREAMLIT_PROTOTYPE_ARCHITECTURE` | Track A modules and files, including the response explanation layer | Current |
| `FASTAPI_REACT_ARCHITECTURE` | Track B (English emergency-department app, separate from Track A) | Current |
| `DATA_PREPARATION_WORKFLOW` | How the synthetic HX dataset and split S2 are made | Current |
| `TFIDF_XLMR_EXPERIMENT_WORKFLOW` | TF-IDF baseline and XLM-R training and evaluation, with results and limits | Current |
| `XLMR_TRAINING_PIPELINE` | Detail of the XLM-R fine-tuning run | Current |
| `RESPONSE_ENHANCEMENT_ARCHITECTURE` | AI-assisted Response Explanation layer, separate from the classifier | Current |
| `REQUEST_TO_RESPONSE_WORKFLOW` | Step by step: what happens when a user submits a complaint (Track A) | Current |
| `MEDITRIAGEAI_HX_ACTUAL_ARCHITECTURE` | Earlier flow view of Track A (before the response layer was added) | Current but partly superseded by the Streamlit and request-flow diagrams |
| `ORIGINAL_PROPOSED_ARCHITECTURE` | The architecture proposed in the original report (Fig. 3.1) | **Proposed / historical, not the implementation** |

Older diagrams elsewhere in the repository (`paper_artifacts/diagrams/*.png` for the TriageSafe paper, `document_build/mermaid_sources/` for the superseded 36-page report) are historical and are not part of the final package.
