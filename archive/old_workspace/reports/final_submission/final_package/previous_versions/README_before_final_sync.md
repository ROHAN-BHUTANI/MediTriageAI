# MediTriageAI

> **Research prototype and preliminary study. Not a medical device. Not clinically validated. Not for patient care.**
> It does not replace a clinician or an emergency assessment. If someone may be in an emergency (India: **112**), contact emergency services; do not use this software.

**Current submission documents:** `reports/final_submission/` (start with `FINAL_SUBMISSION_CHECKLIST.md`). The paper to read is `MEDITRIAGEAI_RESEARCH_PAPER_REVISED.md`. The previous README is preserved at `docs/legacy/README_TriageSafe_pre_closure.md`.

## 1. Objectives
1. Build and audit a **synthetic multilingual** triage-text resource (English, Hindi in Devanagari, Romanized Hindi, Hinglish) with scenario-linked variants.
2. Measure honestly what simple models can and cannot learn from it, including shortcuts and **under-triage**.
3. Provide a **research demonstration** that shows input validation, a rule-based emergency red-flag screen, a small trained baseline, and transformer inference mechanics, with clear disclaimers.

## 2. The repository holds two separate application tracks (they are not one model)
| | **Track A — HX Streamlit research prototype** | **Track B — FastAPI + React English ED application** |
|---|---|---|
| Entry point | `prototype/app.py` | `dashboard/api.py` + `frontend/` |
| Data | MEDiTRIAGEAI-HX: **synthetic**, AI-authored; 4 language forms | English emergency-department chief complaints + vitals (credentialed MIMIC-IV-ED; derived artifacts stay local in `data/dashboard/`, git-ignored) |
| Trained model | **TF-IDF + logistic regression** on HX (S2 train families); this is the only trained HX model | LightGBM on TF-IDF, multilingual-MiniLM retrieval features and vitals, with a conformal threshold |
| Labels | HX urgency U1–U5 + flags, 13 specialist groups (rule-derived from an authored lexicon; no clinician review) | ESI 1–5 (nurse-assigned) |
| Emergency screen | **Rule-based keyword red-flag screen** (not ML, not validated) | none |
| Transformer | XLM-R dual-head checkpoint is **UNTRAINED** (epoch 0, global step 0, backbone `xlm-roberta-base`); shown only to demonstrate tokenisation and inference mechanics | none |
| Hindi/Hinglish | accepted as input; baseline is bag-of-words | **lexical re-rendering of the English input**, not multilingual inference |
| Needs | `prototype/artifacts/hx_tfidf_baseline.joblib` (rebuildable), 1 GB checkpoint for the transformer tabs | local `data/dashboard/{model.txt,meta.pkl}` (credentialed-data derivatives) |
There is no database, authentication or cloud deployment in either track.

## 3. Dataset methodology (HX, synthetic)
Authored lexicon of concept families (86) → seeded generator → scenario specification → label assigned from the specification **before** wording → four language renderings. Versions: v1.0 (367 scenarios, 1,468 texts), v1.1 (+independent phrasing), v1.2 (+style counterfactuals). Split S2 is by concept family (45/16/25 families train/dev/eval). Audits found strong authoring shortcuts (e.g. observer wording marked the most urgent class in 85% of v1.0 texts). Details: `reports/final_submission/DATASET_AND_METHODOLOGY.md`, `reports/dataset_rebuild/`.

## 4. Actual baseline (exploratory; synthetic data; exposed partitions)
Fixed word TF-IDF + logistic regression trained on S2 train; urgency macro-F1 **0.489 (dev), 0.537 (eval)**, majority 0.096/0.054, structure-only 0.264/0.282, label-permuted 0.158/0.120; specialist macro-F1 0.094/0.169. About **28–36% of truly urgent (U1/U2) synthetic documents were predicted less urgent**. Bootstrap CIs are over 16–25 families and wide. Full tables: `reports/final_submission/EXPERIMENTAL_RESULTS.md`. These numbers are not evidence of clinical or cross-language understanding.

## 5. Research limitations (read before citing anything)
- Data are synthetic and AI-authored; labels come from the same lexicon that generated the text.
- **No clinician review. No native-speaker review.** Automated checks only.
- **All evaluation partitions are exposed** (inspected during review). There is **no sealed test set**.
- Only 86 concept families (2–7 families behind each urgent class in evaluation).
- The XLM-R checkpoint **used by the Streamlit app is untrained** (step 0). A separate exploratory fine-tuned `xlm-roberta-base` run exists (see below); it is single-seed, CPU-only, has frozen word embeddings, is not integrated into any app, and shows no statistically established advantage over TF-IDF. The consistency-learning hypothesis (H1) is untested.
- Cross-language generalisation, clinical safety and novelty are **not** demonstrated.
- The red-flag keyword screen is small and unvalidated; the classifier can under-triage. See `reports/final_submission/RESEARCH_LIMITATIONS.md`.

## 6. Installation
Windows, PowerShell, repo root, system Python 3.12 (not `.venv`):
```powershell
python -m pip install -r requirements.txt
```
Node is only needed to rebuild the React app (a built `frontend/dist` exists): `cd frontend; npm install; npm run build`. Do not use port 8765 (another app).

## 7. Launch
Track A (recommended demo; open http://localhost:8791):
```powershell
python -m streamlit run prototype/app.py --server.port 8791 --server.address localhost --server.headless true
```
If the baseline artifact is missing, rebuild it (fixed seed, a few seconds):
```powershell
python scripts/hx/exp_baselines_s2.py
```
Track B (needs the local artifacts; open http://127.0.0.1:8000):
```powershell
python -m uvicorn dashboard.api:app --host 127.0.0.1 --port 8000
```
Command-line inference (transformer mechanics, untrained):
```powershell
python scripts/pipeline_demo.py "Mera bhut dard ho raha hai aur bukhar bhi hai"
```

## 8. Tests
```powershell
python -m pytest tests/test_prototype_demo.py tests/test_prototype_safety.py tests/test_hx_pilot.py tests/test_hx_gate4b.py -q
```
(33 passed at the time of submission.)

## 9. Data and safety rules
Use synthetic or illustrative text only. Credentialed data (MIMIC-IV-ED, MC-MED) and anything derived from it stay on the local machine and must not be uploaded or pasted into external services (PhysioNet DUA). The optional external AI layer is off unless you set `MEDITRIAGE_AI_API_KEY` yourself. Track B's voice-dictation button uses the browser speech service; do not use it.

## 10. Legacy material
Earlier phases (MTSamples regex-labelled data, 13-dataset reconstruction, `meditriage/`, `src/` trainer, old deck `presentation/MediTriageAI_Committee_Presentation.pptx`) are kept for history and describe a **different, superseded** project state (heuristic labels, ~96% one class, unrecoverable original checkpoint). Their claims, including 89.9% / 88.0%, are unverified and must not be cited. Generic root documents `SYSTEM_ARCHITECTURE.md`, `PROJECT_STATUS.md`, `DEPLOYMENT.md` and `API_REFERENCE.md` describe the older trainer framework; the current architecture is `reports/final_submission/SYSTEM_ARCHITECTURE.md`.

## 11. Citation / licence
See `CITATION.cff` and `LICENSE`. MIMIC-IV-ED is under the PhysioNet Credentialed Health Data License.

## Exploratory XLM-R-base experiment (separate from both apps)
- What: pretrained `xlm-roberta-base` fine-tuned (not from scratch) for 7-class urgency (U1–U5, INSUFF, OOS) on HX v1.2, S2 train partition; checkpoint chosen on dev; eval scored once. Word-embedding matrix frozen (85.65 M of 278.05 M parameters trained), CPU only, one seed, 3 epochs.
- Results (macro-F1, present classes): dev 0.525 vs TF-IDF 0.489; eval 0.625 vs 0.537; 95% family-level intervals overlap. Under-triage of urgent documents: 21.5% dev / 30.0% eval. 66 of 160 INSUFF eval documents were predicted U1 (three families, mostly third-person wording).
- Caveats: exposed partitions; synthetic AI-authored data; duplicate-process launch incident; no cross-language transfer test; no H1.
- Files: `reports/final_submission/XLMR_*.md`, `results/xlmr_base_hx_urgency/`, `scripts/xlmr/`.
- Run (about 35 minutes on CPU; pass `--out <new dir>` to avoid overwriting the saved run, and never start two trainings at once): `python scripts/xlmr/train_xlmr.py`, then `python scripts/xlmr/eval_xlmr.py dev` and `... eval` (eval refuses a second run).
- **Streamlit still loads the untrained checkpoint `results/xlm_roberta_large/checkpoint.pt`.**
- Current final paper and documents: `reports/final_submission/final_package/`.

## Final submission files (14 December 2026)
All in `reports/final_submission/final_package/`:
- Revised internship report: `MediTriageAI_Final_Internship_Report.pdf` / `.docx` (original 12-page report preserved; changes in `REVISED_REPORT_CHANGELOG.md`; original backup in `original_report_backup/`).
- Viva deck: `MediTriageAI_Final_Viva_Presentation.pptx` (16 slides, speaker notes; script in `VIVA_PRESENTATION_SCRIPT.md`).
- Editable diagrams: `diagrams/*.drawio` with `.png` exports (regenerate with `python diagrams/make_diagrams.py`).
- Viva preparation: `viva_preparation/`.
- Checks and inventory: `FINAL_DELIVERY_CHECKLIST.md`, `FINAL_FILE_INVENTORY.md` (+ `.csv`), `FINAL_VERIFICATION_REPORT.md`.

Quick start (Windows PowerShell, repo root): install with `python -m pip install -r requirements.txt`; Streamlit demo, FastAPI, tests and `scripts/pipeline_demo.py` commands are in sections 6-8 above. Port 8765 is used by another application; do not use it.

## AI-assisted Response Explanation (application feature; added 12 December 2026)
A communication layer in the Streamlit prototype (`prototype/response_enhancer.py`, shown under the heading "AI-assisted Response Explanation"). It writes five sections (understanding, urgency estimate, how the output was produced, safety warning, uncertainty) in English, Hindi or Hinglish.
- It does **not** classify: the original TF-IDF output and the red-flag screen are shown separately and unchanged; the explanation copies them from a locked block and cannot downgrade a warning. An invariant check runs on every response.
- **Works offline with no key:** the default is a deterministic template generator. It is rule-driven text and is **not** a generative AI.
- **Optional generative step:** if `MEDITRIAGE_AI_API_KEY` is set (Anthropic Messages API, model from `MEDITRIAGE_AI_MODEL`, default `claude-haiku-5-5`) and the user ticks consent, a model may add one plain-language restatement of the complaint to section 1. It is validated (no diagnosis, medicine, advice, urgency words or new numbers) and discarded on any doubt. Only the complaint text is sent; it may incur API cost. Never enter real patient data.
- Tests: `python -m pytest tests/test_response_enhancer.py -q`. The live provider call has not been verified against a real key; the tests use a fake provider.
- This is an interface feature outside the evaluated experiments. No accuracy, safety or clinical claim is made for it, and the TF-IDF and XLM-R results are unchanged. Hindi and Hinglish templates were written for this demo and have not been reviewed by a native speaker.
Architecture: `reports/final_submission/final_package/diagrams/RESPONSE_ENHANCEMENT_ARCHITECTURE.drawio` (+ `.png`).
