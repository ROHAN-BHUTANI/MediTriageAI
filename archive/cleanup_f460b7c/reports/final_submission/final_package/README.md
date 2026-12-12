# MediTriageAI

> **Research prototype and preliminary study. Not a medical device. Not clinically validated. Not for patient care.**
> If someone may be in an emergency (India: **112**), call emergency services. Do not use this software.

MediTriageAI is a student research project. It asks a simple question: how well can small language models sort short, multilingual symptom descriptions by urgency, and where do they fail? The main finding is a careful one. Simple models learn something from our data, but they miss many urgent cases (under-triage), and the data are synthetic.

## Start here (final submission, 14 December 2026)

Everything for submission is in [`reports/final_submission/final_package/`](reports/final_submission/final_package/).

| What | File |
|---|---|
| Final internship report (17 pages) | [MediTriageAI_Final_Internship_Report.pdf](reports/final_submission/final_package/MediTriageAI_Final_Internship_Report.pdf) (also `.docx`) |
| Internship certificate (separate, one page, copied unchanged from the report) | [MediTriageAI_Internship_Certificate.pdf](reports/final_submission/final_package/MediTriageAI_Internship_Certificate.pdf) |
| Viva presentation (16 slides, speaker notes) | [MediTriageAI_Final_Viva_Presentation.pptx](reports/final_submission/final_package/MediTriageAI_Final_Viva_Presentation.pptx), script in [VIVA_PRESENTATION_SCRIPT.md](reports/final_submission/final_package/VIVA_PRESENTATION_SCRIPT.md) |
| Research paper (manuscript) | [MediTriageAI_Final_Research_Paper.md](reports/final_submission/final_package/MediTriageAI_Final_Research_Paper.md) |
| Demo instructions | [DEMO_README.md](DEMO_README.md), exact PowerShell commands in [DEMO_COMMANDS.md](reports/final_submission/final_package/DEMO_COMMANDS.md), script in [DEMO_SCRIPT.md](reports/final_submission/final_package/DEMO_SCRIPT.md) |
| Architecture diagrams, all 10 in one PDF (12 pages) | [MediTriageAI_Complete_Architecture_Diagrams.pdf](reports/final_submission/final_package/MediTriageAI_Complete_Architecture_Diagrams.pdf); editable `.drawio` sources and PNGs in [diagrams/](reports/final_submission/final_package/diagrams/), list in [DIAGRAM_INVENTORY.md](reports/final_submission/final_package/diagrams/DIAGRAM_INVENTORY.md) |
| Viva preparation | [viva_preparation/](reports/final_submission/final_package/viva_preparation/) |
| Checks and hand-over | [FINAL_API_RUNTIME_VERIFICATION.md](reports/final_submission/final_package/FINAL_API_RUNTIME_VERIFICATION.md) (real runs of both apps), [FINAL_HANDOVER.md](reports/final_submission/final_package/FINAL_HANDOVER.md), [FINAL_SUBMISSION_CONSISTENCY_REPORT.md](reports/final_submission/final_package/FINAL_SUBMISSION_CONSISTENCY_REPORT.md), [FINAL_REPOSITORY_AUDIT.md](reports/final_submission/final_package/FINAL_REPOSITORY_AUDIT.md), [FINAL_CLEANUP_LOG.md](reports/final_submission/final_package/FINAL_CLEANUP_LOG.md) |

The older 36-page file `FINAL_INTERNSHIP_PROJECT_REPORT.*` in the same folder is **superseded**. Use the 17-page report above.

## What the repository contains

The repository holds **two separate applications**. They are not one model.

| | **Track A: Streamlit research prototype** | **Track B: FastAPI + React app** |
|---|---|---|
| Where | `prototype/` ([README](prototype/README.md)) | `dashboard/` ([README](dashboard/README.md)) and `frontend/` ([README](frontend/README.md)) |
| Data | MEDiTRIAGEAI-HX: **synthetic**, AI-authored text in English, Hindi, Romanized Hindi and Hinglish | English emergency-department notes from MIMIC-IV-ED (credentialed; derived files stay on the local machine) |
| Trained model | TF-IDF + logistic regression | LightGBM with a conformal threshold |
| Emergency screen | Rule-based keyword screen (not machine learning, not validated) | none |
| Transformer | The XLM-R file loaded by the app is **untrained** (step 0). It only shows tokenisation and tensor shapes. | none |
| Hindi / Hinglish | Accepted as input; the model is bag-of-words | Lexical re-rendering of English output, not multilingual inference |

The XLM-R model that was actually **trained and evaluated** is a separate experiment (see below). Its checkpoint is **not loaded by either app**.

## Results (exploratory; synthetic data)

Seven urgency classes: U1–U5, INSUFF (not enough information) and OOS (out of scope). Thirteen specialist groups. Data split by concept family (train / dev / eval = 45 / 16 / 25 families). Every partition has been inspected, so there is **no sealed test set**.

| Model (macro-F1, 7 classes) | Dev | Eval | Eval, U1–U5 only | Urgent cases predicted less urgent (dev / eval) |
|---|---|---|---|---|
| TF-IDF + logistic regression | 0.489 | 0.537 | 0.521 | 27.9% / 35.7% |
| XLM-R base, fine-tuned (CPU, 3 epochs, one seed, word embeddings frozen) | 0.525 | 0.625 | 0.572 | 21.5% / 30.0% |

The confidence intervals overlap, so we do not claim XLM-R is better. Full tables: [EXPERIMENTAL_RESULTS.md](reports/final_submission/EXPERIMENTAL_RESULTS.md) and [XLMR_EXPERIMENTAL_RESULTS.md](reports/final_submission/final_package/XLMR_EXPERIMENTAL_RESULTS.md).

## Optional feature: AI-assisted Response Explanation (Track A)

`prototype/response_enhancer.py` writes a short explanation in English, Hindi or Hinglish. It does not classify anything. The urgency estimate and the red-flag warning come from the existing model and rules and are copied in unchanged.

- **Default:** fixed templates, offline, no AI model involved.
- **Optional:** a call to the Anthropic API, used only if you set `MEDITRIAGE_AI_API_KEY` and tick a consent box. It can add one restated sentence. **This live call has not been tested with a real key.** Tests use a fake provider.
- The Hindi and Hinglish templates have **not** been reviewed by a native speaker.
- It is an interface feature. It is not part of the experiments and has no accuracy or clinical claim.

## Run the demo (Windows PowerShell, repository root)

Install once (Python 3.12):

```powershell
python -m pip install -r requirements.txt
```

Start Track A and open http://localhost:8791 (first load takes about 20 seconds):

```powershell
python -m streamlit run prototype/app.py --server.port 8791 --server.address localhost --server.headless true
```

If the TF-IDF file is missing, rebuild it (a few seconds):

```powershell
python scripts/hx/exp_baselines_s2.py
```

A new machine needs one online download of the XLM-R tokenizer for the transformer tabs. Port 8765 belongs to another application; do not use it. More detail: [SETUP_AND_RUN_GUIDE.md](reports/final_submission/final_package/SETUP_AND_RUN_GUIDE.md).

## Tests

```powershell
python -m pytest tests/test_response_enhancer.py tests/test_prototype_demo.py tests/test_prototype_safety.py tests/test_hx_pilot.py tests/test_hx_gate4b.py -q
```

## Folder guide

| Folder | Purpose |
|---|---|
| `prototype/` | Track A app, safety rules, response explanation |
| `dashboard/`, `frontend/` | Track B backend and React interface |
| `scripts/` | Data generation, baselines, XLM-R training and evaluation scripts |
| `data/` | Datasets and manifests. Credentialed and derived folders (`data/dashboard`, `data/mimic_derived`, `data/mm_mcmed`, `data/external_yale`) stay local and are never committed. |
| `results/` | Saved experiment outputs and checkpoints (large files are git-ignored) |
| `reports/` | Reports, audits, final submission package |
| `tests/` | Automated tests |
| `docs/legacy/`, `presentation/` | Earlier project states, kept for history |

## Limitations you should know

- The data are synthetic and AI-authored. Labels come from the same lexicon that wrote the text.
- No clinician review. No native-speaker review.
- Only 86 concept families, so the confidence intervals are wide.
- The models under-triage: about a quarter to a third of urgent documents are predicted as less urgent.
- The red-flag screen is a small keyword list with no measured sensitivity. It over-flags negations ("no chest pain").
- No claim is made about clinical safety, deployment readiness, or generalisation to real patients or real Hindi speakers.

## Legacy material

Earlier phases (MTSamples, `meditriage/`, the `src/` trainer, the old committee deck) describe a different, superseded project state. Their numbers, including 89.9% and 88.0%, are unverified and must not be cited. The root files `SYSTEM_ARCHITECTURE.md`, `PROJECT_STATUS.md`, `DEPLOYMENT.md` and `API_REFERENCE.md` describe that older framework. The current architecture is in [SYSTEM_ARCHITECTURE.md](reports/final_submission/final_package/SYSTEM_ARCHITECTURE.md) and the diagrams folder. The previous README is saved in `reports/final_submission/final_package/previous_versions/`.

## Licence and citation

See `CITATION.cff` and `LICENSE`. MIMIC-IV-ED is under the PhysioNet Credentialed Health Data License.
