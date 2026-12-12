# MediTriageAI

> **Research prototype and preliminary study. Not a medical device. Not clinically validated. Not for patient care.**
> If someone may be in an emergency (India: **112**), call emergency services. Do not use this software.

MediTriageAI is a student research project from Graphic Era. It asks how well small language models can sort short symptom descriptions, written in English, Hindi, Romanized Hindi or Hinglish, by urgency, and where they fail. The data are synthetic. Simple models learn something from them, but they miss many urgent cases (under-triage), so the project makes no clinical claim.

## What is in the repository

| Part | Where | What it is |
|---|---|---|
| **Research workbench** (Streamlit) | `prototype/` | Nine sections that read the real experiment files: dataset explorer, baselines, XLM-R lab, embedding lab, architecture, live demo, error analysis, evidence library. See [prototype/README.md](prototype/README.md). |
| Dataset MEDiTRIAGEAI-HX v1.2 | `data/meditriageai_hx/` | 4,892 synthetic texts, 86 concept families, four language forms, split by family. |
| Experiments | `scripts/hx/`, `scripts/xlmr/`, `results/xlmr_base_hx_urgency/` | Baselines, XLM-R fine-tuning and evaluation, with saved metrics, logs and manifests. |
| Track B app | `dashboard/`, `frontend/`, `triagesafe/` | A separate English emergency-department model (LightGBM, FastAPI, React). It needs credentialed local data and is not part of the workbench. |
| Reports and submission files | `reports/final_submission/` | Results, methodology, limitations, the internship report, viva deck, and the IEEE review paper. |
| Tests | `tests/` | 35 workbench UI tests plus the prototype and dataset tests. |

## Results (exploratory, synthetic data)

Seven classes: U1 (most urgent) to U5, INSUFF (not enough information) and OOS (out of scope). Split by concept family, 45 / 16 / 25 families for train / dev / eval. Dev and eval were inspected, so there is no sealed test set.

| Model, macro-F1 | Dev | Eval | Eval, U1 to U5 only | Urgent texts rated less urgent (dev / eval) |
|---|---|---|---|---|
| Word TF-IDF + logistic regression | 0.489 | 0.537 | 0.521 | 27.9% / 35.7% |
| XLM-R base, fine-tuned (CPU, 3 epochs, one seed, word embeddings frozen) | 0.525 | 0.625 | 0.572 | 21.5% / 30.0% |

The confidence intervals overlap, so the data do not show that XLM-R is better. Full tables are in [EXPERIMENTAL_RESULTS.md](reports/final_submission/EXPERIMENTAL_RESULTS.md) and [XLMR_EXPERIMENTAL_RESULTS.md](reports/final_submission/XLMR_EXPERIMENTAL_RESULTS.md).

## Run the workbench (Windows PowerShell, repository root)

```powershell
python -m pip install -r requirements.txt
```

```powershell
python -m streamlit run prototype/app.py --server.port 8791 --server.address localhost
```

Open http://localhost:8791. The live demo works with the TF-IDF model that ships in `prototype/artifacts/`. To also run the trained XLM-R model, place its checkpoint at `results/xlmr_base_hx_urgency/best_checkpoint.pt` (1.1 GB, not stored in Git); the app checks its SHA-256 against the recorded manifest before using it. Without it, the app says so and shows the recorded results instead. If the TF-IDF file is missing, rebuild it with `python scripts/hx/exp_baselines_s2.py`.

### Optional AI-assisted layer

The demo always shows an offline explanation of the TF-IDF estimate (which words pushed the score) and a plain-language summary from fixed templates. A second opinion from Gemini is optional. It is off unless you set the key in your shell and tick a consent box:

```powershell
$env:GEMINI_API_KEY = "<your key>"
```

The second opinion only raises caution, never lowers it, and it never changes the model estimates or the red-flag screen. The live call has not been tested in this repository; the tests use a fake provider. `scripts/eval_second_opinion.py` measures it on a sample of the eval set (it asks for confirmation because each document is one paid call).

### Track B frontend (optional)

`frontend/dist` is a build output and is not stored in Git. To rebuild it: `cd frontend; npm install; npm run build`. Track B also needs credentialed local data (see `dashboard/README.md`).

## Tests

```powershell
python -m pytest tests/test_app_ui.py tests/test_response_enhancer.py tests/test_prototype_demo.py tests/test_prototype_safety.py tests/test_hx_pilot.py tests/test_hx_gate4b.py -q
```

Do not run the whole `tests/` folder unless you have several GB free: some older tests write large checkpoint files.

## Limitations

- The data are synthetic and AI-authored. Labels come from the same lexicon that wrote the text. No clinician or native speaker reviewed them.
- Only 86 concept families, so confidence intervals are wide.
- Both models under-triage: roughly a quarter to a third of urgent texts are predicted as less urgent.
- The red-flag screen is a short keyword list with no measured sensitivity, and it also fires on negations.
- The untrained step-0 XLM-R export from an earlier design is not used for predictions.
- No claim is made about clinical safety, deployment readiness, or performance on real patients.

## Licence and citation

See `LICENSE` and `CITATION.cff`. MIMIC-IV-ED and MC-MED are credentialed PhysioNet resources; derived folders (`data/dashboard`, `data/mimic_derived`, `data/mm_mcmed`, `data/external_yale`) stay local and are never committed.
