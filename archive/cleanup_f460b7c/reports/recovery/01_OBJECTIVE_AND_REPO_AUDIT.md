# 01 Original objective and repository audit (2026-12-10)

## Original problem statement (source of truth)
Topic 2, AI-Powered Multilingual Healthcare Triage System. Input: free-text symptom descriptions in Hindi, English or Hinglish. Outputs: urgency (Low / Medium / High / Critical), recommended specialist, alert for potentially critical cases. Users: patients and primary-care staff in rural India. Expected product: web or mobile assistant, Transformer-based.

## What belongs to what
| Part | Where | Relationship to the original objective |
|---|---|---|
| Original app: dual-head XLM-R, 13 specialist classes, 5 severity classes (S1-S5), dataset reconstruction (13 text datasets), trainers, DDP script | `src/`, `models/`, `scripts/train*.py`, `meditriage/` | Direct. Severity has 5 levels, the brief asks for 4. |
| TriageSafe (ESI prediction, retrieval, conformal under-triage control), ALC-FS v6 to v6.2, Yale replication | `triagesafe/`, `scripts/ts_*`, `scripts/v62*`, `reports/v62*`, `reports/yale*` | Later research on calibration/safety. Not the original brief. Left untouched. |
| This recovery work (multimodal multi-task on MC-MED) | `scripts/mm/`, `reports/recovery/`, `results/mm/`, `data/mm_mcmed/` | New. Same repository and branch (`training-pipeline`). No commits made. |

## What actually works (verified by looking at files, not reports)
- Code exists for XLM-R dual-head (`src/model.py`), mBERT, DistilmBERT, IndicBERT (`models/`). Hugging Face weights cached locally: mBERT, DistilmBERT, XLM-R base and large, MuRIL, IndicBERT, paraphrase-multilingual-MiniLM.
- No usable trained checkpoint on this disk. `results/emergent_path_triage/checkpoint.pt` and `results/xlm_roberta_large/checkpoint.pt` are 800-row smoke runs (epoch 0, 25 steps; specialist macro-F1 0.045). The earlier "DGX production" numbers (specialist accuracy about 0.948, macro-F1 about 0.85) are documented in `forensic_correction_report.md` as historical and unverifiable here (the DGX checkpoints are not on disk). They also come from the 13-dataset reconstruction whose specialist labels were heuristic, so they are not a trustworthy baseline.
- `results/baseline_experiment_a`: XLM-R base on 1,000 MIMIC-IV-ED rows, 1 epoch, CPU, max length 32: accuracy 0.548 but balanced accuracy 0.20 (majority-class behaviour). This is the only reproducible "original architecture" number and it is a smoke test.
- `data/clinical_triage_clean.csv` (4,593 rows): severity is 81% class 3. `data/clinical_triage_hinglish.csv` (13,779 rows): 99% class 3. These look like synthetic/perturbed text, not real Hinglish triage records. No real Hindi/Hinglish triage dataset exists in the repo, and no public one is known to this audit.
- Dashboard/API (`dashboard/api.py`) serves the TriageSafe retrieval/LightGBM research demo (ESI, similar-complaint search), not the 13-class XLM-R model. It was not run in this recovery. Its contract is `POST /api/predict`.
- Kaggle GPU: no GPU on this machine (torch 2.4.1 CPU). A Kaggle environment cannot be verified from here. Credentialed data (MIMIC-IV-ED, MC-MED) must not be uploaded to Kaggle under the PhysioNet data-use agreement, so GPU training on them is not an option in this session.

## Consequence
The original two-task goal (urgency + specialist) can be tested on real data only where a dataset has both labels. Hindi/Hinglish cannot be tested on real data. See 02_DATASET_FEASIBILITY.md.
