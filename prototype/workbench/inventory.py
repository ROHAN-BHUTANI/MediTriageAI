"""Research artifact inventory. Availability, size and file type are checked on disk at call time;
the catalogue only holds the *claimed* role of each path."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# (path, category, public_demo, reproduced_by, note)
SRC, DATA, MODEL, REPORT, METRIC, VIZ, SCRIPT, LOG, CFG = (
    "source data", "processed data / split", "trained model", "research report", "metric output",
    "generated visualization", "script", "log", "config / metadata")
SPECS = [
    ("data/meditriageai_hx/pilot_v1_2_style_balanced.jsonl", DATA, "yes (synthetic)", "scripts/hx/build_v1_2.py", "MEDiTRIAGEAI-HX v1.2, the dataset used by every reported experiment"),
    ("data/meditriageai_hx/pilot_v1_1_revised.jsonl", DATA, "yes (synthetic)", "scripts/hx/build_v1_1.py", "earlier revision"),
    ("data/meditriageai_hx/pilot_v1.jsonl", DATA, "yes (synthetic)", "scripts/hx/generate_pilot.py", "first pilot"),
    ("data/meditriageai_hx/splits_S2_family_map.json", DATA, "yes", "scripts/hx/build_splits_s2.py", "split S2: train/dev/eval assigned per concept family"),
    ("data/meditriageai_hx/pilot_v1_1_split_info.json", CFG, "yes", "scripts/hx/finalize_v1_1.py", "split info (v1.1)"),
    ("data/meditriageai_hx/pilot_v1_1_class_distribution.json", METRIC, "yes", "scripts/hx/finalize_v1_1.py", "class distribution (v1.1)"),
    ("data/meditriageai_hx/pilot_v1_1_hashes.json", CFG, "yes", "scripts/hx/finalize_v1_1.py", "dataset hashes"),
    ("data/meditriageai_hx/pilot_v1_qa_status.json", CFG, "yes", "n/a", "QA status: AI-authored, no clinician review"),
    ("data/meditriageai_hx/schema_v1_1.json", CFG, "yes", "n/a", "record schema"),
    ("data/clinical_triage_clean.csv", SRC, "see DATA_CARD", "n/a", "older English/Hinglish triage CSV (legacy lineage)"),
    ("data/clinical_triage_hinglish.csv", SRC, "see DATA_CARD", "n/a", "older Hinglish CSV (legacy lineage)"),
    ("data/ood_queries.csv", SRC, "see DATA_CARD", "n/a", "out-of-distribution queries"),
    ("reports/final_submission/experiments/results.json", METRIC, "yes", "python scripts/hx/exp_baselines_s2.py", "majority / structure-only / word and char TF-IDF+LR, dev and eval"),
    ("prototype/artifacts/hx_tfidf_baseline.joblib", MODEL, "yes (local, trained on exposed train split)", "python scripts/hx/exp_baselines_s2.py", "word TF-IDF + logistic regression (urgency and specialist) that powers the live demo"),
    ("results/xlmr_base_hx_urgency/config.json", CFG, "yes", "python scripts/xlmr/train_xlmr.py", "XLM-R fine-tuning configuration"),
    ("results/xlmr_base_hx_urgency/manifest.json", CFG, "yes", "python scripts/xlmr/train_xlmr.py", "hashes of dataset, split and checkpoint; versions"),
    ("results/xlmr_base_hx_urgency/selected.json", CFG, "yes", "python scripts/xlmr/train_xlmr.py", "selected epoch (by dev)"),
    ("results/xlmr_base_hx_urgency/train_log.json", LOG, "yes", "python scripts/xlmr/train_xlmr.py", "per-epoch dev F1, last-batch loss, cumulative seconds (3 entries only)"),
    ("results/xlmr_base_hx_urgency/train_stdout.log", LOG, "yes", "python scripts/xlmr/train_xlmr.py", "raw training stdout"),
    ("results/xlmr_base_hx_urgency/metrics_dev.json", METRIC, "yes", "python scripts/xlmr/eval_xlmr.py", "XLM-R vs word TF-IDF, dev"),
    ("results/xlmr_base_hx_urgency/metrics_eval.json", METRIC, "yes", "python scripts/xlmr/eval_xlmr.py", "XLM-R vs word TF-IDF, eval (run once)"),
    ("results/xlmr_base_hx_urgency/predictions_dev_xlmr_base_finetuned.json", METRIC, "yes", "python scripts/xlmr/eval_xlmr.py", "stored per-document predictions"),
    ("results/xlmr_base_hx_urgency/predictions_eval_xlmr_base_finetuned.json", METRIC, "yes", "python scripts/xlmr/eval_xlmr.py", "stored per-document predictions"),
    ("results/xlmr_base_hx_urgency/predictions_dev_tfidf_word.json", METRIC, "yes", "python scripts/xlmr/eval_xlmr.py", "stored per-document predictions"),
    ("results/xlmr_base_hx_urgency/predictions_eval_tfidf_word.json", METRIC, "yes", "python scripts/xlmr/eval_xlmr.py", "stored per-document predictions"),
    ("results/xlmr_base_hx_urgency/best_checkpoint.pt", MODEL, "local only (1.1 GB, git-ignored)", "python scripts/xlmr/train_xlmr.py (about 36 min on CPU)", "TRAINED XLM-R-base research checkpoint (plain sequence classifier, 7 labels)"),
    ("reports/final_submission/XLMR_APP_INFERENCE_CHECK.json", METRIC, "yes", "python scripts/xlmr/verify_app_inference.py", "app wrapper vs stored predictions (agreement check)"),
    ("results/xlm_roberta_large/checkpoint.pt", MODEL, "no (1 GB, untrained step-0)", "scripts/train.py (step 0 only)", "LEGACY MediTriageTransformer step-0 export; epoch 0, NOT trained; folder name is misleading (base backbone)"),
    ("reports/final_submission/workbench/legacy_step0_embedding_rows.npz", MODEL, "yes (100 KB)", "python scripts/extract_embedding_vectors.py --checkpoint <legacy checkpoint>", "48 real embedding rows (custom tokens, anchors, reference words) read from the legacy step-0 checkpoint"),
    ("reports/final_delivery/embedding_inspection/report.json", METRIC, "yes", "python scripts/inspect_embeddings.py", "embedding inspection report (39 added tokens)"),
    ("reports/final_delivery/embedding_inspection/report.md", REPORT, "yes", "python scripts/inspect_embeddings.py", "embedding inspection, readable"),
    ("reports/final_delivery/embedding_inspection/pca.png", VIZ, "yes", "python scripts/inspect_embeddings.py", "PCA of real embedding rows"),
    ("src/model.py", SCRIPT, "yes", "n/a", "legacy MediTriageTransformer architecture"),
    ("src/vocab_injection.py", SCRIPT, "yes", "n/a", "vocabulary injection plan (39 added tokens)"),
    ("src/hinglish_perturbation.py", SCRIPT, "yes", "n/a", "Romanised-Hindi spelling-variant table (used by normalise)"),
    ("prototype/xlmr_urgency.py", SCRIPT, "yes", "n/a", "inference wrapper for the trained XLM-R research checkpoint"),
    ("prototype/engine.py", SCRIPT, "yes", "n/a", "legacy step-0 inference engine + normalise()"),
    ("prototype/hx_demo.py", SCRIPT, "yes", "n/a", "TF-IDF demo model wrapper"),
    ("prototype/safety.py", SCRIPT, "yes", "n/a", "input validation + independent red-flag screen"),
    ("scripts/hx/exp_baselines_s2.py", SCRIPT, "yes", "n/a", "baseline experiments"),
    ("scripts/xlmr/train_xlmr.py", SCRIPT, "yes", "n/a", "XLM-R training"),
    ("scripts/xlmr/eval_xlmr.py", SCRIPT, "yes", "n/a", "XLM-R evaluation"),
    ("scripts/inspect_embeddings.py", SCRIPT, "yes", "n/a", "embedding inspection"),
    ("reports/final_submission/EXPERIMENTAL_RESULTS.md", REPORT, "yes", "n/a", "baseline results report"),
    ("reports/final_submission/XLMR_EXPERIMENTAL_RESULTS.md", REPORT, "yes", "n/a", "XLM-R results report"),
    ("reports/final_submission/XLMR_TRAINING_REPORT.md", REPORT, "yes", "n/a", "XLM-R training report"),
    ("reports/final_submission/XLMR_LIMITATIONS.md", REPORT, "yes", "n/a", "XLM-R limitations"),
    ("reports/final_submission/DATASET_AND_METHODOLOGY.md", REPORT, "yes", "n/a", "dataset and methodology"),
    ("reports/final_submission/RESEARCH_LIMITATIONS.md", REPORT, "yes", "n/a", "research limitations"),
    ("reports/final_submission/SYSTEM_ARCHITECTURE.md", REPORT, "yes", "n/a", "system architecture"),
    ("reports/final_delivery/EMBEDDING_AUDIT.md", REPORT, "yes", "n/a", "embedding audit"),
    ("reports/final_delivery/PROJECT_AUDIT.md", REPORT, "yes", "n/a", "project audit"),
    ("reports/final_delivery/DATA_AND_METRICS_AUDIT.md", REPORT, "yes", "n/a", "data and metrics audit"),
    ("reports/final_delivery/MODEL_RECOVERY_DECISION.md", REPORT, "yes", "n/a", "model recovery decision"),
    ("reports/final_delivery/FINAL_PROJECT_STATUS.md", REPORT, "yes", "n/a", "project status"),
    ("reports/final_delivery/PROTOTYPE_GUIDE.md", REPORT, "yes", "n/a", "prototype guide"),
    ("reports/final_submission/final_package/DATA_CARD.md", REPORT, "yes", "n/a", "data card"),
    ("reports/final_submission/final_package/CLAIMS_AND_EVIDENCE_MATRIX.md", REPORT, "yes", "n/a", "claims and evidence matrix"),
    ("reports/final_submission/final_package/DEMO_COMMANDS.md", REPORT, "yes", "n/a", "reproducibility / launch commands"),
    ("reports/final_submission/SETUP_AND_RUN_GUIDE.md", REPORT, "yes", "n/a", "setup guide"),
    ("README.md", REPORT, "yes", "n/a", "repository README"),
]


def _type(p: Path) -> str:
    return p.suffix.lstrip(".").lower() or "file"


def inventory() -> list[dict]:
    rows = []
    for rel, cat, public, repro, note in SPECS:
        p = ROOT / rel
        ok = p.is_file()
        rows.append({"path": rel, "type": _type(p), "available": ok,
                     "size_kb": round(p.stat().st_size / 1024, 1) if ok else None,
                     "category": cat, "public_demo": public, "reproducible": repro, "note": note})
    return rows


def summary() -> dict:
    rows = inventory()
    return {"total": len(rows), "present": sum(r["available"] for r in rows),
            "missing": [r["path"] for r in rows if not r["available"]]}
