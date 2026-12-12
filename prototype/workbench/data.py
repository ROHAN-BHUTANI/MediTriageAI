"""Loaders for the research workbench. Everything is read from artifacts on disk at call time;
a missing artifact returns None so the page can say 'unavailable' instead of inventing a value."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = "data/meditriageai_hx/pilot_v1_2_style_balanced.jsonl"
SPLIT = "data/meditriageai_hx/splits_S2_family_map.json"
BASE_RES = "reports/final_submission/experiments/results.json"
RUN = "results/xlmr_base_hx_urgency"
EMB_REPORT = "reports/final_delivery/embedding_inspection/report.json"
EMB_NPZ = "reports/final_submission/workbench/legacy_step0_embedding_rows.npz"
LANGS = ["english", "hindi", "romanized_hindi", "hinglish"]
URG = ["U1", "U2", "U3", "U4", "U5", "INSUFF", "OOS"]


def read_json(rel: str):
    p = ROOT / rel
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def read_text(rel: str, limit: int | None = None):
    p = ROOT / rel
    if not p.is_file():
        return None
    t = p.read_text(encoding="utf-8", errors="replace")
    return t if limit is None else t[:limit]


def dataset_docs() -> list[dict] | None:
    """Same unit as the experiments: original + extra phrasing + style + surface variants, per language."""
    dp, sp = ROOT / DATA, ROOT / SPLIT
    if not (dp.is_file() and sp.is_file()):
        return None
    fp = json.loads(sp.read_text(encoding="utf-8"))["family_partition"]
    docs = []
    for line in dp.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        lb = r["labels"]
        urg = "INSUFF" if lb["insufficient_information"] else "OOS" if lb["out_of_scope"] else lb["urgency"]
        base = dict(sid=r["scenario_id"], fam=r["concept_family"], part=fp[r["concept_family"]]["s2"], urg=urg,
                    spec=lb["primary_specialist"] or "none")
        for lang in LANGS:
            texts = [("original", r["variants"][lang]["text"])]
            for key, kind in (("extra_variants", "phrasingC"), ("style_variants", "style_cf"), ("surface_variants", "surface")):
                texts += [(kind, e["text"]) for e in r.get(key, {}).get(lang, [])]
            docs += [dict(base, lang=lang, kind=k, text=t) for k, t in texts]
    return docs


def dataset_summary(docs: list[dict]) -> dict:
    out = {"total": len(docs), "scenarios": len({d["sid"] for d in docs}), "families": len({d["fam"] for d in docs}), "parts": {}}
    for part in ("train", "dev", "eval"):
        sub = [d for d in docs if d["part"] == part]
        out["parts"][part] = {"documents": len(sub), "scenarios": len({d["sid"] for d in sub}), "families": len({d["fam"] for d in sub})}
    for key in ("urg", "spec", "lang", "kind"):
        out[key] = {p: dict(Counter(d[key] for d in docs if d["part"] == p)) for p in ("train", "dev", "eval")}
    return out


def baseline_results() -> dict | None:
    return read_json(BASE_RES)


def xlmr_run() -> dict:
    return {n: read_json(f"{RUN}/{n}.json") for n in ("config", "manifest", "selected", "train_log", "metrics_dev", "metrics_eval")}


def embedding_report():
    return read_json(EMB_REPORT)


def embedding_vectors():
    """Real rows saved from the legacy step-0 checkpoint, or None. Returns dict with names/ids/kinds/vectors."""
    p = ROOT / EMB_NPZ
    if not p.is_file():
        return None
    import numpy as np
    z = np.load(p, allow_pickle=False)
    return {"names": [str(x) for x in z["names"]], "ids": [int(x) for x in z["ids"]], "kinds": [str(x) for x in z["kinds"]],
            "vectors": z["vectors"], "cos_to_pretrained_base": z["cos_to_pretrained_base"], "meta": json.loads(str(z["meta"]))}


def cosine(a, b) -> float:
    import numpy as np
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def pca_2d(vectors):
    """PCA by SVD on the real vectors (no sklearn needed). Returns (coords, explained_variance_ratio[:2])."""
    import numpy as np
    X = vectors - vectors.mean(0)
    U, S, _ = np.linalg.svd(X, full_matrices=False)
    var = S ** 2 / (S ** 2).sum()
    return (U[:, :2] * S[:2]), var[:2]
