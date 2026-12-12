# -*- coding: utf-8 -*-
"""Inference wrapper for the fine-tuned XLM-R-base urgency model from the research experiment (scripts/xlmr/train_xlmr.py).

This is the model reported in the paper: pretrained xlm-roberta-base, 7 urgency classes (U1-U5, INSUFF, OOS), trained on the synthetic
MEDiTRIAGEAI-HX v1.2 S2 train families (3 epochs, CPU, one seed, word embeddings frozen). It is NOT the legacy MediTriageTransformer in engine.py.
The weights are a local-only file (results/xlmr_base_hx_urgency/best_checkpoint.pt, ~1.1 GB, git-ignored). If the file is missing or its SHA-256
does not match manifest.json, this module reports 'unavailable' and the app never shows an XLM-R output.
Output is a raw softmax score, not a calibrated probability. Exploratory research model; not clinically validated.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results" / "xlmr_base_hx_urgency"
CKPT = Path(os.environ.get("MEDITRIAGE_XLMR_CKPT", RUN / "best_checkpoint.pt"))
BASE = "xlm-roberta-base"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def status() -> dict:
    """Cheap check (no model load): is the trained checkpoint present, and what do the run records say?"""
    cfg_p, man_p = RUN / "config.json", RUN / "manifest.json"
    if not (CKPT.exists() and cfg_p.exists() and man_p.exists()):
        return {"available": False, "reason": "trained checkpoint file not found on this computer (weights are not stored in Git)"}
    return {"available": True, "path": str(CKPT), "size_mb": round(CKPT.stat().st_size / 1e6)}


class XLMRUrgency:
    """Loads the checkpoint once. Raises on any mismatch so the caller can fall back to 'unavailable'."""

    def __init__(self):
        import torch
        from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

        st = status()
        if not st["available"]:
            raise FileNotFoundError(st["reason"])
        cfg = json.load(open(RUN / "config.json", encoding="utf-8"))
        man = json.load(open(RUN / "manifest.json", encoding="utf-8"))
        self.sha256 = _sha256(CKPT)
        if self.sha256 != man["checkpoint_sha256"]:
            raise ValueError("checkpoint SHA-256 does not match manifest.json; refusing to use it")
        self.labels = list(cfg["labels"])
        self.maxlen = int(cfg["maxlen"])
        self.tok = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
        mc = AutoConfig.from_pretrained(BASE, local_files_only=True, num_labels=len(self.labels))
        self.model = AutoModelForSequenceClassification.from_config(mc)
        self.model.load_state_dict(torch.load(CKPT, map_location="cpu", weights_only=True), strict=True)
        self.model.eval()
        self.torch = torch
        self.info = {"model": BASE, "task": cfg["task"], "labels": self.labels, "epochs": cfg["epochs"], "seed": cfg["seed"],
                     "max_len": self.maxlen, "trainable_params": cfg["trainable_params"], "total_params": cfg["total_params"],
                     "checkpoint_sha256": self.sha256, "dataset_sha256": man["dataset_sha256"]}

    def predict(self, text: str) -> dict:
        enc = self.tok([text], truncation=True, max_length=self.maxlen, return_tensors="pt")
        with self.torch.no_grad():
            p = self.torch.softmax(self.model(**enc).logits, dim=-1)[0].tolist()
        probs = dict(sorted(zip(self.labels, p), key=lambda kv: -kv[1]))
        top, top_p = next(iter(probs.items()))
        return {"probs": probs, "top": top, "top_p": round(top_p, 3), "truncated": enc["input_ids"].shape[1] >= self.maxlen}
