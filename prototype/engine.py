"""Real-model inference engine for the MediTriageAI research demo.

Loads the REAL tokenizer (xlm-roberta-base + the repo's vocabulary injection) and the REAL checkpoint
into src.model.MediTriageTransformer (CLS pooling, dropout, two linear heads). Nothing is simulated.

HONESTY NOTE: the only checkpoint with this architecture on disk is results/xlm_roberta_large/checkpoint.pt,
a step-0 smoke export (epoch 0, global_step 0). Its heads are untrained, so its logits demonstrate the
inference MECHANICS only and carry no clinical meaning. See reports/final_delivery/MODEL_RECOVERY_DECISION.md.
"""
from __future__ import annotations

import re
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CKPT = ROOT / "results" / "xlm_roberta_large" / "checkpoint.pt"
BASE = "xlm-roberta-base"
MAX_LEN = 64  # train.py default / report Fig. 3.1


def normalise(text: str) -> tuple[str, list[tuple[str, str]]]:
    """Deterministic spelling-variant -> canonical map from the repo's own _VARIANT_TABLE. Returns (text, changes)."""
    from src.hinglish_perturbation import _VARIANT_TABLE

    m: dict[str, str] = {}
    for e in _VARIANT_TABLE:
        for alt in e.alternatives:
            m.setdefault(alt.lower(), e.canonical)
    changes: list[tuple[str, str]] = []

    def sub(mo: re.Match) -> str:
        w = mo.group(0)
        c = m.get(w.lower())
        if c and c != w.lower():
            changes.append((w, c))
            return c
        return w

    return re.sub(r"[A-Za-z]+", sub, text), changes


class Engine:
    def __init__(self, checkpoint: Path = CKPT, base: str = BASE):
        from transformers import AutoConfig, AutoTokenizer, XLMRobertaModel
        from src.model import MediTriageTransformer, SEVERITY_LABELS, SPECIALIST_CLASSES
        from src.vocab_injection import build_vocab_injection_plan

        self.checkpoint = Path(checkpoint)
        self.tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
        self.base_vocab = len(self.tok)
        plan = build_vocab_injection_plan(self.tok)
        self.tok.add_tokens([v for _, v in plan.chunks_to_add])
        self.plan = plan
        self.added = sorted({v for _, v in plan.chunks_to_add}, key=lambda t: self.tok.get_vocab()[t])
        cfg = AutoConfig.from_pretrained(base, local_files_only=True)
        cfg.vocab_size = len(self.tok)
        self.model = MediTriageTransformer(XLMRobertaModel(cfg, add_pooling_layer=False))
        ck = torch.load(self.checkpoint, map_location="cpu", mmap=True, weights_only=False)
        res = self.model.load_state_dict(ck["model_state_dict"], strict=False)
        self.load_report = {"missing": list(res.missing_keys), "unexpected": list(res.unexpected_keys)}
        self.meta = {k: ck.get(k) for k in ("model_short_name", "backbone_name", "epoch", "global_step", "timestamp")}
        self.model.eval()
        self.spec = SPECIALIST_CLASSES
        self.sev = SEVERITY_LABELS

    def info(self) -> dict:
        n_par = sum(p.numel() for p in self.model.parameters())
        return {
            "checkpoint": str(self.checkpoint.relative_to(ROOT)), **self.meta,
            "architecture": "XLM-R base encoder -> [CLS] (last_hidden_state[:,0,:]) -> Dropout(0.1) -> Linear(768,13) + Linear(768,5)",
            "vocab_before": self.base_vocab, "vocab_after": len(self.tok), "added_tokens": len(self.added),
            "embedding_matrix": list(self.model.get_input_embeddings().weight.shape),
            "hidden_size": self.model.config.hidden_size, "layers": self.model.config.num_hidden_layers,
            "parameters": n_par, "max_len": MAX_LEN, "load_report": self.load_report,
            "trained": bool((self.meta.get("global_step") or 0) > 0),
        }

    @torch.no_grad()
    def run(self, text: str, max_len: int = MAX_LEN) -> dict:
        t0 = time.perf_counter()
        enc = self.tok(text, truncation=True, max_length=max_len, return_tensors="pt")
        ids, mask = enc["input_ids"], enc["attention_mask"]
        out = self.model.encoder(input_ids=ids, attention_mask=mask, output_hidden_states=True)
        cls = out.last_hidden_state[:, 0, :]
        ls = self.model.classifier_specialist(cls)[0]
        lv = self.model.classifier_severity(cls)[0]
        ps, pv = ls.softmax(-1), lv.softmax(-1)
        ms = (time.perf_counter() - t0) * 1000
        vocab_added = set(self.added)
        toks = self.tok.convert_ids_to_tokens(ids[0])
        return {
            "text": text, "tokens": toks, "ids": ids[0].tolist(), "attention_mask": mask[0].tolist(),
            "seq_len": int(ids.shape[1]), "truncated": len(self.tok(text)["input_ids"]) > max_len,
            "custom_token_hits": [(t, i) for t, i in zip(toks, ids[0].tolist()) if t in vocab_added],
            "shapes": {"input_ids": list(ids.shape), "embedding_output": list(out.hidden_states[0].shape),
                       "last_hidden_state": list(out.last_hidden_state.shape), "cls_vector": list(cls.shape),
                       "logits_specialist": list(ls.shape), "logits_severity": list(lv.shape)},
            "cls_norm": float(cls.norm()),
            "logits_specialist": ls.tolist(), "logits_severity": lv.tolist(),
            "probs_specialist": ps.tolist(), "probs_severity": pv.tolist(),
            "pred_specialist": self.spec[int(ps.argmax())], "pred_severity": self.sev[int(pv.argmax())],
            "entropy_specialist": float(-(ps * ps.clamp_min(1e-12).log()).sum()),
            "entropy_severity": float(-(pv * pv.clamp_min(1e-12).log()).sum()),
            "inference_ms": round(ms, 1),
        }
