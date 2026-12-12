"""Extract REAL embedding rows (custom tokens, their anchors, reference words) from the legacy
step-0 MediTriageTransformer checkpoint into a small .npz for the workbench Embedding Lab.
Nothing is simulated: rows are read from the checkpoint tensor; base rows from the HF cache.
Usage: python scripts/extract_embedding_vectors.py --checkpoint <path to results/xlm_roberta_large/checkpoint.pt>
"""
import argparse, glob, hashlib, json, sys
from pathlib import Path
import numpy as np, torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
REF = ["▁pain", "▁fever", "▁breath", "▁heart", "▁doctor", "▁hello", "▁chest", "▁headache"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", default=str(ROOT / "reports/final_submission/workbench/legacy_step0_embedding_rows.npz"))
    a = ap.parse_args()
    from safetensors import safe_open
    from transformers import AutoTokenizer
    rep = json.load(open(ROOT / "reports/final_delivery/embedding_inspection/report.json", encoding="utf8"))
    tok = AutoTokenizer.from_pretrained("xlm-roberta-base", local_files_only=True)
    base_vocab = rep["base_vocab_size"]
    ck = torch.load(a.checkpoint, map_location="cpu", mmap=True, weights_only=False)
    sd = ck.get("model_state_dict") or ck.get("state_dict") or ck
    key = next(k for k in sd if k.endswith("word_embeddings.weight"))
    W = sd[key]
    assert W.shape[0] == rep["vocab_size_after_injection"], W.shape
    f = glob.glob(str(Path.home() / ".cache/huggingface/hub/models--xlm-roberta-base/snapshots/*/model.safetensors"))[0]
    with safe_open(f, "pt") as s:
        B = s.get_tensor(next(k for k in s.keys() if k.endswith("word_embeddings.weight"))).float()
    vocab = tok.get_vocab()
    names, ids, kinds, rows = [], [], [], []
    def add(n, i, k):
        if (i, k) in seen: return
        seen.add((i, k)); names.append(n); ids.append(i); kinds.append(k); rows.append(W[i].float().numpy())
    seen = set()
    for t in rep["custom_tokens"]:
        add(t["token"], t["token_id"], "custom")
    for t in rep["custom_tokens"]:
        if t.get("anchor_id") is not None and t["anchor_id"] < base_vocab:
            add(t["anchor"], t["anchor_id"], "anchor")
    for w in REF:
        if w in vocab and vocab[w] < base_vocab:
            add(w, vocab[w], "reference")
    ids_a = np.array(ids)
    orig = ids_a < base_vocab
    base_cos = np.full(len(ids), np.nan)
    for j, i in enumerate(ids):
        if i < base_vocab:
            base_cos[j] = float(torch.nn.functional.cosine_similarity(W[i].float(), B[i], dim=0))
    np.savez_compressed(a.out, names=np.array(names), ids=ids_a, kinds=np.array(kinds),
                        vectors=np.stack(rows).astype("float32"), cos_to_pretrained_base=base_cos,
                        meta=json.dumps({"source_checkpoint_sha256": hashlib.sha256(open(a.checkpoint, "rb").read()).hexdigest(),
                                         "epoch": ck.get("epoch") if isinstance(ck, dict) else None,
                                         "global_step": ck.get("global_step") if isinstance(ck, dict) else None,
                                         "embedding_key": key, "shape": list(W.shape),
                                         "note": "step-0 checkpoint: rows are initialisation, not trained"}))
    print("saved", a.out, len(names), "rows;", "max |1-cos| to pretrained for original rows:",
          float(np.nanmax(np.abs(1 - base_cos))))
if __name__ == "__main__":
    main()
