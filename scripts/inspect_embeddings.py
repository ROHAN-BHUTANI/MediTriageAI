"""Inspect Hinglish custom-token embeddings using the REAL tokenizer and REAL weights.

Nothing here is simulated. Two evidence sources are read:
  1. Pretrained xlm-roberta-base (local HF cache) + the repo's own injection plan
     (src/vocab_injection.py: add_tokens -> resize -> clone anchor row). This reproduces the
     *initialisation* state of the custom tokens.
  2. Optionally a trained/smoke checkpoint (--checkpoint) whose word-embedding matrix is read
     directly (torch.load mmap) to see where the rows actually are after training.

It also checks the 7 tokens named in the submitted report (drd, bkar, shans, bhut, darad,
tabiyat, shikayat) and reports which of them the repository implementation really adds.

Usage:
  python scripts/inspect_embeddings.py
  python scripts/inspect_embeddings.py --checkpoint results/emergent_path_triage/checkpoint.pt
Outputs (default reports/final_delivery/embedding_inspection/): report.json, report.md, pca.png
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

REPORT_TOKENS = ["drd", "bkar", "shans", "bhut", "darad", "tabiyat", "shikayat"]
REPORT_ANCHORS = {"drd": "pain", "bkar": "fever", "shans": "breath"}  # from report Fig. 3.1


def load_base_embeddings(model_name: str) -> torch.Tensor:
    from safetensors import safe_open

    pat = Path.home() / ".cache/huggingface/hub" / f"models--{model_name.replace('/', '--')}/snapshots/*/model.safetensors"
    files = glob.glob(str(pat))
    if not files:
        raise SystemExit(f"{model_name} not in local HF cache ({pat}); download it first.")
    with safe_open(files[0], "pt") as s:
        key = next(k for k in s.keys() if k.endswith("word_embeddings.weight"))
        return s.get_tensor(key).float().clone()


def cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(torch.nn.functional.cosine_similarity(a, b, dim=0))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="xlm-roberta-base")
    ap.add_argument("--checkpoint", default=None, help="optional .pt with encoder.embeddings.word_embeddings.weight")
    ap.add_argument("--out", default=str(ROOT / "reports/final_delivery/embedding_inspection"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    from transformers import AutoTokenizer
    from src.vocab_injection import build_vocab_injection_plan

    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    base_vocab = len(tok)
    plan = build_vocab_injection_plan(tok)
    tok.add_tokens([v for _, v in plan.chunks_to_add])
    vocab = tok.get_vocab()
    W0 = load_base_embeddings(args.model)
    assert W0.shape[0] == base_vocab, (W0.shape, base_vocab)

    # Reproduce the repo initialisation: new row = clone of anchor row.
    W = torch.zeros(len(tok), W0.shape[1])
    W[: W0.shape[0]] = W0
    added = sorted({v for _, v in plan.chunks_to_add}, key=lambda t: vocab[t])
    for variant in added:
        anchor = plan.init_mapping.get(variant)
        if anchor is not None and anchor in vocab and vocab[anchor] < base_vocab:
            W[vocab[variant]] = W0[vocab[anchor]]

    ck_W = None
    if args.checkpoint:
        ck = torch.load(args.checkpoint, map_location="cpu", mmap=True, weights_only=False)
        sd = ck.get("model_state_dict") or ck.get("state_dict") or ck
        key = next(k for k in sd if k.endswith("word_embeddings.weight"))
        ck_W = sd[key].float()
        if ck_W.shape[0] != len(tok):
            raise SystemExit(f"checkpoint embedding rows {ck_W.shape[0]} != tokenizer {len(tok)}")

    rows, anchors_used = [], []
    for variant in added:
        anchor = plan.init_mapping.get(variant)
        vid = vocab[variant]
        aid = vocab.get(anchor)
        anchored = aid is not None and aid < base_vocab  # anchor must be an ORIGINAL single-token word
        r = {
            "token": variant, "token_id": vid, "anchor": anchor, "anchor_id": aid,
            "anchored": bool(anchored),
            "init_norm": float(W[vid].norm()) if anchored else None,
            "init_cos_to_anchor": cos(W[vid], W0[aid]) if anchored else None,
            "pieces_before_injection": AutoTokenizer.from_pretrained(args.model, local_files_only=True).tokenize(variant),
        }
        if ck_W is not None:
            r["ckpt_norm"] = float(ck_W[vid].norm())
            if anchored:
                r["ckpt_cos_to_init"] = cos(ck_W[vid], W[vid])
                r["ckpt_cos_to_anchor_ckpt_row"] = cos(ck_W[vid], ck_W[aid])
                r["ckpt_l2_move_from_init"] = float((ck_W[vid] - W[vid]).norm())
        rows.append(r)
        if anchor:
            anchors_used.append(anchor)

    report_tok = {}
    for t in REPORT_TOKENS:
        report_tok[t] = {
            "added_by_repo_plan": t in added,
            "already_in_base_vocab": t in AutoTokenizer.from_pretrained(args.model, local_files_only=True).get_vocab(),
            "token_id_after_injection": vocab.get(t),
            "plan_anchor": plan.init_mapping.get(t),
            "report_anchor": REPORT_ANCHORS.get(t),
            "base_tokenisation": AutoTokenizer.from_pretrained(args.model, local_files_only=True).tokenize(t),
        }

    # PCA over added tokens + their anchors + a few reference words (real rows only)
    from sklearn.decomposition import PCA

    ref_words = ["▁pain", "▁fever", "▁breath", "▁heart", "▁doctor", "▁hello"]
    ref = [(w, vocab[w]) for w in ref_words if w in vocab]
    pts = [(r["token"], r["token_id"], "custom") for r in rows if r["anchored"]]
    pts += [(r["anchor"], r["anchor_id"], "anchor") for r in rows if r["anchored"]]
    pts += [(w, i, "reference") for w, i in ref]
    seen, uniq = set(), []
    for p in pts:
        if (p[1], p[2]) not in seen:
            seen.add((p[1], p[2])); uniq.append(p)
    src = ck_W if ck_W is not None else W
    X = src[[p[1] for p in uniq]].numpy()
    xy = PCA(n_components=2, random_state=0).fit_transform(X)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 7))
    colors = {"custom": "tab:red", "anchor": "tab:blue", "reference": "tab:gray"}
    for kind, c in colors.items():
        idx = [i for i, p in enumerate(uniq) if p[2] == kind]
        ax.scatter(xy[idx, 0], xy[idx, 1], c=c, label=kind, s=40)
        for i in idx:
            ax.annotate(uniq[i][0], xy[i], fontsize=7)
    ax.set_title(("Checkpoint" if ck_W is not None else "Initialisation (anchor-clone)") + " embeddings, PCA-2D of real rows\n"
                 "Custom tokens start exactly on their anchors; PCA overlaps are expected at init")
    ax.legend()
    fig.savefig(out / "pca.png", dpi=140, bbox_inches="tight")

    result = {
        "model": args.model, "base_vocab_size": base_vocab, "vocab_size_after_injection": len(tok),
        "n_added_tokens": len(added), "embedding_dim": int(W.shape[1]),
        "embedding_matrix_shape_after_resize": list(W.shape),
        "n_distinct_anchors": len(set(anchors_used)),
        "n_anchored": sum(r["anchored"] for r in rows), "n_unanchored_random_init": sum(not r["anchored"] for r in rows),
        "report_tokens": report_tok, "custom_tokens": rows,
        "checkpoint": args.checkpoint, "checkpoint_embedding_shape": list(ck_W.shape) if ck_W is not None else None,
        "provenance": "init state reconstructed from pretrained weights via src/vocab_injection.py; checkpoint rows read directly if given",
    }
    (out / "report.json").write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")

    md = [f"# Embedding inspection ({args.model})", "",
          f"- base vocab {base_vocab} -> {len(tok)} after injecting **{len(added)}** tokens; dim {W.shape[1]}",
          f"- distinct anchors: {len(set(anchors_used))}; anchored rows: {sum(r['anchored'] for r in rows)}; NOT anchored (anchor is not an original single-token word, so row keeps the HF resize init): {sum(not r['anchored'] for r in rows)}", "",
          "## Tokens named in the submitted report", "",
          "| token | added by repo plan | already in base vocab | id | plan anchor | report anchor |", "|---|---|---|---|---|---|"]
    for t, v in report_tok.items():
        md.append(f"| {t} | {v['added_by_repo_plan']} | {v['already_in_base_vocab']} | {v['token_id_after_injection']} | {v['plan_anchor']} | {v['report_anchor']} |")
    md += ["", "## Added tokens (first 60)", "", "| token | id | anchor | anchored | init cos | init norm |" + (" ckpt cos->init | ckpt norm |" if ck_W is not None else ""),
           "|---|---|---|---|---|---|" + ("---|---|" if ck_W is not None else "")]
    for r in rows[:60]:
        line = f"| {r['token']} | {r['token_id']} | {r['anchor']} | {r['anchored']} | {r['init_cos_to_anchor'] if r['init_cos_to_anchor'] is None else round(r['init_cos_to_anchor'],4)} | {'-' if r['init_norm'] is None else format(r['init_norm'],'.3f')} |"
        if ck_W is not None:
            line += f" {'-' if 'ckpt_cos_to_init' not in r else format(r['ckpt_cos_to_init'],'.4f')} | {r['ckpt_norm']:.3f} |"
        md.append(line)
    (out / "report.md").write_text("\n".join(md), encoding="utf-8")
    print(f"added={len(added)} dim={W.shape[1]} out={out}")
    for t, v in report_tok.items():
        print(f"  {t:9s} added={v['added_by_repo_plan']!s:5} in_base={v['already_in_base_vocab']!s:5} id={v['token_id_after_injection']} anchor={v['plan_anchor']}")


if __name__ == "__main__":
    main()
