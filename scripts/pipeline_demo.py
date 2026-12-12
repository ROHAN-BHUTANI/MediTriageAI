"""CLI debug view of the full inference pipeline (text -> tokens -> ids -> mask -> shapes -> logits -> softmax).

Usage: python scripts/pipeline_demo.py "Mera bhut dard ho raha hai"   [--normalise] [--json out.json]
Real tokenizer + real checkpoint (see prototype/engine.py honesty note: the available checkpoint is untrained).
"""
import argparse, json, sys
sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prototype.engine import Engine, normalise

ap = argparse.ArgumentParser()
ap.add_argument("text", nargs="?", default="Mera bhut dard ho raha hai aur bukhar bhi hai")
ap.add_argument("--normalise", action="store_true")
ap.add_argument("--json")
a = ap.parse_args()
e = Engine()
info = e.info()
print("MODEL :", info["architecture"])
print(f"CKPT  : {info['checkpoint']}  epoch={info['epoch']} global_step={info['global_step']}  trained={info['trained']}")
if not info["trained"]:
    print("WARNING: checkpoint is a step-0 smoke export. Heads are UNTRAINED -> predictions below are mechanics only.")
print(f"VOCAB : {info['vocab_before']} + {info['added_tokens']} custom = {info['vocab_after']}; embedding matrix {info['embedding_matrix']}")
text = a.text
if a.normalise:
    text, ch = normalise(text); print("NORMALISED:", text, ch)
r = e.run(text)
print("\nTEXT  :", r["text"])
print("TOKENS:", r["tokens"]); print("IDS   :", r["ids"]); print("MASK  :", r["attention_mask"])
print("SEQ LEN:", r["seq_len"], "(truncated)" if r["truncated"] else "", "| custom-token hits:", r["custom_token_hits"])
print("SHAPES:", json.dumps(r["shapes"]))
print(f"CLS norm {r['cls_norm']:.3f}")
for name, lg, pr, lab in (("specialist", r["logits_specialist"], r["probs_specialist"], e.spec), ("severity", r["logits_severity"], r["probs_severity"], e.sev)):
    print(f"\n{name.upper()} logits/softmax (sorted):")
    for i in sorted(range(len(lab)), key=lambda i: -pr[i])[:5]:
        print(f"  {lab[i]:14s} logit={lg[i]:+.4f}  p={pr[i]:.4f}")
print(f"\nPRED  : specialist={r['pred_specialist']}  severity={r['pred_severity']}   ({r['inference_ms']} ms, CPU)")
print("NOT A MEDICAL DECISION. Research mechanics demo.")
if a.json:
    Path(a.json).write_text(json.dumps(r, indent=1), encoding="utf-8")
