# -*- coding: utf-8 -*-
"""Bounded exploratory fine-tuning of pretrained xlm-roberta-base for 7-class urgency (U1-U5, INSUFF, OOS) on HX v1.2, split S2.
Train = S2 train only. Checkpoint selection = S2 dev macro-F1 (present classes). S2 eval is NEVER touched here.
All partitions were exposed in earlier review; nothing here is a sealed test. Synthetic AI-authored data."""
import argparse, json, random, sys, time
from pathlib import Path
import numpy as np, torch, transformers
from sklearn.metrics import f1_score
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/hx"))
from exp_baselines_s2 import load, URG  # noqa

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(ROOT / "results/xlmr_base_hx_urgency"))
ap.add_argument("--epochs", type=int, default=3)
ap.add_argument("--lr", type=float, default=2e-5)
ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--maxlen", type=int, default=64)
ap.add_argument("--seed", type=int, default=20261214)
ap.add_argument("--freeze_embeddings", type=int, default=1)
ap.add_argument("--max_steps", type=int, default=0, help="smoke test only")
a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
torch.set_num_threads(12)
MODEL = "xlm-roberta-base"
tok = transformers.AutoTokenizer.from_pretrained(MODEL)
model = transformers.AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=len(URG), id2label=dict(enumerate(URG)), label2id={l: i for i, l in enumerate(URG)})
if a.freeze_embeddings:
    for p in model.roberta.embeddings.parameters():
        p.requires_grad = False
docs = load()
tr = [d for d in docs if d["part"] == "train"]; dv = [d for d in docs if d["part"] == "dev"]
L = {l: i for i, l in enumerate(URG)}
def enc(ds):
    e = tok([d["text"] for d in ds], truncation=True, max_length=a.maxlen, padding=False)
    return e["input_ids"], [L[d["urg"]] for d in ds]
Xtr, ytr = enc(tr); Xdv, ydv = enc(dv)
trunc = sum(len(tok(d["text"])["input_ids"]) > a.maxlen for d in tr + dv)
cnt = np.bincount(ytr, minlength=len(URG)); w = torch.tensor(len(ytr) / (len(URG) * np.maximum(cnt, 1)), dtype=torch.float)  # 'balanced', same as TF-IDF baseline
lossf = torch.nn.CrossEntropyLoss(weight=w)
def batch(ids):
    m = max(len(x) for x in ids)
    return (torch.tensor([x + [tok.pad_token_id] * (m - len(x)) for x in ids]), torch.tensor([[1] * len(x) + [0] * (m - len(x)) for x in ids]))
params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
spe = (len(Xtr) + a.bs - 1) // a.bs; total = spe * a.epochs
sched = transformers.get_linear_schedule_with_warmup(opt, int(0.1 * total), total)
def predict(X):
    model.eval(); P = []
    order = sorted(range(len(X)), key=lambda i: len(X[i]))
    with torch.no_grad():
        for s in range(0, len(X), 64):
            ii = order[s:s + 64]; ids, am = batch([X[i] for i in ii])
            P += list(zip(ii, model(input_ids=ids, attention_mask=am).logits.argmax(-1).tolist()))
    r = [0] * len(X)
    for i, p in P: r[i] = p
    return r
cfg = dict(model=MODEL, task="urgency 7-class", labels=URG, **{k: v for k, v in vars(a).items()}, n_train=len(Xtr), n_dev=len(Xdv), class_counts_train=dict(zip(URG, map(int, cnt))), n_truncated_train_dev=int(trunc),
           loss="weighted cross-entropy (balanced)", versions=dict(torch=torch.__version__, transformers=transformers.__version__, python=sys.version.split()[0]), device="cpu",
           trainable_params=int(sum(p.numel() for p in params)), total_params=int(sum(p.numel() for p in model.parameters())))
json.dump(cfg, open(out / "config.json", "w"), indent=1)
log = []; best = -1; step = 0; t0 = time.time(); rng = random.Random(a.seed)
for ep in range(1, a.epochs + 1):
    model.train(); idx = list(range(len(Xtr))); rng.shuffle(idx)
    for s in range(0, len(idx), a.bs):
        ii = idx[s:s + a.bs]; ids, am = batch([Xtr[i] for i in ii])
        loss = lossf(model(input_ids=ids, attention_mask=am).logits, torch.tensor([ytr[i] for i in ii]))
        loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step(); opt.zero_grad(); step += 1
        if step % 10 == 0: print(f"ep{ep} step{step}/{total} loss {loss.item():.3f} {time.time()-t0:.0f}s", flush=True)
        if a.max_steps and step >= a.max_steps: print("smoke done", time.time() - t0); sys.exit(0)
    pd_ = predict(Xdv); present = sorted(set(ydv))
    f1 = float(f1_score(ydv, pd_, labels=present, average="macro", zero_division=0)); acc = float(np.mean(np.array(ydv) == np.array(pd_)))
    log.append(dict(epoch=ep, step=step, last_loss=float(loss.item()), dev_macro_f1_present=round(f1, 4), dev_accuracy=round(acc, 4), seconds=round(time.time() - t0)))
    print(log[-1], flush=True); json.dump(log, open(out / "train_log.json", "w"), indent=1)
    if f1 > best:
        best = f1; torch.save({k: v for k, v in model.state_dict().items()}, out / "best_checkpoint.pt"); json.dump(dict(selected_epoch=ep, dev_macro_f1_present=f1), open(out / "selected.json", "w"))
print("done best dev macro-F1", best)
