"""TriageSafe neural training (run on the GPU pod) + preflight (runs anywhere).

Preflight (no real training):   python scripts/ts_train.py --preflight
Full run on the pod:            python scripts/ts_train.py --name fusion_la --epochs 3
Ablations (see docs/EXPERIMENTS.md): --no-tabular, --tau 0, --gamma 0, --lang-aug 0

Evaluation conditions saved per run: english | hinglish | hindi | mixed | heldout_hinglish | heldout_hindi.
TEST metrics are computed only with --final (run once after choices are frozen).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from triagesafe import data as D  # noqa: E402
from triagesafe import multilingual as ML  # noqa: E402
from triagesafe.metrics import triage_metrics  # noqa: E402
from triagesafe.model import MultimodalTriage, OrdinalLogitAdjustedLoss  # noqa: E402

TRAIN_KEYS, HELD_KEYS = ML.split_keys()
# name -> (script, p, allowed lexicon keys). heldout_* use ONLY words never translated during augmentation.
CONDITIONS = {"english": (None, 0.0, None), "hinglish": ("hinglish", 1.0, None), "hindi": ("hindi", 1.0, None),
              "mixed": ("hinglish", 0.5, None), "heldout_hinglish": ("hinglish", 1.0, HELD_KEYS),
              "heldout_hindi": ("hindi", 1.0, HELD_KEYS)}


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


class TriageDS(Dataset):
    def __init__(self, texts, tab, y, lang_aug=0.0, seed=0):
        self.t, self.tab, self.y, self.aug = list(texts), tab, y, lang_aug
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.t)

    def __getitem__(self, i):
        text = self.t[i]
        if self.aug > 0 and self.rng.random() < self.aug:
            script = "hinglish" if self.rng.random() < 0.5 else "hindi"
            text = ML.render(text, script, p=float(self.rng.choice([0.5, 1.0])), rng=self.rng, allow=TRAIN_KEYS)
        return text, self.tab[i], self.y[i]


def make_collate(tok, max_len):
    def collate(batch):
        texts, tab, y = zip(*batch)
        enc = tok(list(texts), padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        return enc["input_ids"], enc["attention_mask"], torch.from_numpy(np.stack(tab)), torch.as_tensor(y)
    return collate


@torch.no_grad()
def predict(model, loader, device, amp_dtype):
    model.eval()
    out = []
    for ids, am, tab, _ in loader:
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
            lg = model(ids.to(device), am.to(device), tab.to(device))
        out.append(torch.softmax(lg.float(), -1).cpu().numpy())
    return np.concatenate(out)


def data_checks(tr, va, te):
    """Hard stops before any GPU hours are spent."""
    s = {n: set(d.subject_id) for n, d in (("train", tr), ("val", va), ("test", te))}
    assert not (s["train"] & s["val"]) and not (s["train"] & s["test"]) and not (s["val"] & s["test"]), "PATIENT LEAKAGE"
    for n, d in (("train", tr), ("val", va), ("test", te)):
        y = D.labels(d)
        assert set(np.unique(y)) == {0, 1, 2, 3, 4}, f"{n}: missing class"
        assert (d.chiefcomplaint.str.strip().str.len() > 0).all(), f"{n}: empty complaint"
    forbidden = {"hadm_id", "disposition", "outtime", "diagnosis", "icd_code", "dispensed_meds"}
    cols = set(tr.columns)
    assert not (forbidden & cols), f"post-triage leakage columns present: {forbidden & cols}"
    return {"train": len(tr), "val": len(va), "test": len(te),
            "class_counts_train": np.bincount(D.labels(tr), minlength=5).tolist(),
            "patient_overlap": 0, "post_triage_columns": []}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="fusion_la")
    ap.add_argument("--backbone", default="xlm-roberta-base")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--head-lr", type=float, default=5e-4)
    ap.add_argument("--max-len", type=int, default=32)
    ap.add_argument("--tau", type=float, default=1.0)
    ap.add_argument("--gamma", type=float, default=0.5)
    ap.add_argument("--under-weight", type=float, default=1.5)
    ap.add_argument("--lang-aug", type=float, default=0.3)
    ap.add_argument("--no-tabular", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--preflight", action="store_true")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--test-conds", default="english,mixed",
                    help="comma list of language conditions to score on TEST ('all' for every condition)")
    ap.add_argument("--eval-limit", type=int, default=0, help="SMOKE TEST ONLY: truncate val-B / test rows")
    ap.add_argument("--out", default="results/triagesafe")
    a = ap.parse_args()

    if a.final and (D.ROOT / a.out / a.name / "probs_english_test.npy").exists():
        # Unseal TEST for an already-trained run: NO retraining, NO re-selection - just score saved probabilities.
        d0 = D.ROOT / a.out / a.name
        te_, va_ = D.load_split("test"), D.load_split("val")
        yte_, yva_ = D.labels(te_), D.labels(va_)
        _, ib_ = D.grouped_halves(va_, seed=0)
        if a.eval_limit:
            te_, yte_, ib_ = te_.iloc[:a.eval_limit], yte_[:a.eval_limit], ib_[:a.eval_limit]
        res = {"args": vars(a), "conditions": {}}
        for c in CONDITIONS:
            tf_ = d0 / f"probs_{c}_test.npy"
            if not tf_.exists():
                continue
            pt_, pv_ = np.load(tf_), np.load(d0 / f"probs_{c}_val.npy")
            res["conditions"][c] = {"valB": triage_metrics(yva_[ib_], pv_[ib_].argmax(1), pv_[ib_]),
                                    "test": triage_metrics(yte_, pt_.argmax(1), pt_)}
            print(c, "TEST macro-F1 =", round(res["conditions"][c]["test"]["macro_f1"], 4))
        (d0 / "metrics_final.json").write_text(json.dumps(res, indent=2))
        return

    seed_all(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    out = D.ROOT / a.out / a.name
    out.mkdir(parents=True, exist_ok=True)

    tr, va, te = D.load_split("train"), D.load_split("val"), D.load_split("test")
    report = {"device": str(device), "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
              "torch": torch.__version__, "checks": data_checks(tr, va, te)}
    print("data checks PASSED:", json.dumps(report["checks"]))

    ytr, yva, yte = D.labels(tr), D.labels(va), D.labels(te)
    prior = D.class_prior(ytr)
    Xtr, stats = D.neural_tabular(tr)
    Xva, _ = D.neural_tabular(va, stats)
    Xte, _ = D.neural_tabular(te, stats)
    assert np.isfinite(Xtr).all() and np.isfinite(Xva).all() and np.isfinite(Xte).all(), "NaN/Inf in tabular features"
    ia, ib = D.grouped_halves(va, seed=0)
    if a.eval_limit:  # smoke test only
        te, yte, Xte = te.iloc[:a.eval_limit].reset_index(drop=True), yte[:a.eval_limit], Xte[:a.eval_limit]
        ia, ib = ia[:a.eval_limit], ib[:a.eval_limit]

    n_tr = a.max_train or (512 if a.preflight else len(tr))
    sel = np.random.default_rng(a.seed).permutation(len(tr))[:n_tr]
    from transformers import AutoTokenizer, get_cosine_schedule_with_warmup
    tok = AutoTokenizer.from_pretrained(a.backbone)
    coll = make_collate(tok, a.max_len)
    ds_tr = TriageDS(tr.chiefcomplaint.to_numpy()[sel], Xtr[sel], ytr[sel], a.lang_aug, a.seed)
    dl_tr = DataLoader(ds_tr, batch_size=a.bs, shuffle=True, num_workers=0 if a.preflight else a.workers,
                       collate_fn=coll, drop_last=True, pin_memory=device.type == "cuda")

    model = MultimodalTriage(a.backbone, Xtr.shape[1], 5, use_tabular=not a.no_tabular).to(device)
    loss_fn = OrdinalLogitAdjustedLoss(prior, a.tau, a.gamma, a.under_weight).to(device)
    enc_params = list(model.encoder.parameters())
    head_params = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    opt = torch.optim.AdamW([{"params": enc_params, "lr": a.lr}, {"params": head_params, "lr": a.head_lr}], weight_decay=0.01)
    steps = (a.epochs if not a.preflight else 1) * len(dl_tr)
    if a.preflight:
        steps = min(steps, int(__import__("os").environ.get("PF_STEPS", 12)))
    sched = get_cosine_schedule_with_warmup(opt, int(0.06 * steps), steps)
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda" and amp_dtype == torch.float16))

    def eval_cond(df, X, cond, idx=None):
        script, p, allow = CONDITIONS[cond]
        texts = df.chiefcomplaint.tolist() if script is None else ML.render_series(df.chiefcomplaint, script, p, allow=allow)
        if idx is not None:
            texts = [texts[i] for i in idx]; X = X[idx]
        dl = DataLoader(TriageDS(texts, X, np.zeros(len(texts), dtype=np.int64)), batch_size=512, shuffle=False,
                        collate_fn=coll, num_workers=0 if a.preflight else a.workers)
        return predict(model, dl, device, amp_dtype)

    log, step, t0, best = [], 0, time.time(), -1.0
    for ep in range(1 if a.preflight else a.epochs):
        model.train()
        for ids, am, tab, y in dl_tr:
            ids, am, tab, y = ids.to(device), am.to(device), tab.to(device), y.to(device)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                lg = model(ids, am, tab)
            loss, parts = loss_fn(lg.float(), y)
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at step {step}")
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not torch.isfinite(gn):
                raise RuntimeError(f"non-finite grad at step {step}")
            scaler.step(opt); scaler.update(); sched.step(); step += 1
            if step % 50 == 0 or a.preflight:
                rec = {"step": step, "loss": float(loss), "ce": float(parts["ce"]), "eod": float(parts["eod"]), "gn": float(gn)}
                log.append(rec); print(rec)
            if a.preflight and step >= steps:
                break
        if a.preflight:
            break
        pva = eval_cond(va, Xva, "english", ia)
        f1 = triage_metrics(yva[ia], pva.argmax(1))["macro_f1"]
        print(f"epoch {ep+1}: valA macro-F1 (argmax)={f1:.4f}  elapsed={time.time()-t0:.0f}s")
        if f1 > best:
            best = f1; torch.save({k: v.cpu() for k, v in model.state_dict().items()}, out / "best.pt")

    elapsed = time.time() - t0
    if a.preflight:
        sps = (step * a.bs) / max(elapsed, 1e-6)
        report["preflight"] = {
            "steps": step, "samples_per_sec": sps, "loss_first": log[0]["loss"], "loss_last": log[-1]["loss"],
            "est_minutes_per_epoch_full_train": len(tr) / sps / 60,
            "est_hours_3_epochs": 3 * len(tr) / sps / 3600,
            "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else None,
        }
        # forward-only multilingual sanity: every condition must produce finite probabilities
        for c in CONDITIONS:
            p = eval_cond(va, Xva, c, ia[:256])
            assert np.isfinite(p).all() and np.allclose(p.sum(1), 1, atol=1e-3)
        report["multilingual_forward_ok"] = True
        (out / "preflight.json").write_text(json.dumps(report, indent=2))
        print("PREFLIGHT PASSED ->", out / "preflight.json")
        print(json.dumps(report["preflight"], indent=2))
        return

    model.load_state_dict(torch.load(out / "best.pt")); model.to(device)
    result = {"args": vars(a), "prior": prior.tolist(), "train_minutes": elapsed / 60, "log": log, "conditions": {}}
    test_conds = set(CONDITIONS) if a.test_conds == "all" else set(a.test_conds.split(","))
    for c in CONDITIONS:
        pv = np.full((len(va), 5), np.nan, dtype=np.float32)   # only VAL-B rows are scored (VAL-A drove early stopping)
        pv[ib] = eval_cond(va, Xva, c, ib)
        np.save(out / f"probs_{c}_val.npy", pv)
        entry = {"valB": triage_metrics(yva[ib], pv[ib].argmax(1), pv[ib])}
        if c in test_conds:
            pt = eval_cond(te, Xte, c)
            np.save(out / f"probs_{c}_test.npy", pt.astype(np.float32))
            if a.final:
                entry["test"] = triage_metrics(yte, pt.argmax(1), pt)
        result["conditions"][c] = entry
        print(c, "valB macro-F1 =", round(entry["valB"]["macro_f1"], 4))
    (out / ("metrics_final.json" if a.final else "metrics_dev.json")).write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
