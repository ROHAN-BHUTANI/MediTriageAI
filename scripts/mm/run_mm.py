"""Run MC-MED multimodal multi-task experiments. Model selection on validation only; test scored after training.
Usage: python -I scripts/mm/run_mm.py [--seeds 0 1 2 3 4] [--only name ...]"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mm_lib import (NS, NU, URG, Data, ROOT, escalation, fit_temp, infer_ms_per_1k, predict, report, softmax,  # noqa: E402
                    train_net, urgency_extra, macro_f1)

CONFIGS = {  # name: (kind, use_ind, aug, tasks)
    "text_mt": ("text", False, False, ("urg", "spec")),
    "struct_mt": ("struct", False, False, ("urg", "spec")),
    "concat_mt": ("concat", False, False, ("urg", "spec")),
    "concat_st_urg": ("concat", False, False, ("urg",)),
    "concat_st_spec": ("concat", False, False, ("spec",)),
    "gated_plain_mt": ("gated", False, False, ("urg", "spec")),
    "gated_ind_mt": ("gated", True, False, ("urg", "spec")),
    "gated_aug_noind_mt": ("gated", False, True, ("urg", "spec")),
    "concat_ind_aug_mt": ("concat", True, True, ("urg", "spec")),
    "proposed_mt": ("gated", True, True, ("urg", "spec")),
    "proposed_st_urg": ("gated", True, True, ("urg",)),
    "proposed_st_spec": ("gated", True, True, ("spec",)),
}
CONDS = {"vit10": (0.1, False), "vit30": (0.3, False), "vit50": (0.5, False), "vit100": (1.0, False), "text_drop": (0.0, True)}
OUT = ROOT / "results" / "mm" / "runs"


def evaluate(net, D, name, seed, tasks):
    va, te = D.idx(1), D.idx(2)
    lu_v, ls_v = predict(net, D, va)
    lu_t, ls_t = predict(net, D, te)
    yu_t, ys_t = D.urg[te], D.spec[te]
    sv, st = D.spec[va] >= 0, ys_t >= 0
    r = {"name": name, "seed": seed, "tasks": list(tasks)}
    Tu = fit_temp(lu_v, D.urg[va])
    Ts = fit_temp(ls_v[sv], D.spec[va][sv])
    Pu, Pu_ts = softmax(lu_t), softmax(lu_t / Tu)
    Ps, Ps_ts = softmax(ls_t[st]), softmax(ls_t[st] / Ts)
    r["urgency"] = report(Pu, yu_t, NU, URG)
    r["urgency"].update(urgency_extra(Pu, yu_t))
    r["urgency"]["ece_temp_scaled"] = report(Pu_ts, yu_t, NU)["ece"]
    r["urgency"]["temperature"] = Tu
    r["specialist"] = report(Ps, ys_t[st], NS)
    r["specialist"]["ece_temp_scaled"] = report(Ps_ts, ys_t[st], NS)["ece"]
    r["specialist"]["temperature"] = Ts
    r["escalation"] = {f"cov{int(c * 100)}": escalation(softmax(lu_v), D.urg[va], Pu, yu_t, c) for c in (0.9, 0.8, 0.6)}
    rob = {}
    rng = np.random.default_rng(777 + seed)
    for cn, (p, td) in CONDS.items():
        runs = []
        for _ in range(2 if not td and p < 1 else 1):
            em = rng.random((len(te), 6)) < p if p > 0 else None
            if p >= 1:
                em = np.ones((len(te), 6), bool)
            dt = np.ones(len(te), bool) if td else None
            lu, ls = predict(net, D, te, extra_miss=em, drop_text=dt)
            Pq = softmax(lu)
            runs.append({"urg_macro_f1": macro_f1(yu_t, Pq.argmax(1), NU),
                         "critical_recall": float((Pq.argmax(1)[yu_t == 3] == 3).mean()),
                         "under_triage_rate": float((Pq.argmax(1)[yu_t >= 2] <= 1).mean()),
                         "spec_macro_f1": macro_f1(ys_t[st], ls[st].argmax(1), NS)})
        rob[cn] = {k: float(np.mean([x[k] for x in runs])) for k in runs[0]}
    r["robustness"] = rob
    r["inference_ms_per_1000"] = infer_ms_per_1k(net, D, te)
    r["params"] = int(sum(p.numel() for p in net.parameters()))
    return r, Pu, Ps, ys_t >= 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    torch.set_num_threads(12)
    OUT.mkdir(parents=True, exist_ok=True)
    D = Data()
    for name, (kind, ind, aug, tasks) in CONFIGS.items():
        if a.only and name not in a.only:
            continue
        for seed in a.seeds:
            f = OUT / f"{name}_s{seed}.json"
            if f.exists():
                continue
            t0 = time.time()
            net, vbest, ep = train_net(D, kind, ind, aug, tasks, seed)
            r, Pu, Ps, st = evaluate(net, D, name, seed, tasks)
            r.update({"val_best": vbest, "epochs_run": ep, "train_seconds": time.time() - t0, "kind": kind,
                      "missing_indicators": ind, "mask_augmentation": aug})
            np.savez_compressed(OUT / f"{name}_s{seed}_test_probs.npz", urg=Pu.astype(np.float32), spec=Ps.astype(np.float32))
            f.write_text(json.dumps(r, indent=1))
            print(name, seed, "ep", ep, "urgF1 %.3f specF1 %.3f ECE %.3f %.0fs" % (
                r["urgency"]["macro_f1"], r["specialist"]["macro_f1"], r["urgency"]["ece"], r["train_seconds"]), flush=True)


if __name__ == "__main__":
    main()
