"""Retrain the multi-task NN models with identical code/seeds, SAVE checkpoints, and evaluate the extended
missing-modality conditions (partial text, both degraded). Also checks reproducibility against the original run JSONs."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mm_ext import EXT, Degrader  # noqa: E402
from mm_lib import NS, NU, Data, ROOT, macro_f1, softmax, train_net  # noqa: E402
from run_mm import CONFIGS  # noqa: E402

KEEP = ["text_mt", "struct_mt", "concat_mt", "gated_plain_mt", "gated_ind_mt", "gated_aug_noind_mt", "concat_ind_aug_mt",
        "proposed_mt"]
OUT = ROOT / "results" / "mm" / "ext"
CK = ROOT / "results" / "mm" / "checkpoints"


def main():
    torch.set_num_threads(12)
    OUT.mkdir(parents=True, exist_ok=True)
    CK.mkdir(parents=True, exist_ok=True)
    D = Data()
    deg = Degrader(D)
    te = D.idx(2)
    yu, ys = D.urg[te], D.spec[te]
    st = ys >= 0
    for name in KEEP:
        kind, ind, aug, tasks = CONFIGS[name]
        for seed in (0, 1, 2):
            f = OUT / f"{name}_s{seed}.json"
            if f.exists():
                continue
            t0 = time.time()
            net, vbest, ep = train_net(D, kind, ind, aug, tasks, seed)
            torch.save(net.state_dict(), CK / f"{name}_s{seed}.pt")
            rng = np.random.default_rng(991 + seed)
            res = {"name": name, "seed": seed, "val_best": vbest, "epochs_run": ep, "conditions": {}}
            orig = json.load(open(ROOT / "results" / "mm" / "runs" / f"{name}_s{seed}.json"))
            for cond in ["complete"] + list(EXT):
                runs = []
                for _ in range(1 if cond == "complete" else 2):
                    if cond == "complete":
                        from mm_lib import build_inputs
                        e, x, m = build_inputs(D, te)
                    else:
                        e, x, m, _, _ = deg.inputs(D, te, cond, rng)
                    with torch.no_grad():
                        lu, ls = net(torch.from_numpy(e), torch.from_numpy(x), torch.from_numpy(m))
                    pu, ps = softmax(lu.numpy()), ls.numpy()
                    runs.append({"urg_macro_f1": macro_f1(yu, pu.argmax(1), NU),
                                 "critical_recall": float((pu.argmax(1)[yu == 3] == 3).mean()),
                                 "under_triage_rate": float((pu.argmax(1)[yu >= 2] <= 1).mean()),
                                 "spec_macro_f1": macro_f1(ys[st], ps[st].argmax(1), NS)})
                res["conditions"][cond] = {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}
            res["repro_urg_macro_f1_diff_vs_original"] = res["conditions"]["complete"]["urg_macro_f1"] - orig["urgency"]["macro_f1"]
            res["repro_spec_macro_f1_diff_vs_original"] = res["conditions"]["complete"]["spec_macro_f1"] - orig["specialist"]["macro_f1"]
            res["train_seconds"] = time.time() - t0
            f.write_text(json.dumps(res, indent=1))
            print(name, seed, "repro diff urg %.5f spec %.5f %.0fs" % (
                res["repro_urg_macro_f1_diff_vs_original"], res["repro_spec_macro_f1_diff_vs_original"], res["train_seconds"]),
                flush=True)


if __name__ == "__main__":
    main()
