"""Train the 8 multi-task architectures x seeds 0-2 WITHOUT age, on MC-MED only; evaluate on the MC-MED test split.
Never reads MIMIC. Saves checkpoints to results/mm_agefree/checkpoints (new directory; refuses to overwrite)."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import af_lib  # noqa: E402
af_lib.patch()
from af_lib import OUTD, DataAF  # noqa: E402
from mm_lib import NS, NU, URG, ROOT, predict, report, softmax, train_net, urgency_extra, macro_f1  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts" / "mm"))
from run_mm import CONFIGS  # noqa: E402

ARCHS = ["text_mt", "struct_mt", "concat_mt", "gated_plain_mt", "gated_ind_mt", "gated_aug_noind_mt", "concat_ind_aug_mt", "proposed_mt"]
SEEDS = (0, 1, 2)


def main():
    torch.set_num_threads(12)
    (OUTD / "checkpoints").mkdir(parents=True, exist_ok=True)
    (OUTD / "runs").mkdir(exist_ok=True)
    D = DataAF()
    te = D.idx(2)
    yu, ys = D.urg[te], D.spec[te]
    st = ys >= 0
    for name in ARCHS:
        kind, ind, aug, tasks = CONFIGS[name]
        for seed in SEEDS:
            f = OUTD / "runs" / f"{name}_s{seed}.json"
            if f.exists():
                continue
            t0 = time.time()
            net, vbest, ep = train_net(D, kind, ind, aug, tasks, seed)
            ck = OUTD / "checkpoints" / f"{name}_s{seed}.pt"
            assert not ck.exists()
            torch.save(net.state_dict(), ck)
            lu, ls = predict(net, D, te)
            Pu, Ps = softmax(lu), softmax(ls[st])
            r = {"name": name, "seed": seed, "variant": "age_free_v1", "val_best": vbest, "epochs_run": ep,
                 "train_seconds": time.time() - t0, "struct_input_dim": 11 + (6 if ind else 0),
                 "urgency": report(Pu, yu, NU, URG), "specialist": report(Ps, ys[st], NS)}
            r["urgency"].update(urgency_extra(Pu, yu))
            np.savez_compressed(OUTD / "runs" / f"{name}_s{seed}_mcmed_test_probs.npz", urg=Pu.astype(np.float32), spec=Ps.astype(np.float32))
            f.write_text(json.dumps(r, indent=1))
            print(name, seed, "ep", ep, "urgF1 %.3f specF1 %.3f %.0fs" % (r["urgency"]["macro_f1"], r["specialist"]["macro_f1"], r["train_seconds"]), flush=True)


if __name__ == "__main__":
    main()
