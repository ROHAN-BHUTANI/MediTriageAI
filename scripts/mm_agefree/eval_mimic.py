"""Run the 24 age-free checkpoints UNCHANGED on the MIMIC cohort (no recalibration, no thresholds). Saves per-checkpoint probabilities."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import af_lib  # noqa: E402
af_lib.patch()
from af_lib import OUTD, DataAF  # noqa: E402
from mm_lib import ROOT, Net, softmax  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts" / "mm"))
from run_mm import CONFIGS  # noqa: E402
from train_af import ARCHS, SEEDS  # noqa: E402


class MimicData:
    def __init__(self, D):
        z = np.load(OUTD / "mimic_cohort.npz")
        self.urg, self.subject = z["urg"], z["subject"]
        self.vit = z["vit"]
        self.med, self.std = D.med, D.std  # MC-MED training statistics only
        self.nat_missing = np.isnan(self.vit)
        self.vz = np.where(self.nat_missing, 0.0, (self.vit - self.med) / self.std).astype(np.float32)
        self.other = z["other"]
        self.emb = z["emb"][z["cc_id"]]
        self.text_missing = (self.emb == 0).all(1)


def main():
    torch.set_num_threads(12)
    from mm_lib import build_inputs
    D = DataAF()
    M = MimicData(D)
    n = len(M.urg)
    out = OUTD / "mimic_probs"
    out.mkdir(exist_ok=True)
    for name in ARCHS:
        kind, ind, aug, tasks = CONFIGS[name]
        for seed in SEEDS:
            f = out / f"{name}_s{seed}.npz"
            if f.exists():
                continue
            net = af_lib.NetAF(kind, ind)
            net.load_state_dict(torch.load(OUTD / "checkpoints" / f"{name}_s{seed}.pt", weights_only=True))
            net.eval()
            P = []
            for i in range(0, n, 50000):
                ix = np.arange(i, min(n, i + 50000))
                e, x, m = (torch.from_numpy(a) for a in build_inputs(M, ix))
                with torch.no_grad():
                    P.append(softmax(net(e, x, m)[0].numpy()))
            np.savez_compressed(f, urg=np.concatenate(P).astype(np.float32))
            print("mimic", name, seed, flush=True)


if __name__ == "__main__":
    main()
