"""Paired patient-grouped bootstrap: TF-IDF+retrieval (C) vs TF-IDF (A), same 3 seeds, on MIMIC sealed test and MC-MED zero-shot.

Inputs written by `FINAL=1 SEEDS=3 python scripts/ts_retrieval.py`. CRC threshold for C is calibrated once on MIMIC VAL-B.
Writes results/triagesafe/bootstrap_ret.json (aggregates only).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from triagesafe import data as D  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ts_bootstrap as TB  # noqa: E402
from ts_mcmed_shift import pooled_crc  # noqa: E402

OUT = D.ROOT / "results" / "triagesafe"


def main():
    va, te = D.load_split("val"), D.load_split("test")
    yva, yte = D.labels(va), D.labels(te)
    _, ib = D.grouped_halves(va, seed=0)
    PvaC = np.load(OUT / "probs_ret_C_val.npy")[ib]
    lams = {a: (pooled_crc(PvaC, yva[ib], a), TB.naive_lam(PvaC, yva[ib], a)) for a in TB.ALPHAS}
    gte = np.unique(te.subject_id.to_numpy(), return_inverse=True)[1]
    res = {"B": TB.B, "lams": {str(a): {"crc": l[0], "naive": l[1]} for a, l in lams.items()}}
    res["mimic_test_C_vs_A"] = TB.boot(np.load(OUT / "probs_ret_C_test.npy"), yte, gte, lams, Pb=np.load(OUT / "probs_ret_A_test.npy"))
    z = np.load(D.ROOT / "data" / "mc_med" / "shift_probs.npz")
    res["mcmed_C_vs_A"] = TB.boot(np.load(OUT / "probs_ret_C_mcmed.npy"), z["ym"], z["gm"], lams, Pb=np.load(OUT / "probs_ret_A_mcmed.npy"), seed=1)
    (OUT / "bootstrap_ret.json").write_text(json.dumps(res, indent=1))
    for k in ("mimic_test_C_vs_A", "mcmed_C_vs_A"):
        print(k)
        for m in ("macro_f1", "qwk", "critical_auroc", "balanced_acc", "crc_miss@0.05", "crc_flag@0.05"):
            v = res[k][m]
            print(f"  {m:16s} {v['point']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}]")
        print("  paired C-A:", {m: [round(v['diff_point'], 4), round(v['lo'], 4), round(v['hi'], 4)] for m, v in res[k]["paired_vs_v1"].items()})


if __name__ == "__main__":
    main()
