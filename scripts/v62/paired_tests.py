"""Paired M1-vs-M0 comparison on the v6.2 TEST raw arrays (exact McNemar on attainment, bootstrap CI for flag-rate difference).
Reads results/v62/raw_real_test.npz; writes results/v62/paired_tests.json unless it exists (identical to the file produced in the study).
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

OUT = Path(__file__).resolve().parents[2] / "results" / "v62"
target = OUT / "paired_tests.json"
if target.exists():
    sys.exit("refusing to overwrite " + str(target))
r = np.load(OUT / "raw_real_test.npz")
rng = np.random.default_rng(1)
out = {}
for mod in "CA":
    for K in (16, 32):
        a = r[f"{mod}_K{K}_M0_v61_R"] <= 0.05
        b = r[f"{mod}_K{K}_M1_deff_R"] <= 0.05
        n01, n10 = int((~a & b).sum()), int((a & ~b).sum())
        fd = r[f"{mod}_K{K}_M1_deff_flag"] - r[f"{mod}_K{K}_M0_v61_flag"]
        bs = [fd[rng.integers(0, len(fd), len(fd))].mean() for _ in range(2000)]
        out[f"{mod}_K{K}"] = dict(only_M1=n01, only_M0=n10, mcnemar_p=float(binomtest(n01, n01 + n10, 0.5).pvalue),
                                  flag_diff=float(fd.mean()), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
target.write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
