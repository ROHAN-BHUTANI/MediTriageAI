"""Paper figure: (a) miss rate vs flag rate for random / TF-IDF (A) / retrieval (C) at MC-MED and MIMIC test; (b) reliability of P(critical).
Reads saved probabilities (not committed). Writes paper/fig_triage.pdf and .png."""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from triagesafe import data as D  # noqa: E402
from triagesafe import crc  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ts_mcmed_shift import load_mcmed  # noqa: E402

OUT = D.ROOT / "results" / "triagesafe"
s = lambda P: P[:, 0] + P[:, 1]
te = D.load_split("test")
yte = D.labels(te) <= 1
_, _, ym, _ = load_mcmed()
ymc = ym <= 1
data = {"MIMIC test": (yte, {k: s(np.load(OUT / f"probs_ret_{k}_test.npy")) for k in "AC"}),
        "MC-MED": (ymc, {k: s(np.load(OUT / f"probs_ret_{k}_mcmed.npy")) for k in "AC"})}
fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.1))
grid = crc.LAM_GRID
for i, (name, (y, sc)) in enumerate(data.items()):
    for k, lab, col in (("A", "TF-IDF", "#888888"), ("C", "TF-IDF + retrieval", "#1f6feb")):
        flag = np.array([(sc[k] >= l).mean() for l in grid[::4]])
        miss = np.array([(sc[k][y] < l).mean() for l in grid[::4]])
        ax[0 if i == 0 else 1].plot(flag, miss, label=lab, color=col, lw=1.6)
    a = ax[0 if i == 0 else 1]
    a.plot([0, 1], [1, 0], "k:", lw=1, label="random flagger")
    a.axhline(0.05, color="#d1242f", lw=0.8, ls="--")
    a.set_title(name, fontsize=9)
    a.set_xlabel("share of patients flagged critical", fontsize=8)
    a.set_ylabel("critical patients missed", fontsize=8)
    a.set_ylim(0, 0.5)
    a.tick_params(labelsize=7)
ax[0].legend(fontsize=7)
bins = np.linspace(0, 1, 11)
for name, (y, sc), mk in (("MIMIC test", data["MIMIC test"], "o"), ("MC-MED", data["MC-MED"], "s")):
    p = sc["C"]
    idx = np.digitize(p, bins[1:-1])
    xs = [p[idx == b].mean() for b in range(10) if (idx == b).sum() > 200]
    ys = [y[idx == b].mean() for b in range(10) if (idx == b).sum() > 200]
    ax[2].plot(xs, ys, marker=mk, ms=4, lw=1.2, label=name)
ax[2].plot([0, 1], [0, 1], "k:", lw=1)
ax[2].set_xlabel("predicted P(ESI 1-2)", fontsize=8)
ax[2].set_ylabel("observed share critical", fontsize=8)
ax[2].set_title("Calibration (model C)", fontsize=9)
ax[2].legend(fontsize=7)
ax[2].tick_params(labelsize=7)
plt.tight_layout()
plt.savefig(D.ROOT / "paper" / "fig_triage.pdf")
plt.savefig(D.ROOT / "paper" / "fig_triage.png", dpi=170)
print("saved")
