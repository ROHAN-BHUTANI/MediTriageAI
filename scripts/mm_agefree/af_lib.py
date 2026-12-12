"""Age-free variant of the MC-MED models (v1). Reuses scripts/mm/mm_lib.py UNCHANGED: the training loop, loss, selection,
augmentation and hyperparameters are the original ones. Only (a) the data object drops the age column and (b) the network's
structured encoder takes 11 (+6 indicator) inputs instead of 12 (+6). Applied by monkeypatching mm_lib.Net at runtime."""
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mm"))
import mm_lib  # noqa: E402
from mm_lib import NS, NU, Data  # noqa: E402

ROOT = mm_lib.ROOT
OUTD = ROOT / "results" / "mm_agefree"


class DataAF(Data):
    def __init__(self):
        super().__init__()
        self.other = np.ascontiguousarray(self.other[:, 1:])  # drop column 0 = age_z; keeps [male, EMS, Walk-in, Private Car, Other]
        assert self.other.shape[1] == 5
        del self.age_z


class NetAF(nn.Module):
    """Identical to mm_lib.Net except the structured input width (11 + 6 indicators instead of 12 + 6)."""

    def __init__(self, kind, use_ind, hid=256, p=0.2):
        super().__init__()
        self.kind, self.use_ind = kind, use_ind
        sin = 11 + (6 if use_ind else 0)
        self.t = nn.Sequential(nn.Linear(384 + (1 if use_ind else 0), hid), nn.ReLU(), nn.Dropout(p), nn.Linear(hid, hid), nn.ReLU())
        self.s = nn.Sequential(nn.Linear(sin, hid), nn.ReLU(), nn.Dropout(p), nn.Linear(hid, hid), nn.ReLU())
        if kind == "concat":
            self.f = nn.Sequential(nn.Linear(2 * hid, hid), nn.ReLU())
        if kind == "gated":
            self.g = nn.Linear(2 * hid + (7 if use_ind else 0), hid)
        self.drop = nn.Dropout(p)
        self.hu, self.hs = nn.Linear(hid, NU), nn.Linear(hid, NS)

    forward = mm_lib.Net.forward


def patch():
    mm_lib.Net = NetAF
