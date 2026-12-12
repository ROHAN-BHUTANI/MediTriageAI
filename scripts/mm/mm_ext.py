"""Extended missing-modality conditions (declared before any result for these conditions was produced).
Degraded text = each word of the chief complaint dropped independently with probability p; an empty result counts as missing text.
Conditions: txt30, txt50 (partial text), both (txt50 + 30% vitals MCAR). Artificial only; natural missingness is untouched."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_mcmed import ESI2U, embed  # noqa: E402
from mm_lib import ROOT, build_inputs  # noqa: E402

EXT = {"txt30": (0.3, 0.0), "txt50": (0.5, 0.0), "both": (0.5, 0.3)}  # (word drop p, vitals MCAR p)


def cc_strings(D):
    d = pd.read_csv(ROOT / "data" / "mc_med" / "visits.csv", usecols=["Triage_acuity", "CC"])
    d = d[d.Triage_acuity.isin(ESI2U)]
    cc = d.CC.fillna("").astype(str).str.lower().str.strip().to_numpy()
    assert len(cc) == len(D.urg)
    return cc


class Degrader:
    def __init__(self, D):
        self.cc = cc_strings(D)
        self.cache = {}

    def run(self, D, ix, p, rng):
        out = []
        for s in self.cc[ix]:
            w = s.split()
            kept = [t for t in w if rng.random() >= p]
            out.append(" ".join(kept))
        new = sorted({s for s in out if s and s not in self.cache})
        if new:
            for s, e in zip(new, embed(new)):
                self.cache[s] = e
        emb = np.stack([self.cache[s] if s else np.zeros(384, np.float32) for s in out]).astype(np.float32)
        return emb, np.array([s == "" for s in out])

    def inputs(self, D, ix, cond, rng):
        pw, pv = EXT[cond]
        em = (rng.random((len(ix), 6)) < pv) if pv > 0 else None
        emb, tmiss = self.run(D, ix, pw, rng)
        e0, x, m = build_inputs(D, ix, extra_miss=em)
        m = m.copy()
        m[:, 6] = np.maximum(m[:, 6], tmiss.astype(np.float32))
        return emb, x, m, em, tmiss
