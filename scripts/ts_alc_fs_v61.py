"""[v6.1: same experiment as ts_alc_fs.py with the corrected marginal rule, output alc_fs_v61.json]
ALC-FS experiment: calibration sample size vs achieved critical under-triage risk, per decision rule.

Rules compared on repeated random local calibration draws (held-out = everything not drawn):
  source   : threshold calibrated on MIMIC VAL-B (zero-shot; from earlier JSON), no local data
  naive    : empirical alpha-quantile of local critical scores
  marginal : split-conformal risk control, E[miss] <= alpha (n/(n+1) correction)
  pac10/05 : ALC-FS exact rule, P(miss <= alpha) >= 1 - delta, delta = 0.10 / 0.05 (flags everyone if n_crit too small)
Settings: MC-MED (one random visit per patient -> independent patients) and NHAMCS (visit draws and hospital-year-cluster draws).
Scores are de-identified model outputs (critical score = P(ESI 1) + P(ESI 2)). Output: results/triagesafe/alc_fs.json
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from triagesafe import alc_fs_v61 as A  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "triagesafe"
ALPHAS = (0.05, 0.10)
SIZES = (25, 50, 75, 100, 150, 200, 300, 500, 1000, 2500)
REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
RULES = ("source", "naive", "marginal", "pac10", "pac05")


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [c - h, c + h]


class Pop:
    def __init__(self, scores, crit, cluster=None):
        self.s, self.c = scores, crit
        self.N, self.Nc = len(scores), int(crit.sum())
        self.sa, self.sc = np.sort(scores), np.sort(scores[crit])
        self.cluster = cluster
        if cluster is not None:
            order = np.argsort(cluster, kind="stable")
            self.order = order
            cnt = np.bincount(cluster)
            self.start = np.concatenate([[0], np.cumsum(cnt)])
            self.cnt = cnt

    def heldout(self, idx, t):
        """True miss / flag rate of threshold t on all visits not in idx (exact via sorted arrays)."""
        c_cal, a_cal = self.s[idx][self.c[idx]], self.s[idx]
        if t == -np.inf:
            return 0.0, 1.0
        miss = (np.searchsorted(self.sc, t, "left") - (c_cal < t).sum()) / (self.Nc - len(c_cal))
        flag = ((self.N - np.searchsorted(self.sa, t, "left")) - (a_cal >= t).sum()) / (self.N - len(idx))
        return float(miss), float(flag)

    def draw_visits(self, m, rng):
        return rng.choice(self.N, m, replace=False)

    def draw_clusters(self, m, rng):
        perm = rng.permutation(len(self.cnt))
        k = int(np.searchsorted(np.cumsum(self.cnt[perm]), m)) + 1
        return np.concatenate([self.order[self.start[g]:self.start[g + 1]] for g in perm[:k]])


def run(pop_by_model, lam_source, draw, label, rng):
    """pop_by_model: {model: Pop} sharing the same visits. lam_source: {(model, alpha): float}."""
    res = {}
    for m in SIZES:
        acc = {(mod, a, r): [] for mod in pop_by_model for a in ALPHAS for r in RULES}
        ncs, sizes = [], []
        ref = next(iter(pop_by_model.values()))
        for _ in range(REPS):
            idx = draw(ref, m, rng)
            ncs.append(int(ref.c[idx].sum()))
            sizes.append(len(idx))
            for mod, P in pop_by_model.items():
                cs = P.s[idx][P.c[idx]]
                for a in ALPHAS:
                    ts = {"source": lam_source[(mod, a)],
                          "naive": A.naive_threshold(cs, a) if len(cs) else -np.inf,
                          "marginal": A.marginal_threshold(cs, a),
                          "pac10": A.pac_threshold(cs, a, 0.10), "pac05": A.pac_threshold(cs, a, 0.05)}
                    for r, t in ts.items():
                        acc[(mod, a, r)].append(P.heldout(idx, t) + (t == -np.inf,))
        row = {"n_cal_visits_mean": float(np.mean(sizes)), "n_crit_mean": float(np.mean(ncs)), "n_crit_p10": float(np.percentile(ncs, 10)),
               "n_crit_p90": float(np.percentile(ncs, 90)), "reps": REPS, "rules": {}}
        for (mod, a, r), v in acc.items():
            v = np.array(v, float)
            hit = int((v[:, 0] <= a).sum())
            nd = v[:, 2] == 0
            row["rules"][f"{mod}|{a}|{r}"] = {
                "attain": hit / len(v), "attain_ci": wilson(hit, len(v)), "mean_miss": float(v[:, 0].mean()), "p95_miss": float(np.percentile(v[:, 0], 95)),
                "mean_flag": float(v[:, 1].mean()), "defer_share": float(1 - nd.mean()),
                "flag_if_calibrated": float(v[nd, 1].mean()) if nd.any() else None}
        res[str(m)] = row
        print(label, m, {k: round(x["attain"], 3) for k, x in row["rules"].items() if k.startswith("C|0.05|")}, flush=True)
    return res


def main():
    out = {"reps": REPS, "alphas": ALPHAS, "sizes": SIZES, "settings": {}}
    # --- MC-MED: one random visit per patient so patients are independent
    d = np.load(ROOT / "data" / "mc_med" / "shift_probs.npz", allow_pickle=True)
    y, g = d["ym"], d["gm"]
    rng = np.random.default_rng(20260601)
    pick = np.random.default_rng(1).permutation(len(y))
    first = pick[np.unique(g[pick], return_index=True)[1]]
    shift = json.load(open(OUT / "shift_final.json"))
    models = {"C": np.load(OUT / "probs_ret_C_mcmed.npy"), "A": np.load(OUT / "probs_ret_A_mcmed.npy")}
    pops = {k: Pop((p[:, 0] + p[:, 1])[first], (y <= 1)[first]) for k, p in models.items()}
    lam = {("C", a): shift["zero_shot"][f"C@{a}"]["lam"] for a in ALPHAS}
    lam.update({("A", a): shift["zero_shot"][f"A@{a}"]["lam"] for a in ALPHAS})
    # consistency check against the earlier full-visit JSON (visit-level miss, not patient-level; expect close)
    full_miss = float(((models["C"][:, 0] + models["C"][:, 1])[y <= 1] < lam[("C", 0.05)]).mean())
    print("MC-MED patients", len(first), "crit share", pops["C"].Nc / pops["C"].N, "full-visit miss C@0.05", round(full_miss, 4), "json", shift["zero_shot"]["C@0.05"]["miss"], flush=True)
    out["settings"]["mcmed_patients"] = {"n": int(len(first)), "crit_share": pops["C"].Nc / pops["C"].N,
                                          "sizes": run(pops, lam, lambda P, m, r: P.draw_visits(m, r), "mcmed", rng)}
    # --- NHAMCS (visit draws and cluster draws)
    z = np.load(OUT / "nhamcs_scores.npz")
    nj = json.load(open(OUT / "nhamcs_shift.json"))
    cl = z["cluster"]
    npops = {"C": Pop(z["C_n"], z["crit_n"], cl), "A": Pop(z["A_n"], z["crit_n"], cl)}
    nlam = {("C", a): nj["zero_shot"][f"C_vitals+tfidf+retrieval@{a}"]["lam"] for a in ALPHAS}
    nlam.update({("A", a): nj["zero_shot"][f"A_vitals+tfidf@{a}"]["lam"] for a in ALPHAS})
    chk = float((z["C_n"][z["crit_n"]] < nlam[("C", 0.05)]).mean())
    print("NHAMCS zero-shot miss C@0.05", round(chk, 4), "json", nj["zero_shot"]["C_vitals+tfidf+retrieval@0.05"]["miss"]["point"], flush=True)
    out["settings"]["nhamcs_visit_draws"] = {"n": int(npops["C"].N), "crit_share": npops["C"].Nc / npops["C"].N,
                                             "sizes": run(npops, nlam, lambda P, m, r: P.draw_visits(m, r), "nhamcs-visit", rng)}
    out["settings"]["nhamcs_cluster_draws"] = {"n": int(npops["C"].N), "sizes": run(npops, nlam, lambda P, m, r: P.draw_clusters(m, r), "nhamcs-cluster", rng)}
    # --- planning table (closed form)
    out["planning"] = {f"{a}|{dl}": {"n_crit_min": A.n_min(a, dl), "visits_needed_by_prevalence": {str(p): A.visits_needed(a, dl, p)[1] for p in (0.05, 0.1, 0.19, 0.24, 0.39)}}
                       for a in ALPHAS for dl in (0.1, 0.05)}
    (OUT / "alc_fs_v61.json").write_text(json.dumps(out, indent=1))
    print("wrote alc_fs_v61.json")


if __name__ == "__main__":
    main()
