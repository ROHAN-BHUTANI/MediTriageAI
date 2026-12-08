"""Independent verification of the ALC-FS rule and experiments (does NOT import triagesafe.alc_fs and does NOT write
results/triagesafe/alc_fs.json). Output: reports/research/audit_v1/audit_results.json.

Parts: M = mathematics, T = theory-vs-reported-experiment, R = brute-force reproduction (new seeds, new MC-MED pool),
I = independence / pool sensitivity, C = clustering (NHAMCS) incl. permutation null and hospital-level draws.
"""
import json
import math
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "triagesafe"
OUT = ROOT / "reports" / "research" / "audit_v1"
OUT.mkdir(parents=True, exist_ok=True)
rep = json.load(open(RES / "alc_fs.json"))
R = {}


# ---------- independent re-implementation of the rules (first principles) ----------
@lru_cache(maxsize=None)
def _tail(n, a):
    """tail[r] = P(Bin(n, a) >= r), summed from the pmf (not scipy's sf)."""
    pmf = stats.binom.pmf(np.arange(n + 1), n, a)
    return np.concatenate([np.cumsum(pmf[::-1])[::-1], [0.0]])


def p_ge(n, a, r):
    if r <= 0:
        return 1.0
    return float(_tail(int(n), float(a))[min(r, n + 1)])


def pac_r(n, a, d):
    n = int(n)
    if n <= 0:
        return 0
    t = _tail(n, float(a))
    ok = np.where(t[1:n + 1] >= 1 - d)[0]
    return int(ok[-1] + 1) if len(ok) else 0


def thr_pac(c, a, d):
    n = len(c)
    r = pac_r(n, a, d) if n else 0
    return -np.inf if r == 0 else np.sort(c)[r - 1]


def thr_marg(c, a):
    n = len(c)
    kmax = max([k for k in range(0, n + 1) if (k + 1) / (n + 1) <= a + 1e-12], default=-1)  # misses allowed
    return -np.inf if kmax < 0 else np.sort(c)[kmax]


def thr_naive(c, a):
    n = len(c)
    if n == 0:
        return -np.inf
    s = np.sort(c)
    k = int(math.floor(a * n + 1e-12))  # misses allowed = empirical alpha-quantile
    return s[min(k, n - 1)]


def brute_heldout(sc, crit, idx, t):
    keep = np.ones(len(sc), bool)
    keep[idx] = False
    if t == -np.inf:
        return 0.0, 1.0
    hc = keep & crit
    return float((sc[hc] < t).mean()), float((sc[keep] >= t).mean())


def wilson_z(p1, n1, p2, n2):
    se = math.sqrt(max(p1 * (1 - p1), 1e-9) / n1 + max(p2 * (1 - p2), 1e-9) / n2)
    return (p1 - p2) / se


# ---------- M: mathematics ----------
def part_M():
    out = {}
    # 1. n_min closed form vs brute force
    rows = []
    for a in (0.01, 0.02, 0.05, 0.10, 0.20):
        for d in (0.01, 0.05, 0.10, 0.20):
            closed = math.ceil(math.log(d) / math.log(1 - a) - 1e-12)
            brute = next(n for n in range(1, 10000) if 1 - (1 - a) ** n >= 1 - d)
            cp = next(n for n in range(1, 10000) if stats.beta.ppf(1 - d, 1, n) <= a)  # U(0,n,d) = BetaInv(1-d; 1, n)
            rows.append((a, d, closed, brute, cp, closed == brute == cp))
    out["n_min_table"] = rows
    out["n_min_all_agree"] = all(r[-1] for r in rows)
    out["n45"] = {"1-0.95^45": 1 - 0.95 ** 45, "1-0.95^44": 1 - 0.95 ** 44, "U(0,45,.1)": float(stats.beta.ppf(0.9, 1, 45)), "U(0,44,.1)": float(stats.beta.ppf(0.9, 1, 44)),
                  "1-0.1^(1/45)": 1 - 0.1 ** (1 / 45), "1-0.1^(1/44)": 1 - 0.1 ** (1 / 44)}
    # 2. Beta / binomial identity
    err = 0.0
    for n in (5, 20, 45, 100, 400):
        for r in (1, 2, 3, max(1, n // 20), n // 2, n):
            for a in (0.01, 0.05, 0.2):
                err = max(err, abs(stats.beta.cdf(a, r, n - r + 1) - p_ge(n, a, r)))
    out["beta_binom_identity_max_abs_err"] = err
    # 3. independent Monte Carlo of U(r) order statistic of uniforms
    g = np.random.default_rng(424242)
    mc = {}
    for n, r in ((45, 1), (44, 1), (100, 3), (300, 12)):
        u = np.sort(g.random((400000, n)), axis=1)[:, r - 1]
        mc[f"n={n},r={r}"] = {"mc_P(R<=.05)": float((u <= 0.05).mean()), "exact": p_ge(n, 0.05, r)}
    out["order_stat_mc"] = mc
    # 4. exact check with ties (discrete distribution): P(T <= a*) = P(Bin(n, F(a*)) >= r)
    ties = {}
    for probs in ([0.02] * 5 + [0.9], [0.04, 0.04, 0.04, 0.88], [0.5, 0.5], [0.001] * 10 + [0.99]):
        atoms = np.cumsum(probs)
        Rbelow = np.concatenate([[0], atoms[:-1]])  # P(S < atom_i)
        for n in (45, 80, 200):
            r = pac_r(n, 0.05, 0.10)
            if r == 0:
                continue
            ok = np.where(Rbelow <= 0.05)[0]
            i = ok[-1]  # largest atom with R <= alpha
            p_exact = p_ge(n, float(atoms[i]), r)  # P(T <= atom_i) = P(at least r samples <= atom_i)
            ties[f"{probs[:3]}.. n={n}"] = {"exact_attain": p_exact, "continuous_bound": p_ge(n, 0.05, r), "conservative": p_exact >= p_ge(n, 0.05, r) - 1e-12}
    out["ties_exact"] = ties
    # 5. edge cases
    ed = {}
    ed["n=0"] = pac_r(0, 0.05, 0.1)
    ed["n=44"] = pac_r(44, 0.05, 0.1)
    ed["n=45"] = pac_r(45, 0.05, 0.1)
    ed["k=0..3 observed misses, smallest n with U<=alpha"] = {k: next(n for n in range(k + 1, 5000) if stats.beta.ppf(0.9, k + 1, n - k) <= 0.05) for k in range(4)}
    ed["alpha=delta=0.5, n=1 -> r"] = pac_r(1, 0.5, 0.5)
    ed["r grows with n (0.05, 0.1)"] = {n: pac_r(n, 0.05, 0.1) for n in (45, 60, 100, 200, 300, 600, 1000)}
    out["edge"] = ed
    # 6. exact attainment curves: marginal vs ALC-FS vs naive as a function of n critical
    cur = {}
    for n in (10, 20, 24, 45, 48, 72, 100, 120, 240, 600, 1000, 5000):
        rm = math.floor(0.05 * (n + 1) + 1e-12)
        rn = min(math.floor(0.05 * n + 1e-12) + 1, n)
        cur[n] = {"marginal": p_ge(n, 0.05, rm) if rm else 1.0, "naive": p_ge(n, 0.05, rn) if n else 1.0, "pac10": p_ge(n, 0.05, pac_r(n, 0.05, 0.10)) if pac_r(n, 0.05, 0.10) else 1.0,
                  "r_marg": rm, "r_pac10": pac_r(n, 0.05, 0.10)}
    out["exact_attainment_by_n_crit"] = cur
    R["M"] = out
    print("M done; n_min agree:", out["n_min_all_agree"], "identity err", err)


# ---------- data ----------
def load_pools():
    d = np.load(ROOT / "data" / "mc_med" / "shift_probs.npz", allow_pickle=True)
    y, g = d["ym"], d["gm"]
    C = np.load(RES / "probs_ret_C_mcmed.npy")
    sc_all = C[:, 0] + C[:, 1]
    crit_all = y <= 1
    z = np.load(RES / "nhamcs_scores.npz")
    return sc_all, crit_all, g, z["C_n"], z["crit_n"], z["cluster"]


def one_per_patient(g, seed):
    perm = np.random.default_rng(seed).permutation(len(g))
    return perm[np.unique(g[perm], return_index=True)[1]]


def hyper_pmf(N, K, m):
    lo, hi = max(0, m - (N - K)), min(K, m)
    k = np.arange(lo, hi + 1)
    return k, stats.hypergeom.pmf(k, N, K, m)


def theory_attain(N, K, m, rule, a=0.05, d=0.10):
    ks, pm = hyper_pmf(N, K, m)
    tot = 0.0
    for n, w in zip(ks, pm):
        if w < 1e-12:
            continue
        if rule == "marginal":
            r = math.floor(a * (n + 1) + 1e-12)
            v = p_ge(n, a, r) if r else 1.0
        elif rule == "naive":
            v = 1.0 if n == 0 else p_ge(n, a, min(math.floor(a * n + 1e-12) + 1, n))
        else:
            dd = 0.10 if rule == "pac10" else 0.05
            r = pac_r(int(n), a, dd) if n else 0
            v = p_ge(int(n), a, r) if r else 1.0
        tot += w * v
    return tot


# ---------- T: theory vs reported experiment ----------
def part_T(pools):
    sc_all, crit_all, g, sn, cn, cl = pools
    first = one_per_patient(g, 1)  # same pool as the original experiment (seed 1)
    N, K = len(first), int(crit_all[first].sum())
    Nn, Kn = len(sn), int(cn.sum())
    out = {"mcmed_pool": {"N": N, "K": K, "share": K / N}, "nhamcs_pool": {"N": Nn, "K": Kn, "share": Kn / Nn}, "rows": []}
    for setting, (n_, k_) in (("mcmed_patients", (N, K)), ("nhamcs_visit_draws", (Nn, Kn))):
        for m in (100, 200, 300, 500, 1000, 2500):
            for rule in ("naive", "marginal", "pac10", "pac05"):
                th = theory_attain(n_, k_, m, rule)
                rp = rep["settings"][setting]["sizes"][str(m)]["rules"][f"C|0.05|{rule}"]["attain"]
                z = (rp - th) / math.sqrt(max(th * (1 - th), 1e-6) / rep["reps"])
                out["rows"].append({"setting": setting, "m": m, "rule": rule, "theory": th, "reported": rp, "z": z})
    out["max_abs_z"] = max(abs(r["z"]) for r in out["rows"])
    R["T"] = out
    print("T done; max |z| theory-vs-reported:", round(out["max_abs_z"], 2))


# ---------- R: brute-force reproduction ----------
def draw_visits(N, m, rng):
    return rng.choice(N, m, replace=False)


def run_bf(sc, crit, draw, sizes, reps, rng, lam_src, alpha=0.05):
    res = {}
    for m in sizes:
        acc = {r: [] for r in ("source", "naive", "marginal", "pac10", "pac05")}
        ncs, szs = [], []
        for _ in range(reps):
            idx = draw(m, rng)
            c = sc[idx][crit[idx]]
            ncs.append(len(c))
            szs.append(len(idx))
            ts = {"source": lam_src, "naive": thr_naive(c, alpha), "marginal": thr_marg(c, alpha), "pac10": thr_pac(c, alpha, 0.10), "pac05": thr_pac(c, alpha, 0.05)}
            for k, t in ts.items():
                acc[k].append(brute_heldout(sc, crit, idx, t))
        res[m] = {"n_crit_mean": float(np.mean(ncs)), "size_mean": float(np.mean(szs)),
                  "rules": {k: {"attain": float((np.array(v)[:, 0] <= alpha).mean()), "mean_miss": float(np.array(v)[:, 0].mean()), "mean_flag": float(np.array(v)[:, 1].mean())} for k, v in acc.items()}}
    return res


def part_R(pools, reps=400):
    sc_all, crit_all, g, sn, cn, cl = pools
    shift = json.load(open(RES / "shift_final.json"))
    nj = json.load(open(RES / "nhamcs_shift.json"))
    lam_m, lam_n = shift["zero_shot"]["C@0.05"]["lam"], nj["zero_shot"]["C_vitals+tfidf+retrieval@0.05"]["lam"]
    sizes = (100, 200, 300, 1000, 2500)
    out = {"reps": reps, "seed": 777, "mcmed_pool_seed": 123}
    first = one_per_patient(g, 123)  # a DIFFERENT patient pool than the original
    sc, cr = sc_all[first], crit_all[first]
    assert len(np.unique(g[first])) == len(first)
    out["mcmed_new_pool"] = run_bf(sc, cr, lambda m, r: draw_visits(len(sc), m, r), sizes, reps, np.random.default_rng(777), lam_m)
    out["nhamcs_visit"] = run_bf(sn, cn, lambda m, r: draw_visits(len(sn), m, r), sizes, reps, np.random.default_rng(778), lam_n)
    # compare to reported
    cmp = []
    for tag, rk in (("mcmed_new_pool", "mcmed_patients"), ("nhamcs_visit", "nhamcs_visit_draws")):
        for m in sizes:
            for rule in ("naive", "marginal", "pac10", "pac05"):
                p2 = out[tag][m]["rules"][rule]["attain"]
                p1 = rep["settings"][rk]["sizes"][str(m)]["rules"][f"C|0.05|{rule}"]["attain"]
                cmp.append({"setting": tag, "m": m, "rule": rule, "reported": p1, "reproduced": p2, "z": wilson_z(p1, rep["reps"], p2, reps)})
    out["compare"] = cmp
    out["max_abs_z"] = max(abs(c["z"]) for c in cmp)
    R["R"] = out
    print("R done; max |z| reproduced-vs-reported:", round(out["max_abs_z"], 2))


# ---------- I: independence and pool sensitivity ----------
def part_I(pools, reps=400):
    sc_all, crit_all, g, sn, cn, cl = pools
    out = {}
    first = one_per_patient(g, 1)
    out["one_visit_per_patient_pool_unique_patients"] = bool(len(np.unique(g[first])) == len(first))
    out["visits_total"], out["patients_total"] = int(len(g)), int(len(np.unique(g)))
    # draws never overlap held-out (checked via brute_heldout mask) and patients never straddle calibration/held-out
    rng = np.random.default_rng(5)
    straddle = 0
    for _ in range(200):
        idx = rng.choice(len(first), 300, replace=False)
        cal_p = set(g[first][idx])
        keep = np.ones(len(first), bool)
        keep[idx] = False
        straddle += len(cal_p & set(g[first][keep]))
    out["patients_in_both_calibration_and_heldout_over_200_draws"] = straddle
    # pool-seed sensitivity
    sens = {}
    for seed in (11, 22, 33, 44, 55):
        f = one_per_patient(g, seed)
        sc, cr = sc_all[f], crit_all[f]
        r_ = run_bf(sc, cr, lambda m, r: draw_visits(len(sc), m, r), (300, 2500), 200, np.random.default_rng(seed), 0.0)
        sens[seed] = {m: {k: r_[m]["rules"][k]["attain"] for k in ("naive", "marginal", "pac10")} for m in (300, 2500)}
    out["pool_seed_sensitivity"] = sens
    # visit-level pool WITH patient overlap (what independence would look like if violated)
    sc, cr = sc_all, crit_all
    r_ = run_bf(sc, cr, lambda m, r: draw_visits(len(sc), m, r), (300, 2500), 200, np.random.default_rng(66), 0.0)
    out["visit_level_pool_with_patient_overlap"] = {m: {k: r_[m]["rules"][k]["attain"] for k in ("naive", "marginal", "pac10")} for m in (300, 2500)}
    R["I"] = out
    print("I done; straddle:", straddle)


# ---------- C: clustering ----------
def parse_hosp():
    sys.path.insert(0, str(ROOT / "scripts"))
    import ts_nhamcs_shift as N  # constants only
    dd = json.loads(N.DICT.read_text())
    rows = []
    for yr in ("2019", "2020", "2021"):
        cols = {c["name"]: c for c in dd[yr]}
        rfv = json.loads((N.DOCS / f"rfv_codes_{yr}.json").read_text())
        with open(N.RAW / f"ed{yr}" / f"ed{yr}", encoding="ascii", errors="ignore") as f:
            for line in f:
                r = {n: line[cols[n]["start"]:cols[n]["start"] + cols[n]["length"]].strip() for n in N.FIELDS}
                text = ", ".join(rfv[r[k]] for k in ("RFV1", "RFV2", "RFV3") if r[k] in rfv)
                try:
                    imm, age = int(float(r["IMMEDR"])), float(r["AGE"])
                except ValueError:
                    continue
                if 1 <= imm <= 5 and age >= 18 and text != "":
                    rows.append((yr, r["HOSPCODE"]))
    return rows


def icc_anova(vals, groups):
    """One-way ANOVA ICC(1) with unbalanced-design n0."""
    u, inv = np.unique(groups, return_inverse=True)
    n_i = np.bincount(inv)
    keep = n_i >= 1
    k = keep.sum()
    N = n_i.sum()
    means = np.bincount(inv, weights=vals) / n_i
    gm = vals.mean()
    ssb = (n_i * (means - gm) ** 2).sum()
    ssw = ((vals - means[inv]) ** 2).sum()
    msb, msw = ssb / (k - 1), ssw / (N - k)
    n0 = (N - (n_i ** 2).sum() / N) / (k - 1)
    return float((msb - msw) / (msb + (n0 - 1) * msw)), float(n0)


def draw_clusters_factory(cl):
    order = np.argsort(cl, kind="stable")
    cnt = np.bincount(cl)
    start = np.concatenate([[0], np.cumsum(cnt)])

    def draw(m, rng):
        perm = rng.permutation(len(cnt))
        k = int(np.searchsorted(np.cumsum(cnt[perm]), m)) + 1
        return np.concatenate([order[start[g_]:start[g_ + 1]] for g_ in perm[:k]])

    return draw


def part_C(pools, reps=500):
    sc_all, crit_all, g, sn, cn, cl = pools
    nj = json.load(open(RES / "nhamcs_shift.json"))
    lam_n = nj["zero_shot"]["C_vitals+tfidf+retrieval@0.05"]["lam"]
    out = {}
    cnt = np.bincount(cl)
    out["clusters"] = int(len(cnt))
    out["visits_per_cluster"] = {"mean": float(cnt.mean()), "median": float(np.median(cnt)), "min": int(cnt.min()), "max": int(cnt.max())}
    cc = np.bincount(cl, weights=cn.astype(float))
    out["critical_per_cluster"] = {"mean": float(cc.mean()), "median": float(np.median(cc)), "clusters_with_0_critical": int((cc == 0).sum())}
    # ICC of the critical score among critical visits, and of the critical label
    icc_s, n0 = icc_anova(sn[cn], cl[cn])
    icc_l, n0l = icc_anova(cn.astype(float), cl)
    out["icc_critical_score_among_critical"] = {"icc": icc_s, "n0": n0}
    out["icc_critical_label_all_visits"] = {"icc": icc_l, "n0": n0l}
    out["design_effect_for_realised_draw_size"] = {str(m): 1 + (rep["settings"]["nhamcs_cluster_draws"]["sizes"][str(m)]["n_crit_mean"] / max(1, len(np.unique(cl[cn])) * 0 + 1) - 1) * 0 for m in ()}
    # hospital identity across years
    try:
        rows = parse_hosp()
        yr = np.array([r[0] for r in rows])
        hc = np.array([r[1] for r in rows])
        aligned = len(rows) == len(cl)
        out["hospcode_parse"] = {"rows": len(rows), "aligned_with_cluster_vector": bool(aligned)}
        if aligned:
            key = np.char.add(np.char.add(yr, "_"), hc)
            u, inv = np.unique(key, return_inverse=True)
            # confirm same partition as cl
            same = len(np.unique(np.c_[inv, cl], axis=0)) == len(u) == len(np.unique(cl))
            out["hospcode_parse"]["same_partition_as_cluster"] = bool(same)
            hosp_ids, hinv = np.unique(hc, return_inverse=True)
            out["unique_hospcodes"] = int(len(hosp_ids))
            years_per_h = {}
            for h, y_ in zip(hc, yr):
                years_per_h.setdefault(h, set()).add(y_)
            out["hospcodes_in_more_than_one_year"] = int(sum(len(v) > 1 for v in years_per_h.values()))
            out["clusters_by_year"] = {y_: int(len(set(hc[yr == y_]))) for y_ in ("2019", "2020", "2021")}
            hosp_cl = hinv  # hospital-level cluster id (all years of one hospital together)
        else:
            hosp_cl = None
    except Exception as e:  # noqa: BLE001
        out["hospcode_parse"] = {"error": repr(e)}
        hosp_cl = None
    sizes = (100, 300, 1000, 2500)
    nrng = np.random.default_rng(991)

    def run(cluster_vec, tag):
        draw = draw_clusters_factory(cluster_vec)
        r_ = run_bf(sn, cn, lambda m, r: draw(m, r), sizes, reps, np.random.default_rng(abs(hash(tag)) % 2 ** 31), lam_n)
        return {m: {"realised_size": r_[m]["size_mean"], "n_crit": r_[m]["n_crit_mean"], **{k: r_[m]["rules"][k]["attain"] for k in ("naive", "marginal", "pac10", "pac05")},
                    "flag_pac10": r_[m]["rules"]["pac10"]["mean_flag"]} for m in sizes}

    out["hospital_year_draws_reproduced"] = run(cl, "hy")
    out["permutation_null_pseudo_clusters"] = run(nrng.permutation(cl), "perm")  # same cluster-size distribution, clustering destroyed
    if hosp_cl is not None:
        out["whole_hospital_draws_all_years_together"] = run(hosp_cl, "hosp")
    R["C"] = out
    print("C done")


if __name__ == "__main__":
    parts = sys.argv[1:] or ["M", "T", "R", "I", "C"]
    if "M" in parts:
        part_M()
    pools = load_pools() if set(parts) & {"T", "R", "I", "C"} else None
    if "T" in parts:
        part_T(pools)
    if "R" in parts:
        part_R(pools)
    if "I" in parts:
        part_I(pools)
    if "C" in parts:
        part_C(pools)
    prev = json.load(open(OUT / "audit_results.json")) if (OUT / "audit_results.json").exists() else {}
    prev.update(R)
    (OUT / "audit_results.json").write_text(json.dumps(prev, indent=1, default=str))
    print("wrote", OUT / "audit_results.json")
