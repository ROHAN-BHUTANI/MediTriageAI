"""Phase-2 independent verification of the frozen v6.2 record (read-only; nothing in results/v62 or the repo source is modified).
Writes results to reports/v62_independent_review/verification_results.json (refuses to overwrite).

Parts
 P  paired-test reproducibility (runs the committed paired_tests.py logic with output redirected; independent McNemar, t and bootstrap checks)
 R  independent re-implementations replayed against raw arrays: M0, M1, M2, MARG, NAIVE, CAL05, COST19 (own code; Platt by scipy.optimize)
 S  exploratory sensitivity of M1 to the intraclass-correlation estimate (frozen m1_threshold with rho override; NOT a new method)
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import optimize
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "v62"))
from audit_v62 import icc_manual, m0, m1, rank_exact  # independent functions already committed in the audit script  # noqa: E402

ALPHA, DELTA = 0.05, 0.10
RAW = np.load(ROOT / "results" / "v62" / "raw_real_test.npz")
D = np.load(ROOT / "results" / "triagesafe" / "nhamcs_scores.npz")


def pool(model):
    cl, y_all = D["cluster"], D["crit_n"]
    uc = np.unique(cl)
    perm = np.random.default_rng(20260901).permutation(len(uc))
    test = np.sort(uc[perm[len(uc) // 2:]])
    mask = np.isin(cl, test)
    _, cidx = np.unique(cl[mask], return_inverse=True)
    return D[model + "_n"][mask], y_all[mask], cidx, cidx.max() + 1


def draw(mid, K, i, ncl):
    rng = np.random.default_rng(np.random.SeedSequence([20260902, mid, K, i]))
    inc = np.zeros(ncl, bool)
    inc[rng.choice(ncl, K, replace=False)] = True
    return rng, inc


def part_P():
    out = {}
    # 1. rerun committed logic with redirected target
    src = (ROOT / "scripts" / "v62" / "paired_tests.py").read_text()
    tmp = HERE / "paired_tests_rerun.json"
    assert 'target = OUT / "paired_tests.json"' in src
    src2 = src.replace('target = OUT / "paired_tests.json"', f"target = Path(r'{tmp}')")
    if tmp.exists():
        tmp.unlink()
    ns = {"__file__": str(ROOT / "scripts" / "v62" / "paired_tests.py")}
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(src2, "paired_tests_copy", "exec"), ns)
    a = json.load(open(tmp))
    b = json.load(open(ROOT / "results" / "v62" / "paired_tests.json"))
    out["rerun_identical_to_committed"] = a == b
    # 2. pairing structure and dominance
    dom = {}
    for mod in "CA":
        for K in (4, 8, 16, 32, 64):
            r0, r1 = RAW[f"{mod}_K{K}_M0_v61_R"], RAW[f"{mod}_K{K}_M1_deff_R"]
            f0, f1 = RAW[f"{mod}_K{K}_M0_v61_flag"], RAW[f"{mod}_K{K}_M1_deff_flag"]
            dom[f"{mod}_K{K}"] = {"len": len(r0), "R1<=R0_all": bool((r1 <= r0 + 1e-15).all()),
                                  "flag1>=flag0_all": bool((f1 >= f0 - 1e-15).all())}
    out["dominance_M1_vs_M0"] = dom
    # 3. independent McNemar (exact binomial via math.comb), t-interval and a different-seed bootstrap
    ind = {}
    for mod in "CA":
        for K in (16, 32):
            r0, r1 = RAW[f"{mod}_K{K}_M0_v61_R"] <= ALPHA, RAW[f"{mod}_K{K}_M1_deff_R"] <= ALPHA
            n01, n10 = int((~r0 & r1).sum()), int((r0 & ~r1).sum())
            nd = n01 + n10
            p = min(1.0, 2 * sum(math.comb(nd, j) for j in range(0, min(n01, n10) + 1)) / 2 ** nd)
            fd = RAW[f"{mod}_K{K}_M1_deff_flag"] - RAW[f"{mod}_K{K}_M0_v61_flag"]
            se = fd.std(ddof=1) / math.sqrt(len(fd))
            bs = np.random.default_rng(2).choice(fd, (2000, len(fd))).mean(1)
            ind[f"{mod}_K{K}"] = {"discordant": [n01, n10], "mcnemar_p_manual": p, "flag_diff": float(fd.mean()),
                                  "t_ci": [float(fd.mean() - 1.96 * se), float(fd.mean() + 1.96 * se)],
                                  "boot_ci_seed2": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                                  "committed_ci": b[f"{mod}_K{K}"]["ci"], "committed_p": b[f"{mod}_K{K}"]["mcnemar_p"]}
    out["independent_stats"] = ind
    out["bonferroni_4_tests_alpha_0.0125_all_reject"] = all(v["mcnemar_p_manual"] < 0.0125 for v in ind.values())
    return out


def platt_indep(x, y):
    def nll(w):
        z = w[0] + w[1] * x
        return np.sum(np.logaddexp(0, z) - y * z)
    return optimize.minimize(nll, [0.0, 1.0], method="BFGS").x


def logit(s):
    s = np.clip(s, 1e-9, 1 - 1e-9)
    return np.log(s / (1 - s))


def part_R(nrep=120):
    res = {}
    for mid, model in enumerate("CA"):
        s, y, cidx, ncl = pool(model)
        ls = logit(s)
        for K in (8, 32, 64):
            diff = {m: 0.0 for m in ["M0_v61", "M1_deff", "M2_subsample", "MARG", "NAIVE", "CAL05", "COST19"]}
            fdiff = dict(diff)
            for i in range(nrep):
                rng, inc = draw(mid, K, i, ncl)
                cal = inc[cidx]
                ev = ~cal
                cs = [float(v) for v in s[cal & y]]
                cg = [int(v) for v in cidx[cal & y]]
                thr = {"M0_v61": m0(cs), "M1_deff": m1(cs, cg, K)}
                # M2: random permutation of the critical calibration visits, first visit of each cluster
                order = rng.permutation(len(cs))
                seen, pick = set(), []
                for j in order:
                    if cg[j] not in seen:
                        seen.add(cg[j])
                        pick.append(cs[j])
                thr["M2_subsample"] = m0(pick) if pick else -math.inf
                srt = sorted(cs)
                n = len(srt)
                j = 0
                while j + 1 <= n and (j + 1) / (n + 1) <= ALPHA + 1e-12:
                    j += 1
                thr["MARG"] = srt[j - 1] if j >= 1 else -math.inf
                thr["NAIVE"] = srt[min(int(math.floor(ALPHA * n + 1e-12)), n - 1)] if n else -math.inf
                w = platt_indep(ls[cal], y[cal].astype(float))
                p = 1 / (1 + np.exp(-(w[0] + w[1] * ls[ev])))
                ye = y[ev]
                flags = {m: s[ev] >= t for m, t in thr.items()}
                flags["CAL05"] = p >= 0.5
                flags["COST19"] = p >= 1 / 20
                for m, f in flags.items():
                    R = float((~f & ye).sum() / max(ye.sum(), 1))
                    diff[m] = max(diff[m], abs(R - float(RAW[f"{model}_K{K}_{m}_R"][i])))
                    fdiff[m] = max(fdiff[m], abs(float(f.mean()) - float(RAW[f"{model}_K{K}_{m}_flag"][i])))
            res[f"{model}_K{K}"] = {"max_abs_diff_R": diff, "max_abs_diff_flag": fdiff}
    return res


def part_S(nrep=300):
    from triagesafe.v62.alc_fs_c import m1_threshold, normal_score_icc  # frozen module, used read-only
    out = {}
    for mid, model in enumerate("CA"):
        s, y, cidx, ncl = pool(model)
        rho_pool = float(normal_score_icc(s[y], cidx[y]))
        res = {"pool_icc_normal_scores": rho_pool}
        for K in (16, 32):
            est, att = [], {k: [] for k in ("est", "pool", "x0.5", "x1.5", "zero")}
            flag = {k: [] for k in att}
            for i in range(nrep):
                rng, inc = draw(mid, K, i, ncl)
                cal = inc[cidx]
                ev = ~cal
                cs, cg = s[cal & y], cidx[cal & y]
                rho_hat = normal_score_icc(cs, cg)
                est.append(rho_hat)
                for name, rho in (("est", None), ("pool", rho_pool), ("x0.5", 0.5 * rho_pool), ("x1.5", 1.5 * rho_pool), ("zero", 0.0)):
                    t = m1_threshold(cs, cg, K, ALPHA, DELTA, rho=rho)
                    fl = s[ev] >= t
                    att[name].append(float(((~fl) & y[ev]).sum() / y[ev].sum()) <= ALPHA)
                    flag[name].append(float(fl.mean()))
            est = np.array(est)
            res[f"K{K}"] = {"rho_hat_mean": float(est.mean()), "rho_hat_sd": float(est.std()),
                            "rho_hat_p5_p95": [float(np.percentile(est, 5)), float(np.percentile(est, 95))],
                            "attainment": {k: float(np.mean(v)) for k, v in att.items()},
                            "flag_mean": {k: float(np.mean(v)) for k, v in flag.items()}, "reps": nrep}
        out[model] = res
    return out


if __name__ == "__main__":
    target = HERE / "verification_results.json"
    if target.exists():
        sys.exit("refusing to overwrite " + str(target))
    result = {"P_paired": part_P(), "R_reimplementation_replay": part_R(), "S_icc_sensitivity_exploratory": part_S()}
    target.write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1)[:6000])
