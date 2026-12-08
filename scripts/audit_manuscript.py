"""Independent manuscript audit: recompute headline numbers from raw scores, check ALC-FS macros, check references.
Does not write to paper/ or results/. Output: reports/research/audit_v1/audit_manuscript.json"""
import json
import math
import re
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "triagesafe"
PAPER = ROOT / "paper"
OUT = ROOT / "reports" / "research" / "audit_v1"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
res = {"checks": []}


def check(name, claimed, got, tol, note=""):
    ok = abs(claimed - got) <= tol
    res["checks"].append({"claim": name, "paper": claimed, "recomputed": float(got), "tol": tol, "status": "PASS" if ok else "FAIL", "note": note})
    print(("PASS " if ok else "FAIL "), name, claimed, round(float(got), 4), note)


def macros(path):
    return dict(re.findall(r"\\newcommand\{\\num(\w+)\}\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", Path(path).read_text(encoding="utf-8")))


def num(s):
    return float(s.replace("{,}", "").replace("+", "").split()[0])


# ---- headline numbers from raw scores ----
M = macros(PAPER / "numbers.tex")
d = np.load(ROOT / "data" / "mc_med" / "shift_probs.npz", allow_pickle=True)
ym, gm, yb = d["ym"], d["gm"], d["yb"]
crit_m = ym <= 1
C, A_ = np.load(RES / "probs_ret_C_mcmed.npy"), np.load(RES / "probs_ret_A_mcmed.npy")
sC, sA = C[:, 0] + C[:, 1], A_[:, 0] + A_[:, 1]
check("MC-MED visits", num(M["McmedN"]), len(ym), 0)
check("MC-MED patients", num(M["McmedPatients"]), len(np.unique(gm)), 0)
check("MC-MED critical AUROC (model C)", num(M["McmedAuroc"]), roc_auc_score(crit_m, sC), 0.004, "paper value is a 3-seed average; saved probs are one run")
gain_mc = roc_auc_score(crit_m, sC) - roc_auc_score(crit_m, sA)
check("MC-MED retrieval gain C-A", num(M["RetGainMcmedAuroc"]), gain_mc, 0.004)
# patient-grouped bootstrap CI for the gain
rng = np.random.default_rng(31)
pu, pinv = np.unique(gm, return_inverse=True)
bs = []
for _ in range(100):
    w = np.bincount(rng.integers(0, len(pu), len(pu)), minlength=len(pu))[pinv].astype(float)
    bs.append(roc_auc_score(crit_m, sC, sample_weight=w) - roc_auc_score(crit_m, sA, sample_weight=w))
lo, hi = np.percentile(bs, [2.5, 97.5])
ci = re.findall(r"[-+]?\d\.\d+", M["RetGainMcmedAuroc"])
check("MC-MED gain CI low", float(ci[1]), lo, 0.004)
check("MC-MED gain CI high", float(ci[2]), hi, 0.004)
check("MIMIC VAL-B critical share", num(M["CritShareMimic"]), (yb <= 1).mean(), 0.006)
check("MC-MED critical share (visits)", num(M["CritShareMcmed"]), crit_m.mean(), 0.006)
shift = json.load(open(RES / "shift_final.json"))
lam = shift["zero_shot"]["C@0.05"]["lam"]
check("MC-MED zero-shot miss @5%", num(M["ShiftMissFive"]), (sC[crit_m] < lam).mean(), 0.0015)
check("MC-MED zero-shot flag @5%", num(M["ShiftFlagFive"]), (sC >= lam).mean(), 0.006)
z = np.load(RES / "nhamcs_scores.npz")
cn, cl = z["crit_n"], z["cluster"]
check("NHAMCS visits", num(M["NhN"]), len(cn), 0)
check("NHAMCS clusters", num(M["NhClusters"]), len(np.unique(cl)), 0)
check("NHAMCS critical share", num(M["NhCrit"]), cn.mean(), 0.006)
for k, mac in (("V", "NhAurocV"), ("T", "NhAurocT"), ("A", "NhAurocA"), ("C", "NhAurocC")):
    check(f"NHAMCS critical AUROC model {k}", num(M[mac]), roc_auc_score(cn, z[f"{k}_n"]), 0.0006)
cu = np.unique(cl)
rng = np.random.default_rng(32)
bs = []
for _ in range(150):
    w = np.bincount(rng.integers(0, len(cu), len(cu)), minlength=len(cu))[cl].astype(float)
    bs.append(roc_auc_score(cn, z["C_n"], sample_weight=w) - roc_auc_score(cn, z["A_n"], sample_weight=w))
ci = re.findall(r"[-+]?\d\.\d+", M["NhGain"])
check("NHAMCS gain C-A (point)", float(ci[0]), roc_auc_score(cn, z["C_n"]) - roc_auc_score(cn, z["A_n"]), 0.0006)
check("NHAMCS gain CI low", float(ci[1]), np.percentile(bs, 2.5), 0.004)
check("NHAMCS gain CI high", float(ci[2]), np.percentile(bs, 97.5), 0.004)
nj = json.load(open(RES / "nhamcs_shift.json"))
for mod, mm, ff, key in (("A", "NhMissA", None, "A_vitals+tfidf@0.05"), ("C", "NhMissC", "NhFlagC", "C_vitals+tfidf+retrieval@0.05")):
    lam_n = nj["zero_shot"][key]["lam"]
    s = z[f"{mod}_n"]
    check(f"NHAMCS zero-shot miss model {mod}", num(M[mm]), (s[cn] < lam_n).mean(), 0.0015)
    if ff:
        check(f"NHAMCS zero-shot flag model {mod}", num(M[ff]), (s >= lam_n).mean(), 0.006)
# MIMIC split counts and test AUROC
try:
    from triagesafe import data as D
    sizes = {n: D.load_split(n) for n in ("train", "val", "test")}
    tot = sum(len(v) for v in sizes.values())
    pts = sum(v.subject_id.nunique() for v in sizes.values())
    ov = len(set(sizes["train"].subject_id) & set(sizes["test"].subject_id)) + len(set(sizes["train"].subject_id) & set(sizes["val"].subject_id)) + len(set(sizes["val"].subject_id) & set(sizes["test"].subject_id))
    check("MIMIC stays", 418084, tot, 0)
    check("MIMIC patients", 201245, pts, 0)
    check("MIMIC patient overlap across splits", 0, ov, 0)
    check("MIMIC train share", 0.70, len(sizes["train"]) / tot, 0.01, "stated 70/15/15 by patient")
    yt = D.labels(sizes["test"]) <= 1
    Ct = np.load(RES / "probs_ret_C_test.npy")
    At = np.load(RES / "probs_ret_A_test.npy")
    check("MIMIC test critical AUROC (model C)", num(M["MimicAuroc"]), roc_auc_score(yt, Ct[:, 0] + Ct[:, 1]), 0.004, "3-seed average in paper; saved probs one run")
    check("MIMIC test gain C-A", num(M["RetGainMimicAuroc"]), roc_auc_score(yt, Ct[:, 0] + Ct[:, 1]) - roc_auc_score(yt, At[:, 0] + At[:, 1]), 0.003)
except Exception as e:  # noqa: BLE001
    res["checks"].append({"claim": "MIMIC counts / test AUROC", "status": "NOT VERIFIED", "note": repr(e)})
    print("NOT VERIFIED MIMIC part:", repr(e))

# ---- ALC-FS macros recomputed from alc_fs.json by an independent path ----
J = json.load(open(RES / "alc_fs.json"))
AM = macros(PAPER / "numbers_alc.tex")
g = lambda s, m, k: J["settings"][s]["sizes"][str(m)]["rules"][k]
exp = {
    "AlcNmin": math.ceil(math.log(0.10) / math.log(0.95)), "AlcNminB": math.ceil(math.log(0.05) / math.log(0.95)),
    "AlcSrcMcMiss": g("mcmed_patients", 100, "C|0.05|source")["mean_miss"],
    "AlcMargMcSmall": g("mcmed_patients", 300, "C|0.05|marginal")["attain"], "AlcMargMcBig": g("mcmed_patients", 2500, "C|0.05|marginal")["attain"],
    "AlcPacMcSmall": g("mcmed_patients", 300, "C|0.05|pac10")["attain"], "AlcPacMcBig": g("mcmed_patients", 2500, "C|0.05|pac10")["attain"],
    "AlcNaiveMcBig": g("mcmed_patients", 1000, "C|0.05|naive")["attain"],
    "AlcPacNcSmall": g("nhamcs_cluster_draws", 300, "C|0.05|pac10")["attain"], "AlcPacNcBig": g("nhamcs_cluster_draws", 2500, "C|0.05|pac10")["attain"],
    "AlcPacNvBig": g("nhamcs_visit_draws", 2500, "C|0.05|pac10")["attain"],
    "AlcFlagPacMc": g("mcmed_patients", 300, "C|0.05|pac10")["mean_flag"], "AlcFlagMargMc": g("mcmed_patients", 300, "C|0.05|marginal")["mean_flag"],
    "AlcFlagPacMcBig": g("mcmed_patients", 2500, "C|0.05|pac10")["mean_flag"], "AlcFlagMargMcBig": g("mcmed_patients", 2500, "C|0.05|marginal")["mean_flag"],
    "AlcDeferMc": g("mcmed_patients", 200, "C|0.05|pac10")["defer_share"],
}
for k, v in exp.items():
    check(f"macro {k}", float(AM[k]), v, 0.0051 if k != "AlcSrcMcMiss" else 0.00051)
# planning macros from first principles
from scipy import stats  # noqa: E402


def vis_needed(a, dl, pi, gam=0.1):
    need = math.ceil(math.log(dl) / math.log(1 - a) - 1e-12)
    m = need
    while sum(stats.binom.pmf(j, m, pi) for j in range(need, m + 1)) < 1 - gam:
        m += 1
    return m


check("macro AlcVisMc (prevalence 0.24 pool share)", float(AM["AlcVisMc"]), vis_needed(0.05, 0.10, J["settings"]["mcmed_patients"]["crit_share"]), 3,
      "macro uses prevalence 0.24 (rounded); exact pool share used here, +-3 visits allowed")
check("macro AlcVisNh (0.19)", float(AM["AlcVisNh"]), vis_needed(0.05, 0.10, J["settings"]["nhamcs_visit_draws"]["crit_share"]), 3)

# ---- references ----
bib = (PAPER / "triagesafe.tex").read_text(encoding="utf-8")
items = re.findall(r"\\bibitem\{(\w+)\}(.*?)(?=\\bibitem|\\end\{thebibliography\})", bib, re.S)
refs = []
for key, body in items:
    row = {"key": key}
    m = re.search(r"doi:\s*([^\s,]+?)\.?(?:\s|$)", body)
    a = re.search(r"arXiv:(\d{4}\.\d{4,5})", body)
    try:
        if m:
            doi = m.group(1).rstrip(".")
            with urllib.request.urlopen(urllib.request.Request(f"https://api.crossref.org/works/{urllib.parse.quote(doi)}", headers={"User-Agent": "citation-check/1.0"}), timeout=30) as r_:
                msg = json.load(r_)["message"]
            title = msg["title"][0].lower()
            words = [w for w in re.findall(r"[a-z]{5,}", re.sub(r"\\.", "", body.lower().split("``")[1].split("''")[0])) if w in title]
            year = msg["issued"]["date-parts"][0][0]
            row.update({"doi": doi, "crossref_title": msg["title"][0][:70], "year": year, "title_word_hits": len(words), "ok": len(words) >= 3 and str(year) in body})
        elif a:
            with urllib.request.urlopen(urllib.request.Request(f"http://export.arxiv.org/api/query?id_list={a.group(1)}", headers={"User-Agent": "citation-check/1.0"}), timeout=30) as r_:
                txt = r_.read().decode("utf-8", "ignore")
            t = re.findall(r"<title>(.*?)</title>", txt, re.S)
            title = (t[-1] if t else "").lower()
            q = re.sub(r"\\.", "", body.lower().split("``")[1].split("''")[0])
            words = [w for w in re.findall(r"[a-z]{5,}", q) if w in title]
            row.update({"arxiv": a.group(1), "arxiv_title": title.strip()[:70], "title_word_hits": len(words), "ok": len(words) >= 3})
        else:
            row.update({"ok": None, "note": "no doi/arXiv id in entry (books/web/other): not machine-checked"})
    except Exception as e:  # noqa: BLE001
        row.update({"ok": None, "note": f"lookup failed: {e!r}"[:100]})
    refs.append(row)
    print(row)
res["references"] = refs
# citation order
text = bib[: bib.index(r"\begin{thebibliography}")]
order = []
for mm in re.finditer(r"\\cite\{([^}]+)\}", text):
    for k in (x.strip() for x in mm.group(1).split(",")):
        if k not in order:
            order.append(k)
res["citation_order_matches_bibliography"] = order == [k for k, _ in items]
(OUT / "audit_manuscript.json").write_text(json.dumps(res, indent=1, default=str))
print("citation order OK:", res["citation_order_matches_bibliography"], "| fails:", [c["claim"] for c in res["checks"] if c.get("status") == "FAIL"])
