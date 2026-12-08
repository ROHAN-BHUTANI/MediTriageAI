"""Supplement tables for v6.1 from the audit outputs (reports/research/audit_v1/audit_results.json) and alc_fs_v61.json.
Writes paper/v6_1/tab_alc_theory.tex and tab_alc_audit.tex and prints the theory-vs-v6.1 agreement."""
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import audit_alc_fs as AU  # noqa: E402  (functions only; main guarded)

OUT = ROOT / "paper" / "v6_1"
OUT.mkdir(exist_ok=True)
J = json.load(open(ROOT / "results" / "triagesafe" / "alc_fs_v61.json"))
A = json.load(open(ROOT / "reports" / "research" / "audit_v1" / "audit_results.json"))
f2 = lambda x: f"{x:.2f}"

# exact theory versus the corrected simulation
pools = {"mcmed_patients": (A["T"]["mcmed_pool"]["N"], A["T"]["mcmed_pool"]["K"]), "nhamcs_visit_draws": (A["T"]["nhamcs_pool"]["N"], A["T"]["nhamcs_pool"]["K"])}
rows, zs = [], []
for st, (N, K) in pools.items():
    for m in (100, 300, 1000, 2500):
        cells = []
        for rule in ("naive", "marginal", "pac10"):
            th = AU.theory_attain(N, K, m, rule)
            sim = J["settings"][st]["sizes"][str(m)]["rules"][f"C|0.05|{rule}"]["attain"]
            zs.append((sim - th) / math.sqrt(max(th * (1 - th), 1e-6) / J["reps"]))
            cells += [f2(th), f2(sim)]
        rows.append(f"{'MC-MED' if st.startswith('mcmed') else 'NHAMCS visits'} & {m} & " + " & ".join(cells) + " \\\\")
t = ("\\begin{tabular}{llcccccc}\\toprule\n & & \\multicolumn{2}{c}{naive} & \\multicolumn{2}{c}{marginal} & \\multicolumn{2}{c}{ALC-FS}\\\\\n"
     "pool & $n$ visits & exact & simulated & exact & simulated & exact & simulated \\\\\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\n")
(OUT / "tab_alc_theory.tex").write_text(t, encoding="utf-8")
print("theory vs v6.1 simulation: max |z| =", round(max(abs(z) for z in zs), 2), "over", len(zs), "cells")

# cluster audit table
C = A["C"]
rows = []
for m in ("100", "300", "1000", "2500"):
    hy, pn, wh = C["hospital_year_draws_reproduced"][m], C["permutation_null_pseudo_clusters"][m], C["whole_hospital_draws_all_years_together"][m]
    rows.append(f"{hy['realised_size']:.0f} & {hy['n_crit']:.0f} & {f2(pn['pac10'])} & {f2(hy['pac10'])} & {f2(wh['pac10'])} \\\\")
t = ("\\begin{tabular}{rrccc}\\toprule\nrealised visits & crit. & permuted clusters & hospital-years & whole hospitals \\\\\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\n")
(OUT / "tab_alc_audit.tex").write_text(t, encoding="utf-8")
mac = {
    "AuditIccScore": f"{C['icc_critical_score_among_critical']['icc']:.2f}", "AuditHospCodes": C["unique_hospcodes"], "AuditHospMulti": C["hospcodes_in_more_than_one_year"],
    "AuditCritPerCluster": f"{C['critical_per_cluster']['mean']:.0f}", "AuditPermBig": f2(C["permutation_null_pseudo_clusters"]["2500"]["pac10"]),
    "AuditClusterBig": f2(C["hospital_year_draws_reproduced"]["2500"]["pac10"]), "AuditWholeBig": f2(C["whole_hospital_draws_all_years_together"]["2500"]["pac10"]),
}
with open(OUT / "numbers_alc.tex", "a", encoding="utf-8") as fh:
    fh.write("\n".join(f"\\newcommand{{\\num{k}}}{{{v}}}" for k, v in mac.items()) + "\n")
print(mac)
