# -*- coding: utf-8 -*-
"""Gate 4B: propose family-level split S2 over the 86 EXISTING concept families (no new data). Writes new files only.
Clusters = manual related-concept groups + TF-IDF near-duplicate merging (cosine on all English text of a family).
Partitions: train / dev / eval. There is NO sealed challenge partition in S2: every current family has been seen in Gate 4 review (EXPOSED).
Search: seeded random assignment of clusters, scoring specialist x partition and urgency x partition coverage; best score kept.
"""
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "data/meditriageai_hx/pilot_v1_2_style_balanced.jsonl"
OUT_MAP = ROOT / "data/meditriageai_hx/splits_S2_family_map.json"
OUT_COV = ROOT / "reports/dataset_rebuild/gate4b/S2_coverage.json"
SEED = 20261213
COS_MERGE = 0.5
TARGET = {"dev": 0.18, "eval": 0.28}  # fraction of families
MANUAL = [
    ["thunderclap_headache", "severe_migraine", "recurrent_mild_headache", "occasional_headache_old", "headache_severe"],
    ["mild_cough_week", "chronic_cough_old"],
    ["fever_high", "fever_stiff_neck", "fever_rash", "infant_not_feeding_fever"],
    ["breathless_rest", "breathless_walking", "wheeze_night"],
    ["heavy_bleed", "deep_cut", "minor_cut"],
    ["pregnancy_bleed_faint", "preg_bleed_pain", "routine_antenatal"],
    ["rigid_belly", "rlq_pain_rising", "abd_pain_severe"],
    ["knee_pain_walk", "knee_stiff_years"],
    ["blood_in_urine", "urine_routine", "frequent_urination", "uti_fever"],
    ["sore_throat", "throat_swell_swallow"],
    ["faint_palpitation", "palpitations_episodes", "panic_attacks"],
    ["vomit_blood", "vomit_diarrhoea", "black_stool_dizzy"],
    ["blocked_nose", "seasonal_sneeze", "itchy_eyes"],
    # Non-clinical classes: vague_* / oos_* are short template-like families. Merging all of them into one cluster would make INSUFF/OOS unevaluable,
    # so each class is split into two clusters (DISCLOSED trade-off: vague_i share a similar 'unspecified complaint' pattern, so cross-partition similarity is higher than for clinical families).
    ["vague_0", "vague_1", "vague_2"], ["vague_3", "vague_4", "vague_5"],
    ["oos_0", "oos_1"], ["oos_2", "oos_3"],
]


def ulabel(lb):
    return "INSUFF" if lb["insufficient_information"] else "OOS" if lb["out_of_scope"] else lb["urgency"]


def main():
    R = [json.loads(l) for l in open(SRC, encoding="utf-8")]
    fam = {}
    for r in R:
        f = fam.setdefault(r["concept_family"], {"spec": r["labels"]["primary_specialist"] or "none", "urg": set(), "s1": r["quality"]["split_group"], "text": [], "n": 0})
        f["urg"].add(ulabel(r["labels"]))
        f["n"] += 1
        f["text"].append(r["variants"]["english"]["text"])
        f["text"] += [e["text"] for e in r.get("extra_variants", {}).get("english", [])]
    names = sorted(fam)
    parent = {n: n for n in names}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        parent[find(a)] = find(b)

    for g in MANUAL:
        for x in g[1:]:
            union(g[0], x)
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
    X = vec.fit_transform([" ".join(fam[n]["text"]) for n in names])
    S = cosine_similarity(X)
    auto_pairs = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            if S[i, j] >= COS_MERGE:
                auto_pairs.append((names[i], names[j], round(float(S[i, j]), 3)))
                union(names[i], names[j])
    clusters = defaultdict(list)
    for n in names:
        clusters[find(n)].append(n)
    cl = sorted(clusters.values(), key=lambda c: c[0])
    rng = random.Random(SEED)
    nf = len(names)
    quota = {"dev": round(TARGET["dev"] * nf), "eval": round(TARGET["eval"] * nf)}
    specs = sorted({fam[n]["spec"] for n in names})
    urgs = sorted({u for n in names for u in fam[n]["urg"]})

    def assign(order):
        a, cnt = {}, Counter()
        for c in order:
            # greedy fill: put cluster into eval, then dev, until quota; remainder train
            for p in ("eval", "dev"):
                if cnt[p] + len(c) <= quota[p] + 1:
                    a[tuple(c)] = p
                    cnt[p] += len(c)
                    break
            else:
                a[tuple(c)] = "train"
        return a

    def score(a):
        by = defaultdict(lambda: defaultdict(set))
        for c, p in a.items():
            for n in c:
                by[p]["spec"].update([fam[n]["spec"]])
                by[p]["urg"].update(fam[n]["urg"])
        tr = {p: sum(len(c) for c, q in a.items() if q == p) for p in ("train", "dev", "eval")}
        s = 3 * len(by["eval"]["spec"]) + 3 * len(by["eval"]["urg"]) + len(by["dev"]["spec"]) + len(by["dev"]["urg"])
        s -= 2 * abs(tr["eval"] - quota["eval"]) + abs(tr["dev"] - quota["dev"])
        for u in urgs:
            for p in ("train", "eval"):
                if not any(u in fam[n]["urg"] for c, q in a.items() if q == p for n in c):
                    s -= 8
        # each specialist must keep >=2 train families when it has >=4
        for sp in specs:
            if sp != "none" and sum(1 for c, p in a.items() if p == "train" for n in c if fam[n]["spec"] == sp) < 2:
                s -= 5
        return s

    best, best_s = None, -1e9
    for _ in range(20000):
        order = cl[:]
        rng.shuffle(order)
        a = assign(order)
        sc = score(a)
        if sc > best_s:
            best, best_s = a, sc
    fam_part = {n: p for c, p in best.items() for n in c}
    cov = {"seed": SEED, "n_families": nf, "n_clusters": len(cl), "auto_merged_pairs_cosine>=%.2f" % COS_MERGE: auto_pairs, "manual_groups": MANUAL,
           "search_score": best_s, "partition_families": dict(Counter(fam_part.values())), "partition_scenarios": {}, "by_specialist": {}, "by_urgency": {},
           "s1_for_comparison": {"families_per_partition": dict(Counter(fam[n]["s1"] for n in names)), "specialists_with_no_test_family": [], "specialists_with_no_eval_family_s2": []}}
    for p in ("train", "dev", "eval"):
        cov["partition_scenarios"][p] = sum(fam[n]["n"] for n in names if fam_part[n] == p)
    for sp in specs:
        cov["by_specialist"][sp] = {p: sum(1 for n in names if fam[n]["spec"] == sp and fam_part[n] == p) for p in ("train", "dev", "eval")}
        if cov["by_specialist"][sp]["eval"] == 0:
            cov["s1_for_comparison"]["specialists_with_no_eval_family_s2"].append(sp)
        if not any(fam[n]["s1"] == "test" for n in names if fam[n]["spec"] == sp):
            cov["s1_for_comparison"]["specialists_with_no_test_family"].append(sp)
    for u in urgs:
        cov["by_urgency"][u] = {p: sum(1 for n in names if u in fam[n]["urg"] and fam_part[n] == p) for p in ("train", "dev", "eval")}
    # leakage check: no cluster spans partitions
    cov["clusters_spanning_partitions"] = sum(1 for c in cl if len({fam_part[n] for n in c}) > 1)
    cov["max_cosine_between_families"] = round(float(np.max(S - np.eye(len(S)) * 2)), 3)
    cov["max_eval_families_per_cell"] = "see by_specialist / by_urgency; every cell has <=3 independent families => per-class recall CIs are wide (Wilson half-width >=0.29 at n=5)"
    cov["evaluation_feasibility"] = ("NOT reliable for 13-way specialist classification: 4-10 families per specialist in total, so eval holds 1-3 families per specialist. "
                                     "Urgency (7 classes) is evaluable only descriptively. S2 is a development protocol; a sealed fresh challenge set must be generated (see GATE4B_DATASET_REDESIGN.md).")
    m = {"split_version": "S2-proposed", "created_by": "scripts/hx/build_splits_s2.py", "source": SRC.name, "seed": SEED,
         "exposure_status": "ALL 86 families EXPOSED (inspected in Gate 4 researcher review). S1 test and challenge were inspected and are EXPOSED, never 'untouched'. No sealed challenge partition exists yet.",
         "status": "PROPOSAL for independent review; not applied to any training run; no model trained",
         "family_partition": {n: {"s2": fam_part[n], "s1": fam[n]["s1"], "specialist": fam[n]["spec"], "urgency": sorted(fam[n]["urg"]), "exposed": True,
                                 "cluster": sorted(c for c in cl if n in c)[0] if False else next(c[0] for c in cl if n in c)} for n in names}}
    json.dump(m, open(OUT_MAP, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    json.dump(cov, open(OUT_COV, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(json.dumps({k: cov[k] for k in ("n_clusters", "partition_families", "partition_scenarios", "by_specialist", "by_urgency", "clusters_spanning_partitions", "search_score")}, indent=0))
    print("auto pairs:", auto_pairs)


if __name__ == "__main__":
    main()
