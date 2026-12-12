# -*- coding: utf-8 -*-
"""Gate 4B: narrative-style and surface-feature association with urgency (before/after). Read-only on data.

Features are heuristic proxies computed on the English text of every authored text unit (original, phrasing C, style counterfactual, surface variant).
Association = bias-corrected Cramer's V between urgency class (U1-U5, INSUFF, OOS) and the feature; units are texts, which cluster by family,
so values are descriptive, not inferential.
Usage: python scripts/hx/gate4b_style_audit.py --data PATH --out OUT.json
"""
import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

FIRST = re.compile(r"\b(I|I'm|I've|me|my|we|our|us)\b", re.I)
OBSERVER = re.compile(r"\b(he|she|his|her|him|they|their|my (father|mother|dad|mom|son|daughter|brother|sister|wife|husband|child|baby|friend|neighbour|colleague|uncle|aunt|grandfather|grandmother)|the (baby|newborn|child|patient|person)|person on|expecting mother|tiny baby)\b", re.I)
VERB = re.compile(r"\b(is|are|am|was|were|have|has|had|feel|feels|felt|get|gets|got|can|cannot|can't|hurts|keeps|started|came|need|want|would|took|drank|fell|bit|passed|noticed|missed|swallowed|woke|ran|run|going|stuck|bleeding)\b", re.I)
NEG = re.compile(r"\b(no|not|nothing|without|never|cannot|can't|won't|isn't|don't|doesn't|hasn't)\b", re.I)
TIME = re.compile(r"\b(days?|weeks?|hours?|months?|years?|since|yesterday|morning|today|minutes?|ago|night|every|tonight|week|evenings?|afternoons?)\b", re.I)
INFORMAL = re.compile(r"(^hi\b|^hello\b|\bsir\b|please help|good morning|\bpls\b|\bdoc\b|\.\.\.|!|\bhelp\b)", re.I)
OPENER = re.compile(r"^(hello doctor|hi|sir|please help|good morning|namaste doctor|doctor sahab)\b", re.I)
CTX = re.compile(r"(I am at home right now\.|I am at my workplace\.|We are travelling at the moment\.)")


def person(t):
    if OBSERVER.search(t):
        return "observer"
    if FIRST.search(t):
        return "first"
    return "neutral"


def form(t):
    n = len(re.findall(r"\w+", t))
    return "fragment" if (n <= 8 or not VERB.search(t)) else "sentence"


def length_bin(t):
    n = len(re.findall(r"\w+", t))
    return "len<=8" if n <= 8 else "len9-14" if n <= 14 else "len15+"


def final_punct(t):
    t = t.strip()
    return t[-1] if t and t[-1] in ".?!" else "none"


def ctx_pos(t):
    m = CTX.search(t)
    if not m:
        return "no_ctx"
    return "ctx_first" if m.start() < 25 else "ctx_last"


def casing(t):
    return "lower_start" if t[:1].islower() else "upper_start"


FEATS = {"person": person, "form": form, "informal_marker": lambda t: "informal" if INFORMAL.search(t) else "neutral", "negation": lambda t: "neg" if NEG.search(t) else "no_neg",
         "time_expression": lambda t: "time" if TIME.search(t) else "no_time", "length": length_bin, "opener": lambda t: "opener" if OPENER.search(t) else "no_opener",
         "final_punctuation": final_punct, "ctx_position": ctx_pos, "casing": casing}


def ulabel(r):
    lb = r["labels"]
    return "INSUFF" if lb["insufficient_information"] else "OOS" if lb["out_of_scope"] else lb["urgency"]


def english_units(r):
    out = [("original", r["variants"]["english"]["text"])]
    for e in r.get("extra_variants", {}).get("english", []):
        out.append(("phrasingC", e["text"]))
    for e in r.get("style_variants", {}).get("english", []):
        out.append(("style_cf", e["text"]))
    for e in r.get("surface_variants", {}).get("english", []):
        out.append(("surface", e["text"]))
    return out


def cramers_v(pairs):
    tab = defaultdict(Counter)
    for a, b in pairs:
        tab[a][b] += 1
    rows, cols = sorted(tab), sorted({b for c in tab.values() for b in c})
    n = sum(sum(c.values()) for c in tab.values())
    if len(rows) < 2 or len(cols) < 2:
        return 0.0
    rt = {a: sum(tab[a].values()) for a in rows}
    ct = {b: sum(tab[a][b] for a in rows) for b in cols}
    chi = sum((tab[a][b] - rt[a] * ct[b] / n) ** 2 / (rt[a] * ct[b] / n) for a in rows for b in cols)
    phi2 = chi / n
    r_, k_ = len(rows), len(cols)
    phi2c = max(0.0, phi2 - (k_ - 1) * (r_ - 1) / (n - 1))
    rc, kc = r_ - (r_ - 1) ** 2 / (n - 1), k_ - (k_ - 1) ** 2 / (n - 1)
    d = min(kc - 1, rc - 1)
    return round(math.sqrt(phi2c / d), 3) if d > 0 else 0.0


def audit(R, only=None):
    units = [(ulabel(r), kind, t, r["concept_family"]) for r in R for kind, t in english_units(r) if only is None or kind in only]
    out = {"n_units": len(units), "association_cramers_v": {}, "distribution_by_class": {}}
    for name, fn in FEATS.items():
        out["association_cramers_v"][name] = cramers_v([(u, fn(t)) for u, _, t, _ in units])
        dist = defaultdict(Counter)
        for u, _, t, _ in units:
            dist[u][fn(t)] += 1
        out["distribution_by_class"][name] = {u: {k: round(v / sum(c.values()), 3) for k, v in sorted(c.items())} for u, c in sorted(dist.items(), key=lambda x: str(x[0]))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--kinds", default=None, help="comma list of unit kinds to include (original,phrasingC,style_cf,surface)")
    a = ap.parse_args()
    R = [json.loads(l) for l in open(a.data, encoding="utf-8") if l.strip()]
    res = audit(R, set(a.kinds.split(",")) if a.kinds else None)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(a.data, res["n_units"], res["association_cramers_v"])
    print("person by class:", res["distribution_by_class"]["person"])


if __name__ == "__main__":
    main()
