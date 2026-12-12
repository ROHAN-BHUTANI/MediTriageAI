# -*- coding: utf-8 -*-
"""Gate 4 analysis: per-scenario researcher-review checks, shortcut audit, language audit. Never touches test/challenge for fitting.

Usage: python scripts/hx/gate4_analysis.py --data data/meditriageai_hx/pilot_v1.jsonl --out reports/dataset_rebuild/gate4/v1_0
Writes JSON results and a per-scenario CSV. Read-only on the dataset.
"""
import argparse
import csv
import difflib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "hx"))
import gate4_verdicts as V  # noqa: E402

LANGS = ["english", "hindi", "romanized_hindi", "hinglish"]
OPENERS = ["hello doctor", "hi", "sir", "please help", "good morning", "namaste doctor", "doctor sahab", "kripya madad kijiye", "सर", "नमस्ते डॉक्टर",
           "डॉक्टर साहब", "कृपया मदद कीजिए", "please help kijiye"]
NEG = {"english": r"\b(no|not|nothing|without|never)\b", "hindi": r"(नहीं|कोई नई|बिना)", "romanized_hindi": r"\b(nahin|nahi|nhi|koi)\b", "hinglish": r"\b(nahi|nahin|nhi|no)\b"}
TIMEX = {"english": r"\b(days?|weeks?|hours?|months?|years?|since|yesterday|morning|today|minutes?|ago|night|every)\b",
         "hindi": r"(दिन|हफ़्ते|हफ्ते|घंटे|महीने|साल|से|कल|सुबह|आज|मिनट|रात|हर)", "romanized_hindi": r"\b(din|hafte|ghante|mahine|saal|saalon|kal|subah|aaj|minute|raat|har)\b",
         "hinglish": r"\b(din|weeks?|hours?|months?|saalon|kal|subah|aaj|minutes?|raat|har|days?)\b"}
MASC = re.compile(r"\b(raha|gaya|tha|sakta|karta|rehta|chahta|hua|badha|sota|kar raha|ja raha|aaya)\b|(रहा|गया|था|सकता|करता|रहता|चाहता|हुआ|बढ़ा|सोता)")
FEM = re.compile(r"\b(rahi|gayi|gai|thi|sakti|karti|rehti|chahti|hui|badhi|soti|aayi)\b|(रही|गई|थी|सकती|करती|रहती|चाहती|हुई|बढ़ी|सोती)")
AGE_CUES = [("infant", r"\b(baby|newborn|infant|\d+[- ]?month[- ]old)\b|नवजात|बच्चे को|महीने के बच्चे|navjaat|do (mahine|month) ke (bachche|baby)"),
            ("child", r"\b(my child|child)\b|मेरे बच्चे|mere bachche|bachche ne")]
# anchors: english regex -> equivalent patterns in other languages (meaning-preservation check)
ANCHORS = [
    (r"\bgroin\b", {"hindi": r"जाँघ|पेड़ू|कमर और जाँघ|अंडकोष", "romanized_hindi": r"jaangh|jangh|pedu|andkosh", "hinglish": r"groin|jaangh"}),
    (r"\bwrist\b", {"hindi": r"कलाई", "romanized_hindi": r"kalai", "hinglish": r"wrist|kalai"}),
    (r"\bforearm\b", {"hindi": r"बाँह|बांह|हाथ", "romanized_hindi": r"baanh|haath", "hinglish": r"forearm|baanh|arm"}),
    (r"\btestic", {"hindi": r"अंडकोष", "romanized_hindi": r"andkosh", "hinglish": r"testic"}),
    (r"\bchest\b", {"hindi": r"छाती|सीने|सीना", "romanized_hindi": r"chhati|seene|seena", "hinglish": r"chest|seene"}),
    (r"\b(stomach|belly(?! button)|abdomen|abdominal)\b", {"hindi": r"पेट", "romanized_hindi": r"\bpet\b|\bpait\b", "hinglish": r"\bpet\b|\bpait\b|stomach|abdomen"}),
    (r"\b(throat)\b", {"hindi": r"गला|गले|गर्दन", "romanized_hindi": r"gala|gale|gardan", "hinglish": r"throat|gala|gale"}),
    (r"\bear\b", {"hindi": r"कान", "romanized_hindi": r"kaan", "hinglish": r"\bear\b|kaan"}),
    (r"\b(?<!back of the )back\b(?! of)", {"hindi": r"कमर|पीठ", "romanized_hindi": r"kamar|peeth", "hinglish": r"back|kamar|peeth"}),
    (r"\b(knee|knees)\b", {"hindi": r"घुटन", "romanized_hindi": r"ghutn", "hinglish": r"knee|ghutn"}),
    (r"\bankle\b", {"hindi": r"टखन", "romanized_hindi": r"takhn", "hinglish": r"ankle|takhn"}),
    (r"\bfever\b", {"hindi": r"बुखार|गर्म", "romanized_hindi": r"bukh|bukar|garam", "hinglish": r"fever|bukh|bukar|garam"}),
    (r"\bcough", {"hindi": r"खाँसी|खांसी", "romanized_hindi": r"khaansi|khansi|khasi", "hinglish": r"cough|khaansi|khansi"}),
    (r"\bvomit", {"hindi": r"उल्टी|मितली", "romanized_hindi": r"ulti|mitli|ultee", "hinglish": r"vomit|ulti|nausea"}),
    (r"\burin", {"hindi": r"पेशाब|मूत्र|गुर्दे", "romanized_hindi": r"peshaab|gurde", "hinglish": r"urin|peshaab|kidney"}),
    (r"\bsnake", {"hindi": r"साँप|सांप", "romanized_hindi": r"saanp|sanp", "hinglish": r"snake|saanp"}),
    (r"\bpregnan", {"hindi": r"गर्भवती", "romanized_hindi": r"garbhvati", "hinglish": r"pregnan"}),
    (r"\bblood\b(?! pressure)|\bbleed", {"hindi": r"खून|ब्लीडिंग|ब्लड", "romanized_hindi": r"khoon|bleeding|blood", "hinglish": r"blood|bleed|khoon"}),
    (r"\bswell|swollen|swelling", {"hindi": r"सूज|सुजन|सूजन", "romanized_hindi": r"sooj|sujan|soojh", "hinglish": r"swell|swelling|sooj|sujan|swollen"}),
    (r"\bitch", {"hindi": r"खुजल", "romanized_hindi": r"khujl", "hinglish": r"itch|khujli"}),
    (r"\bsleep(?!y)", {"hindi": r"नींद|सोता|सोने", "romanized_hindi": r"neend|sota", "hinglish": r"sleep|neend|sota"}),
    (r"\bheadache\b", {"hindi": r"सिरदर्द|सिर", "romanized_hindi": r"sirdard|sir\b", "hinglish": r"headache|sirdard|sar\b|sir\b"}),
    (r"\bbreath|breathing|breathless", {"hindi": r"सांस|साँस|हाँफ", "romanized_hindi": r"saans|sans|saas|haanf", "hinglish": r"breath|saans|sans"}),
]


def load(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def toks(t):
    return [w for w in re.split(r"[\s.,।?!;:()\"'\-]+", t.lower()) if w]


def ulabel(r):
    lb = r["labels"]
    return "INSUFF" if lb["insufficient_information"] else "OOS" if lb["out_of_scope"] else lb["urgency"]


def slabel(r):
    return r["labels"]["primary_specialist"] or "none"


def all_texts(r, lang):
    """original text plus any extra variants (v1.1)."""
    out = [r["variants"][lang]["text"]]
    out += [e["text"] for e in r.get("extra_variants", {}).get(lang, [])]
    out += [e["text"] for e in r.get("style_variants", {}).get(lang, [])]  # Gate 4B (absent in v1.0/v1.1)
    out += [e["text"] for e in r.get("surface_variants", {}).get(lang, [])]
    return out


def language_checks(v, applied_spellings=()):
    """v: dict lang -> text for ONE variant set (original or an extra phrasing). applied_spellings: variants substituted by respell()."""
    flags = []
    sim = difflib.SequenceMatcher(None, v["romanized_hindi"].lower(), v["hinglish"].lower()).ratio()
    if v["romanized_hindi"].lower() == v["hinglish"].lower():
        flags.append("hinglish_identical_to_romanized")
    elif sim >= 0.9:
        flags.append("hinglish_near_identical_to_romanized")
    for l in ("romanized_hindi", "hinglish"):
        t = v[l]
        if re.search(r"[\u0900-\u097F]", t):
            flags.append(f"{l}_contains_devanagari")
        if re.search(r"\b(he|or)\b", t) and ({"he", "or"} & set(applied_spellings.get(l, ()) if isinstance(applied_spellings, dict) else ())):
            flags.append(f"{l}_ambiguous_spelling_he_or")
    if re.search(r"[A-Za-z]{3,}", v["hindi"]):
        flags.append("hindi_contains_latin_words")
    # mixed-gender-marker heuristic was tested and rejected: it fires on legitimate masculine-noun/feminine-subject sentences (false positives)
    en = v["english"].lower()
    for pat, other in ANCHORS:
        if re.search(pat, en):
            for l, p in other.items():
                if not re.search(p, v[l].lower() if l != "hindi" else v[l]):
                    flags.append(f"anchor_missing:{pat}:{l}")
    nums = lambda t: sorted(re.findall(r"\d+", t))
    if nums(v["english"]) != nums(v["hinglish"]) and any(nums(v[l]) for l in LANGS):
        flags.append("digit_mismatch")
    return flags


def applied_of(r):
    return {l: {a["variant"] for a in r["variants"][l].get("variation_metadata", {}).get("spelling_variants_applied", [])} for l in ("romanized_hindi", "hinglish")}


def age_attr(r):
    if r["scenario"].get("age_group", "unspecified") != "unspecified":
        return None
    en = r["variants"]["english"]["text"].lower()
    t = " ".join(r["variants"][l]["text"].lower() for l in LANGS)
    for g, pat in AGE_CUES:
        if re.search(pat, en) or re.search(pat, t):
            return g
    return None


def review_scenario(r, v11=False):
    fam = r["concept_family"]
    concerns, status = [], "accepted"
    lf = language_checks({l: r["variants"][l]["text"] for l in LANGS}, applied_of(r))
    for e in zip(*[r.get("extra_variants", {}).get(l, []) for l in LANGS]):
        lf += ["extra:" + f for f in language_checks({l: x["text"] for l, x in zip(LANGS, e)})]
    ag = age_attr(r)
    if ag and r["scenario"].get("age_group", "unspecified") == "unspecified":
        concerns.append(f"text states a {ag} but age_group is 'unspecified'")
        status = "revision_required"
    for key, d, kind in ((fam, V.LANG_REVISION, "language"),):
        if key in d:
            concerns.append(d[key] + (" [corrected in v1.1; re-review pending]" if v11 else ""))
            status = "accepted_with_concern" if v11 else "revision_required"
    if fam in V.SPEC_CONCERN and status == "accepted":
        status = "accepted_with_concern"
    if fam in V.SPEC_CONCERN:
        concerns.append("specialist: " + V.SPEC_CONCERN[fam])
    if fam in V.URG_CONCERN:
        concerns.append("urgency: " + V.URG_CONCERN[fam])
        if status == "accepted":
            status = "accepted_with_concern"
    en0 = r["variants"]["english"]["text"]
    if re.match(r"^(Hello doctor|Hi|Please help|Sir|Good morning), (?!I\b|I')[A-Z]", en0):
        concerns.append("rendering: capital letter after opener (generator bug in vague/out-of-scope branch)")
        status = "revision_required"
    if r["scenario"].get("onset") == "gradual" and fam in ("ankle_no_weight", "deep_cut"):
        concerns.append("contradiction: 'gradual' onset clause attached to an injury (cut/twist) that is inherently sudden")
        status = "revision_required"
    if r["scenario"].get("associated_symptoms"):
        concerns.append("shortcut: associated-symptom clause occurs only in U4 and insufficient-information scenarios in this generator")
        status = "accepted_with_concern" if status == "accepted" else status
    if r["scenario"].get("duration"):
        concerns.append("shortcut: duration clause occurs only in U3/U4 scenarios in this generator")
        status = "accepted_with_concern" if status == "accepted" else status
    lb = r["labels"]
    if lb["uncertain"] and not lb["alternative_urgency"]:
        concerns.append("uncertain without alternative_urgency")
        status = "revision_required"
    if lb["urgency"] is None and not (lb["insufficient_information"] or lb["out_of_scope"]):
        concerns.append("urgency null without flag")
        status = "rejected"
    ling = "flagged" if lf else "automated_checks_only"
    serious = [f for f in lf if f.startswith(("anchor_missing", "digit_mismatch", "hindi_contains_latin", "romanized_hindi_contains_dev", "hinglish_contains_dev"))]
    if serious and status == "accepted":
        status = "accepted_with_concern"
    non_serious = [f for f in lf if f not in serious]
    for f in lf:
        concerns.append("language: " + f)
    return {"status": status, "concerns": concerns, "linguistic_flags": lf, "linguistic_status": ling, "age_cue": ag}


def shortcut_audit(R, min_n=8):
    """Per target (urgency / specialist) and per language: tokens with high purity. Uses all partitions descriptively (no model fitting)."""
    out = {}
    for tname, fn, subset in (("urgency", ulabel, lambda r: True), ("specialist", slabel, lambda r: r["labels"]["primary_specialist"] is not None)):
        out[tname] = {}
        for lang in LANGS:
            tok_cls = defaultdict(Counter)
            tok_fam = defaultdict(set)
            n_tot = Counter()
            for r in R:
                if not subset(r):
                    continue
                y = fn(r)
                for t in all_texts(r, lang):
                    n_tot[y] += 1
                    for w in set(toks(t)):
                        tok_cls[w][y] += 1
                        tok_fam[w].add(r["concept_family"])
            rows = []
            total = sum(n_tot.values())
            for w, c in tok_cls.items():
                n = sum(c.values())
                if n < min_n:
                    continue
                y, k = c.most_common(1)[0]
                pur = k / n
                base = n_tot[y] / total
                if pur >= 0.9 and base < 0.5:
                    rows.append({"token": w, "class": y, "purity": round(pur, 3), "n_texts": n, "n_families": len(tok_fam[w]), "class_base_rate": round(base, 3)})
            rows.sort(key=lambda x: (-x["n_families"], -x["purity"], -x["n_texts"]))
            out[tname][lang] = rows
    return out


def structure_audit(R):
    res = {"length_by_urgency": {}, "negation_rate_by_urgency": {}, "time_expression_rate_by_urgency": {}, "opener_by_urgency": {}, "gender_marker_by_urgency": {}}
    by = defaultdict(list)
    for r in R:
        by[ulabel(r)].append(r)
    for y, rs in sorted(by.items(), key=lambda x: str(x[0])):
        res["length_by_urgency"][y] = {l: round(sum(len(toks(t)) for r in rs for t in all_texts(r, l)) / sum(len(all_texts(r, l)) for r in rs), 2) for l in LANGS}
        res["negation_rate_by_urgency"][y] = {l: round(sum(bool(re.search(NEG[l], t.lower())) for r in rs for t in all_texts(r, l)) / sum(len(all_texts(r, l)) for r in rs), 3) for l in LANGS}
        res["time_expression_rate_by_urgency"][y] = {l: round(sum(bool(re.search(TIMEX[l], t.lower())) for r in rs for t in all_texts(r, l)) / sum(len(all_texts(r, l)) for r in rs), 3) for l in LANGS}
        oc = Counter()
        for r in rs:
            tt = r["variants"]["english"]["text"].lower()
            oc[next((o for o in OPENERS if tt.startswith(o)), "(none)")] += 1
        res["opener_by_urgency"][y] = {k: round(v / len(rs), 3) for k, v in oc.most_common()}
        gm = Counter()
        for r in rs:
            t = r["variants"]["hindi"]["text"]
            gm["fem" if FEM.search(t) and not MASC.search(t) else "masc" if MASC.search(t) and not FEM.search(t) else "none_or_mixed"] += 1
        res["gender_marker_by_urgency"][y] = {k: round(v / len(rs), 3) for k, v in gm.items()}
    third = re.compile(r"\b(he|she|his|her|him|they|my (father|mother|son|daughter|brother|sister|wife|husband|child|baby))\b|^(the newborn|tiny baby|person on|expecting mother|food went|a snake|wound|reaction|swallowed|severe burns|fell off|just now|coming in|time to)", re.I)
    res["third_person_or_observer_rate_by_urgency_english"] = {y: round(sum(bool(third.search(t)) for r in rs for t in all_texts(r, "english")) / sum(len(all_texts(r, "english")) for r in rs), 3) for y, rs in sorted(by.items(), key=lambda x: str(x[0]))}
    return res


def template_audit(R):
    fam_first = Counter()
    cls_tmpl = defaultdict(Counter)
    for r in R:
        t = " ".join(toks(r["variants"]["english"]["text"])[:4])
        cls_tmpl[ulabel(r)][t] += 1
    top = {y: c.most_common(3) for y, c in cls_tmpl.items()}
    det = Counter(r["concept_family"] for r in R)
    fam_lbl = defaultdict(set)
    for r in R:
        fam_lbl[r["concept_family"]].add(ulabel(r))
    single = sum(1 for f, s in fam_lbl.items() if len(s) == 1)
    return {"top_first_4_tokens_by_urgency": {str(k): v for k, v in top.items()},
            "families": len(fam_lbl), "families_with_single_urgency": single,
            "note": "Label is a function of concept family (except 4 onset-dependent families); family-level splitting is therefore mandatory."}


def cue_classifiers(R, seed=0):
    """Leave-family-out 5-fold CV on train+dev partitions only (test/challenge never used). Every authored text (original + any extra phrasing) is a document."""
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score
    from sklearn.model_selection import GroupKFold
    from scipy.sparse import csr_matrix
    rs = [r for r in R if r["quality"]["split_group"] in ("train", "dev")]

    def txt(r, k, lang):
        return all_texts(r, lang)[k]  # original, extra (v1.1), style/surface (v1.2); identical to old behaviour on v1.0/v1.1

    docs = [(i, k) for i, r in enumerate(rs) for k in range(len(all_texts(r, "english")))]
    groups_d = np.array([rs[i]["concept_family"] for i, _ in docs])
    out = {}
    for tname, fn in (("urgency", ulabel), ("specialist", slabel)):
        y_d = np.array([fn(rs[i]) for i, _ in docs])
        maj = Counter(y_d).most_common(1)[0][1] / len(y_d)
        res = {"n_scenarios": len(rs), "n_documents": len(docs), "n_families": len(set(groups_d)), "majority_accuracy": round(maj, 3)}
        gkf = GroupKFold(n_splits=5)

        def run(feats_fn, name, y=y_d):
            preds = np.empty(len(y), dtype=object)
            for tr, te in gkf.split(np.zeros(len(y)), y, groups_d):
                Xtr, Xte = feats_fn([docs[j] for j in tr], [docs[j] for j in te])
                clf = LogisticRegression(max_iter=300, class_weight="balanced").fit(Xtr, y[tr])
                preds[te] = clf.predict(Xte)
            res[name] = {"macro_f1": round(f1_score(y, preds, average="macro"), 3), "accuracy": round(float((preds == y).mean()), 3)}
            if name == "bow_english":
                res["bow_english_per_class_recall"] = {c: round(float((preds[y == c] == c).mean()), 3) for c in sorted(set(y))}

        def text_feats(lang, analyzer, ngr):
            def f(tr, te):
                v = TfidfVectorizer(analyzer=analyzer, ngram_range=ngr, min_df=2, sublinear_tf=True)
                return v.fit_transform([txt(rs[i], k, lang) for i, k in tr]), v.transform([txt(rs[i], k, lang) for i, k in te])
            return f

        def struct_feats(tr, te):
            def feat(d):
                r, k = rs[d[0]], d[1]
                t = txt(r, k, "english")
                tl = t.lower()
                h = txt(r, k, "hindi")
                return [len(toks(t)), len(t), bool(re.search(NEG["english"], tl)), bool(re.search(TIMEX["english"], tl)), t.count(","),
                        int(any(tl.startswith(o) for o in OPENERS)), bool(FEM.search(h)), bool(MASC.search(h))]
            A_ = np.array([feat(d) for d in tr], float)
            B_ = np.array([feat(d) for d in te], float)
            m, s = A_.mean(0), A_.std(0) + 1e-9
            return csr_matrix((A_ - m) / s), csr_matrix((B_ - m) / s)

        for lang in LANGS:
            run(text_feats(lang, "word", (1, 1)), f"bow_{lang}")
        run(text_feats("english", "char_wb", (2, 4)), "char_english")
        run(struct_feats, "structure_only(len,neg,time,commas,opener,gender)")
        rng = np.random.default_rng(seed)
        fams = sorted(set(groups_d))
        fl = {f: y_d[list(groups_d).index(f)] for f in fams}
        perm = rng.permutation(len(fams))
        pm = {f: fl[fams[perm[i]]] for i, f in enumerate(fams)}
        run(text_feats("english", "word", (1, 1)), "permuted_label_control_bow_english", y=np.array([pm[g] for g in groups_d]))
        out[tname] = res
    return out


def taxonomy_audit(R):
    order = ["U1", "U2", "U3", "U4", "U5"]
    out = {"alt_not_adjacent": 0, "alt_less_urgent_than_label": 0, "uncertain_by_level": Counter(), "uncertain_without_alt": 0, "secondary_specialists_populated": 0,
           "urgency_null_with_flag": 0, "families_with_specialist_concern": sorted(V.SPEC_CONCERN), "families_with_urgency_concern": sorted(V.URG_CONCERN)}
    for r in R:
        lb = r["labels"]
        if lb["uncertain"]:
            out["uncertain_by_level"][lb["urgency"]] += 1
            if not lb["alternative_urgency"]:
                out["uncertain_without_alt"] += 1
            else:
                d = order.index(lb["alternative_urgency"]) - order.index(lb["urgency"])
                out["alt_not_adjacent"] += abs(d) != 1
                out["alt_less_urgent_than_label"] += d > 0
        out["secondary_specialists_populated"] += bool(lb["secondary_specialists"])
        out["urgency_null_with_flag"] += lb["urgency"] is None and (lb["insufficient_information"] or lb["out_of_scope"])
    out["uncertain_by_level"] = dict(out["uncertain_by_level"])
    fam = defaultdict(set)
    for r in R:
        fam[r["concept_family"]].add((r["labels"]["urgency"], r["labels"]["uncertain"]))
    out["families_by_urgency_base"] = dict(Counter(min((u for u, _ in s if u), default="none") if len(s) == 1 else "multi(onset)" for s in fam.values()))
    return out


def wilson_halfwidth(p, n, z=1.96):
    d = 1 + z * z / n
    return round(z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d, 3)


def split_table(R):
    t = defaultdict(lambda: defaultdict(set))
    c = defaultdict(lambda: defaultdict(int))
    for r in R:
        sp = r["quality"]["split_group"]
        for key, val in (("urgency", ulabel(r)), ("specialist", slabel(r))):
            t[(key, val)][sp].add(r["concept_family"])
            c[(key, val)][sp] += 1
    return {f"{k[0]}:{k[1]}": {sp: {"families": len(v.get(sp, ())), "scenarios": c[k].get(sp, 0)} for sp in ("train", "dev", "test", "challenge")} for k, v in t.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    R = load(a.data)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    reviews = {r["scenario_id"]: review_scenario(r, v11=any("extra_variants" in x for x in R[:1])) for r in R}
    with open(out / "per_scenario_review.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["scenario_id", "concept_family", "split", "urgency", "specialist", "uncertain", "researcher_status", "linguistic_status", "concerns"])
        for r in R:
            rv = reviews[r["scenario_id"]]
            w.writerow([r["scenario_id"], r["concept_family"], r["quality"]["split_group"], ulabel(r), slabel(r), r["labels"]["uncertain"],
                        rv["status"], rv["linguistic_status"], " | ".join(rv["concerns"])])
    summary = {"n": len(R), "researcher_status": dict(Counter(v["status"] for v in reviews.values())),
               "linguistic_status": dict(Counter(v["linguistic_status"] for v in reviews.values())),
               "linguistic_flag_counts": dict(Counter(f.split(":")[0] if f.startswith("anchor") else f for v in reviews.values() for f in v["linguistic_flags"])),
               "anchor_flags_detail": dict(Counter(f for v in reviews.values() for f in v["linguistic_flags"] if f.startswith("anchor"))),
               "age_cues": dict(Counter(str(v["age_cue"]) for v in reviews.values()))}
    res = {"summary": summary, "shortcut_tokens": shortcut_audit(R), "structure": structure_audit(R), "templates": template_audit(R),
           "cue_classifiers_train_dev_leave_family_out": cue_classifiers(R), "split_table": split_table(R), "taxonomy_audit": taxonomy_audit(R),
           "wilson_halfwidth_at_p0.8_by_independent_n": {n: wilson_halfwidth(0.8, n) for n in (1, 2, 5, 10, 20, 30, 50, 100)}}
    json.dump(res, open(out / "gate4_analysis.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump({k: {"status": v["status"], "linguistic_flags": v["linguistic_flags"], "age_cue": v["age_cue"]} for k, v in reviews.items()},
              open(out / "per_scenario_review.json", "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    print(json.dumps(res["cue_classifiers_train_dev_leave_family_out"], indent=1))


if __name__ == "__main__":
    main()
