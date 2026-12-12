# -*- coding: utf-8 -*-
"""Automated QA for MediTriageAI-HX. Usage: python scripts/validate_hx_dataset.py [--data PATH] [--no-embed]

Writes reports/dataset_rebuild/quality_results.json, DATASET_QUALITY_REPORT.md and data/meditriageai_hx/pilot_v1_qa_status.json.
Thresholds are fixed here in advance (not tuned on results). Diagnostics only use train/dev; the test and challenge splits
are never used for any fitting. Automated QA does NOT replace researcher or clinician review.
"""
import argparse
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "hx"))

NEAR_DUP_JACCARD = 0.85
TRANSLATION_MIN_COS = 0.50
SHORTCUT_PURITY = 0.90
SHORTCUT_MIN_COUNT = 8
LEVELS = ["U1", "U2", "U3", "U4", "U5"]
SPECIALISTS = ["GEN_MED", "CARDIO", "RESP", "NEURO", "GI", "GEN_SURG", "ORTHO", "ENT", "OPHTH", "DERM", "OBGYN", "PSYCH", "URO_NEPH"]
DEV = re.compile(r"[ऀ-ॿ]")


def shingles(t, k=3):
    t = re.sub(r"\s+", " ", t.lower())
    return {t[i:i + k] for i in range(max(1, len(t) - k + 1))}


def jacc(a, b):
    return len(a & b) / max(1, len(a | b))


def load(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def schema_check(recs):
    errs = []
    for r in recs:
        for k in ("scenario_id", "dataset_version", "synthetic", "variants", "scenario", "labels", "quality", "provenance"):
            if k not in r:
                errs.append((r.get("scenario_id"), f"missing {k}"))
        if r.get("synthetic") is not True:
            errs.append((r["scenario_id"], "synthetic flag not true"))
        for lang in ("english", "hindi", "romanized_hindi", "hinglish"):
            if not r["variants"].get(lang, {}).get("text"):
                errs.append((r["scenario_id"], f"empty {lang}"))
        lb = r["labels"]
        if lb["urgency"] not in (None, *LEVELS):
            errs.append((r["scenario_id"], "bad urgency"))
        if lb["primary_specialist"] not in (None, *SPECIALISTS):
            errs.append((r["scenario_id"], "bad specialist"))
        if lb["insufficient_information"] and lb["urgency"] is not None:
            errs.append((r["scenario_id"], "insufficient_information but urgency set"))
        if r["quality"]["clinician_review"] is not None:
            errs.append((r["scenario_id"], "clinician_review must be null (no clinician review occurred)"))
        if r["provenance"]["review_status"] == "clinician_reviewed":
            errs.append((r["scenario_id"], "clinician_reviewed status without clinician"))
    return errs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/meditriageai_hx/pilot_v1.jsonl"))
    ap.add_argument("--no-embed", action="store_true")
    ap.add_argument("--out-dir", default=None, help="write all outputs here instead of the default (original) locations")
    a = ap.parse_args()
    R = load(a.data)
    res = {"n_scenarios": len(R), "n_variant_texts": len(R) * 4}
    flags = defaultdict(list)  # scenario_id -> list of flags

    # 0 schema
    se = schema_check(R)
    res["schema_errors"] = len(se)
    for sid, m in se:
        flags[sid].append("schema:" + m)

    # 1 exact duplicates (per language across scenarios)
    ex = {}
    for lang in ("english", "hindi", "romanized_hindi", "hinglish"):
        c = Counter(r["variants"][lang]["text"] for r in R)
        d = {t: n for t, n in c.items() if n > 1}
        ex[lang] = {"duplicate_texts": len(d), "scenarios_involved": sum(d.values())}
        for r in R:
            if r["variants"][lang]["text"] in d:
                flags[r["scenario_id"]].append(f"exact_duplicate:{lang}")
    res["exact_duplicates"] = ex

    # 2 near duplicates (English variants), plus cross-split leakage of near-duplicates
    sh = [shingles(r["variants"]["english"]["text"]) for r in R]
    pairs, cross = [], 0
    for i in range(len(R)):
        for j in range(i + 1, len(R)):
            if R[i]["concept_family"] == R[j]["concept_family"]:
                continue  # same family is by design; checked separately below
            if jacc(sh[i], sh[j]) >= NEAR_DUP_JACCARD:
                pairs.append((R[i]["scenario_id"], R[j]["scenario_id"]))
                cross += R[i]["quality"]["split_group"] != R[j]["quality"]["split_group"]
    res["near_duplicate_pairs_across_families"] = len(pairs)
    res["near_duplicate_pairs_crossing_splits"] = cross
    fam_sim = []
    by_fam = defaultdict(list)
    for i, r in enumerate(R):
        by_fam[r["concept_family"]].append(i)
    for fam, idx in by_fam.items():
        for x in range(len(idx)):
            for y in range(x + 1, len(idx)):
                fam_sim.append(jacc(sh[idx[x]], sh[idx[y]]))
    res["within_family_mean_jaccard"] = round(sum(fam_sim) / max(1, len(fam_sim)), 3)
    res["within_family_pairs_ge_0.85"] = sum(s >= NEAR_DUP_JACCARD for s in fam_sim)
    # nearest-neighbour similarity per scenario (any family)
    for i, r in enumerate(R):
        best = max((jacc(sh[i], sh[j]) for j in range(len(R)) if j != i and R[j]["concept_family"] != r["concept_family"]), default=0)
        r["quality"]["duplicate_similarity"] = round(best, 3)
        if best >= NEAR_DUP_JACCARD:
            flags[r["scenario_id"]].append("near_duplicate")

    # 3 repeated templates
    cores = Counter(r["provenance"]["source_scenario"] for r in R)
    openers = Counter(re.split(r"[,.]", r["variants"]["english"]["text"])[0] for r in R)
    res["templates"] = {"unique_scenario_cores": len(cores), "concept_families": len(by_fam), "scenarios_per_core_max": max(cores.values()),
                        "top_english_first_clause": openers.most_common(3),
                        "note": "Pilot is compositional: ~2 authored phrasings per concept family; diversity is limited and must be disclosed"}

    # 4 language/script consistency
    lang_bad = 0
    for r in R:
        v = r["variants"]
        dev_share = {k: len(DEV.findall(v[k]["text"])) / max(1, len(re.findall(r"\w", v[k]["text"]))) for k in v}
        ok = dev_share["hindi"] > 0.6 and all(dev_share[k] < 0.01 for k in ("english", "romanized_hindi", "hinglish"))
        if not ok:
            lang_bad += 1
            flags[r["scenario_id"]].append("script_inconsistency")
    res["script_inconsistent_scenarios"] = lang_bad

    # 5 translation equivalence: structural + multilingual embedding cosine
    struct_bad = 0
    for r in R:
        v, sc = r["variants"], r["scenario"]
        digs = [set(re.findall(r"\d+", v[k]["text"])) for k in v]
        if len({frozenset(d) for d in digs}) > 1:
            struct_bad += 1
            flags[r["scenario_id"]].append("number_mismatch")
        marks = {"english": r"sudden", "hindi": "अचानक", "romanized_hindi": r"achanak|achanak", "hinglish": r"achanak"}
        has = [bool(re.search(marks[k], v[k]["normalized_spelling"], re.I)) for k in v]
        if sc.get("onset") == "sudden" and not all(has):
            struct_bad += 1
            flags[r["scenario_id"]].append("onset_marker_missing")
    res["structural_translation_mismatches"] = struct_bad
    if not a.no_embed:
        try:
            from sentence_transformers import SentenceTransformer
            m = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", device="cpu")
            import numpy as np
            E = {k: m.encode([r["variants"][k]["normalized_spelling"] for r in R], normalize_embeddings=True, batch_size=64) for k in
                 ("english", "hindi", "romanized_hindi", "hinglish")}
            tc = {}
            for k in ("hindi", "romanized_hindi", "hinglish"):
                cs = (E["english"] * E[k]).sum(1)
                tc[k] = {"mean_cos_to_english": round(float(cs.mean()), 3), "below_threshold": int((cs < TRANSLATION_MIN_COS).sum())}
                for r, c in zip(R, cs):
                    if c < TRANSLATION_MIN_COS and k == "hindi":  # proxy is only meaningful for Devanagari<->English
                        flags[r["scenario_id"]].append(f"low_translation_cos:{k}:{c:.2f}")
                    if k == "hinglish":
                        r["quality"]["translation_consistency"] = round(float(c), 3)
            tc["_caveat"] = ("paraphrase-multilingual-MiniLM-L12-v2 is a weak proxy: it is trained on Devanagari/English, not Romanized Hindi. "
                             "A pass is not proof of equivalence. Flags are emitted for Hindi only; Romanized/Hinglish cosines are informational and low by construction of the proxy.")
            res["translation_embedding_check"] = tc
        except Exception as e:  # report, do not hide
            res["translation_embedding_check"] = f"not run: {type(e).__name__}: {e}"
    else:
        res["translation_embedding_check"] = "skipped (--no-embed)"

    # 6 label consistency (re-derive from scenario) and contradictions
    from generate_pilot import assign_label
    import lexicon as L
    cmap = {c["id"]: c for c in L.CONCEPTS}
    label_bad = 0
    for r in R:
        fam = r["concept_family"]
        lb = r["labels"]
        if fam in cmap:
            lvl, unc, alt = assign_label(cmap[fam], r["scenario"]["onset"])
            if (lvl, unc, alt) != (lb["urgency"], lb["uncertain"], lb["alternative_urgency"]) or lb["primary_specialist"] != cmap[fam]["spec"]:
                label_bad += 1
                flags[r["scenario_id"]].append("label_not_reproducible")
        if lb["uncertain"] and not lb["alternative_urgency"]:
            label_bad += 1
            flags[r["scenario_id"]].append("uncertain_without_alternative")
        if r["scenario"]["missing_information"] and "onset" in r["scenario"]["missing_information"] and not lb["uncertain"]:
            label_bad += 1
            flags[r["scenario_id"]].append("missing_onset_but_not_uncertain")
        # contradiction heuristic: an urgency-cue concept must not carry a contradictory neutral clause
        txt = r["variants"]["english"]["text"].lower()
        if lb["urgency"] in ("U4", "U5") and re.search(r"cannot breathe|not breathing|unconscious", txt):
            flags[r["scenario_id"]].append("possible_contradiction")
    res["label_inconsistencies"] = label_bad
    ident = defaultdict(set)
    for r in R:
        ident[r["variants"]["english"]["normalized_spelling"]].add((r["labels"]["urgency"], r["labels"]["primary_specialist"]))
    res["identical_text_conflicting_labels"] = sum(len(v) > 1 for v in ident.values())

    # 7 class balance
    def dist(key):
        return dict(Counter(key(r) for r in R))
    res["balance"] = {
        "urgency": dist(lambda r: r["labels"]["urgency"] or ("INSUFFICIENT" if r["labels"]["insufficient_information"] else "OUT_OF_SCOPE")),
        "specialist": dist(lambda r: r["labels"]["primary_specialist"] or "none"),
        "split": dist(lambda r: r["quality"]["split_group"]),
        "uncertain_flag": dist(lambda r: r["labels"]["uncertain"]),
        "families": len(by_fam),
        "urgency_x_split": {s: dict(Counter((r["labels"]["urgency"] or "none") for r in R if r["quality"]["split_group"] == s)) for s in ("train", "dev", "test", "challenge")},
        "note": "Stratified by design; not real-world prevalence. Scenario counts per class are scenarios, not independent concepts (see families)."}

    # 8 cross-split leakage
    fam_splits = defaultdict(set)
    for r in R:
        fam_splits[r["concept_family"]].add(r["quality"]["split_group"])
    res["families_crossing_splits"] = sum(len(s) > 1 for s in fam_splits.values())
    texts = defaultdict(set)
    for r in R:
        for k in r["variants"]:
            texts[r["variants"][k]["text"]].add(r["quality"]["split_group"])
    res["identical_text_across_splits"] = sum(len(s) > 1 for s in texts.values())
    res["challenge_used_for_fitting"] = False

    # 9 unnatural language heuristics
    un = 0
    for r in R:
        for k, v in r["variants"].items():
            t = v["text"]
            if len(t) < 8 or len(t) > 400 or any(x == y for x, y in zip(t.lower().split(), t.lower().split()[1:])) or "  " in t:
                un += 1
                flags[r["scenario_id"]].append(f"unnatural_heuristic:{k}")
    res["unnatural_heuristic_flags"] = un

    # 10 shortcut diagnostics (train for fit, dev for eval; test/challenge untouched)
    toks = lambda r: set(re.findall(r"[a-z]+", r["variants"]["hinglish"]["normalized_spelling"].lower()))
    lab = lambda r: r["labels"]["urgency"] or ("INSUFFICIENT" if r["labels"]["insufficient_information"] else "OUT_OF_SCOPE")
    tr = [r for r in R if r["quality"]["split_group"] == "train"]
    dv = [r for r in R if r["quality"]["split_group"] == "dev"]
    tok_lab = defaultdict(Counter)
    for r in R:
        for t in toks(r):
            tok_lab[t][lab(r)] += 1
    sus = sorted(((t, c.most_common(1)[0][0], round(c.most_common(1)[0][1] / sum(c.values()), 2), sum(c.values()))
                  for t, c in tok_lab.items() if sum(c.values()) >= SHORTCUT_MIN_COUNT and c.most_common(1)[0][1] / sum(c.values()) >= SHORTCUT_PURITY),
                 key=lambda x: -x[3])[:20]
    res["shortcut_tokens_purity_ge_0.9"] = sus
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import accuracy_score, f1_score

        def fit_eval(textf, y):
            v = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
            X = v.fit_transform([textf(r) for r in tr])
            clf = LogisticRegression(max_iter=500, C=5.0, random_state=42).fit(X, [y(r) for r in tr])
            p = clf.predict(v.transform([textf(r) for r in dv]))
            yt = [y(r) for r in dv]
            maj = Counter(y(r) for r in tr).most_common(1)[0][0]
            return {"dev_accuracy": round(accuracy_score(yt, p), 3), "dev_macro_f1": round(f1_score(yt, p, average="macro", zero_division=0), 3),
                    "majority_dev_accuracy": round(sum(t == maj for t in yt) / len(yt), 3)}
        res["bow_diagnostic_hinglish_text"] = {
            "urgency": fit_eval(lambda r: r["variants"]["hinglish"]["text"], lab),
            "specialist": fit_eval(lambda r: r["variants"]["hinglish"]["text"], lambda r: r["labels"]["primary_specialist"] or "none"),
            "note": "Diagnostic of shortcut/learnability only (train->dev, unseen concept families). Not a model result; test/challenge not used."}
    except Exception as e:
        res["bow_diagnostic_hinglish_text"] = f"not run: {e}"
    lv = {l: i for i, l in enumerate(LEVELS)}
    xs = [len(r["variants"]["english"]["text"]) for r in R if r["labels"]["urgency"]]
    ys = [lv[r["labels"]["urgency"]] for r in R if r["labels"]["urgency"]]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    res["length_urgency_pearson"] = round(cov / math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys)), 3)

    # status
    hard = ("schema", "exact_duplicate", "script_inconsistency", "number_mismatch", "onset_marker_missing", "label_not_reproducible",
            "uncertain_without_alternative", "missing_onset_but_not_uncertain", "possible_contradiction", "near_duplicate")
    status = {}
    for r in R:
        f = flags.get(r["scenario_id"], [])
        status[r["scenario_id"]] = {"automated_qa": "failed" if any(x.startswith(hard) for x in f) else "passed", "flags": f,
                                    "duplicate_similarity": r["quality"]["duplicate_similarity"], "translation_consistency": r["quality"]["translation_consistency"]}
    res["automated_qa"] = dict(Counter(s["automated_qa"] for s in status.values()))
    res["flag_counts"] = dict(Counter(x.split(":")[0] for fs in flags.values() for x in fs))
    out = Path(a.out_dir) if a.out_dir else ROOT / "reports/dataset_rebuild"
    status_path = out / "qa_status.json" if a.out_dir else ROOT / "data/meditriageai_hx/pilot_v1_qa_status.json"
    status_path.parent.mkdir(parents=True, exist_ok=True)
    status_path.write_text(json.dumps(status, indent=1, ensure_ascii=False), encoding="utf-8")
    out.mkdir(parents=True, exist_ok=True)
    (out / "quality_results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    write_report(res, out / "DATASET_QUALITY_REPORT.md")
    print(json.dumps({k: res[k] for k in ("n_scenarios", "schema_errors", "automated_qa", "flag_counts", "label_inconsistencies", "families_crossing_splits",
                                          "near_duplicate_pairs_crossing_splits", "identical_text_across_splits")}, ensure_ascii=False))
    return 0


def write_report(res, path):
    b = res["balance"]
    L = ["# Dataset Quality Report (MediTriageAI-HX pilot v0.1)", "",
         "Generated by `scripts/validate_hx_dataset.py` (thresholds fixed in advance: near-duplicate Jaccard >= 0.85, translation cosine >= 0.50, shortcut purity >= 0.90 with >= 8 occurrences).",
         "**Automated QA is not clinical or researcher review. All data are synthetic and unreviewed by any clinician.**", "",
         f"- Scenarios: **{res['n_scenarios']}** ({res['n_variant_texts']} variant texts), concept families: **{b['families']}**",
         f"- Automated QA: {res['automated_qa']}; flag counts: {res['flag_counts']}", "",
         "## Class balance (stratified by design, not prevalence)", "", f"- Urgency/other: {b['urgency']}", f"- Specialist: {b['specialist']}",
         f"- Splits (scenarios): {b['split']}", f"- Urgency x split: {b['urgency_x_split']}", f"- Uncertain flag: {b['uncertain_flag']}", "",
         "## Checks", "",
         f"1. Schema errors: {res['schema_errors']}", f"2. Exact duplicate texts per language: {res['exact_duplicates']}",
         f"3. Near-duplicates (different families, Jaccard>=0.85): {res['near_duplicate_pairs_across_families']} pairs, crossing splits: {res['near_duplicate_pairs_crossing_splits']}; within-family mean Jaccard {res['within_family_mean_jaccard']} ({res['within_family_pairs_ge_0.85']} within-family pairs >= 0.85)",
         f"4. Templates: {res['templates']}", f"5. Script/language inconsistencies: {res['script_inconsistent_scenarios']}",
         f"6. Structural translation mismatches (numbers, onset marker): {res['structural_translation_mismatches']}", f"7. Embedding translation check: {res['translation_embedding_check']}",
         f"8. Label inconsistencies (rule re-derivation, uncertainty bookkeeping): {res['label_inconsistencies']}; identical text with conflicting labels: {res['identical_text_conflicting_labels']}",
         f"9. Leakage: families crossing splits {res['families_crossing_splits']}; identical texts across splits {res['identical_text_across_splits']}; challenge set used for fitting: {res['challenge_used_for_fitting']}",
         f"10. Unnatural-language heuristic flags: {res['unnatural_heuristic_flags']}",
         f"11. Shortcut tokens (purity>=0.9): {res['shortcut_tokens_purity_ge_0.9']}", f"12. Bag-of-words diagnostic (train->dev): {res['bow_diagnostic_hinglish_text']}",
         f"13. Length-urgency Pearson r: {res['length_urgency_pearson']}", "",
         "## Interpretation limits", "",
         "- Diversity is limited: scenarios are composed from ~2 authored phrasings per concept family; near-identical wording within a family is expected and is why splitting is by family, not by scenario.",
         "- Translation equivalence by construction (same spec rendered in four languages) plus an embedding proxy that is weak for Romanized Hindi; no native-speaker review has occurred.",
         "- Hindi/Hinglish text is AI-authored; naturalness is unverified.",
         "- A high bag-of-words dev score would signal lexical shortcuts or easy separability of authored phrasings; see item 12 and treat any downstream accuracy with caution."]
    path.write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
