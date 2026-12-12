# -*- coding: utf-8 -*-
"""Evaluate the dev-selected XLM-R-base checkpoint. Run ONCE for S2 eval after selection (refuses to overwrite eval outputs).
Also recomputes the fixed TF-IDF word baseline (train on S2 train, no tuning) on the SAME records for a paired comparison.
Partitions are exposed; this is an exploratory diagnostic, not a sealed test."""
import json, random, sys
from pathlib import Path
import numpy as np, torch, transformers
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/hx"))
from exp_baselines_s2 import load, URG, metrics, under_triage, cluster_boot, fit_predict  # noqa
OUT = ROOT / "results/xlmr_base_hx_urgency"
cfg = json.load(open(OUT / "config.json")); L = {l: i for i, l in enumerate(URG)}
tok = transformers.AutoTokenizer.from_pretrained(cfg["model"])
model = transformers.AutoModelForSequenceClassification.from_pretrained(cfg["model"], num_labels=len(URG))
model.load_state_dict(torch.load(OUT / "best_checkpoint.pt", map_location="cpu")); model.eval(); torch.set_num_threads(12)
docs = load(); tr = [d for d in docs if d["part"] == "train"]
def xlmr_pred(ds):
    X = tok([d["text"] for d in ds], truncation=True, max_length=cfg["maxlen"])["input_ids"]
    order = sorted(range(len(X)), key=lambda i: len(X[i])); r = [None] * len(X)
    with torch.no_grad():
        for s in range(0, len(X), 64):
            ii = order[s:s + 64]; m = max(len(X[i]) for i in ii)
            ids = torch.tensor([X[i] + [tok.pad_token_id] * (m - len(X[i])) for i in ii]); am = torch.tensor([[1] * len(X[i]) + [0] * (m - len(X[i])) for i in ii])
            for i, p in zip(ii, model(input_ids=ids, attention_mask=am).logits.argmax(-1).tolist()): r[i] = URG[p]
    return r
def report(part):
    te = [d for d in docs if d["part"] == part]; y = [d["urg"] for d in te]; res = {}
    pt, _ = fit_predict("tfidf_word", "urg", tr, te)
    for name, p in (("xlmr_base_finetuned", xlmr_pred(te)), ("tfidf_word", pt)):
        m = metrics(y, p, URG); m["macro_f1_ci95_family_bootstrap"] = cluster_boot([d["fam"] for d in te], y, p, URG, random.Random(cfg["seed"]))
        m["under_triage"] = under_triage(y, p)
        keep = [i for i, v in enumerate(y) if v in URG[:5]]
        m["U1_U5_only_rows_macro_f1"] = metrics([y[i] for i in keep], [p[i] for i in keep], URG[:5])["macro_f1_present_classes"]
        m["by_language"] = {lg: {"n": sum(d["lang"] == lg for d in te), "macro_f1_present": metrics([y[i] for i, d in enumerate(te) if d["lang"] == lg], [p[i] for i, d in enumerate(te) if d["lang"] == lg], URG)["macro_f1_present_classes"]} for lg in ["english", "hindi", "romanized_hindi", "hinglish"]}
        res[name] = m
        np.save if False else None
        json.dump([dict(sid=d["sid"], fam=d["fam"], lang=d["lang"], kind=d["kind"], true=y[i], pred=p[i]) for i, d in enumerate(te)], open(OUT / f"predictions_{part}_{name}.json", "w"))
    return res
part = sys.argv[1]; assert part in ("dev", "eval")
target = OUT / f"metrics_{part}.json"
if target.exists(): sys.exit(f"{target} exists; refusing to re-evaluate (one-shot protocol)")
json.dump(report(part), open(target, "w"), indent=1); print("wrote", target)
