#!/usr/bin/env python
"""Selection-sensitivity of the cached portfolio (no new ranker, no retrieval).

Reads runs/generalization/portfolio_sens_k*.json (the sensitivity_candidates
evaluated at several BM25 k1 values) and asks: under a range of plausible
objective weightings and under leave-one-dataset-out, does the same
neighbourhood -- BM25 arm 0.2-0.4, PRF2* ~1, RM3 ~0.6-0.7, k1 ~1.8 -- keep
getting selected?

Usage: python -m scripts.generalization.portfolio_sensitivity
"""
from __future__ import annotations

import glob
import json
import re

DATASETS = ["trec-covid-local", "touche-v2", "fiqa", "scifact",
            "scidocs", "nfcorpus", "arguana", "quora"]
SHORT = {"trec-covid-local": "TREC", "touche-v2": "Touche", "fiqa": "FiQA",
         "scifact": "SciFact", "scidocs": "SCIDOCS", "nfcorpus": "NFCorpus",
         "arguana": "ArguAna", "quora": "Quora"}

# label -> {dataset: ndcg@10}, plus arm weights parsed from the config file
CFG = {}
ARMS = json.load(open("scripts/generalization/sensitivity_candidates.json"))
for f in sorted(glob.glob("runs/generalization/portfolio_sens_k*.json")):
    m = re.search(r"portfolio_sens_(k[\d.]+b?[\d.]*)\.json", f)
    ktag = m.group(1)
    d = json.load(open(f))
    pdd = d["per_dataset"]
    for lbl, arms in ARMS.items():
        full = f"{ktag}/{lbl}"
        CFG[full] = {
            "nd": {n: pdd[n]["cand"][lbl]["ndcg@10"] for n in DATASETS},
            "k1": float(re.match(r"k([\d.]+)", ktag).group(1)),
            "bm25": arms.get("bm25", 0.0), "prf2": arms.get("prf2p3", 0.0),
            "rm3": arms.get("rm3", 0.0),
        }
# BM25-per-dataset baseline (the k2.4 eval's bm25 row) for delta reporting
_bm = json.load(open("runs/generalization/portfolio_sens_k2.4.json"))["per_dataset"]
BM25 = {n: _bm[n]["bm25_ndcg"] for n in DATASETS}


def wproxy(cfg, w):
    tot = sum(w.values())
    return sum(w[n] * cfg["nd"][n] for n in w) / tot


def in_neighbourhood(cfg):
    return (1.5 <= cfg["k1"] <= 2.1 and 0.15 <= cfg["bm25"] <= 0.45
            and cfg["prf2"] >= 0.85 and 0.55 <= cfg["rm3"] <= 0.75)


def norm(w):
    s = sum(w.values())
    return {k: v / s for k, v in w.items()}


CURRENT = {"trec-covid-local": .20, "touche-v2": .20, "fiqa": .20, "scifact": .15,
           "scidocs": .10, "nfcorpus": .05, "arguana": .05, "quora": .05}


def scen_sparse():
    w = dict.fromkeys(DATASETS, .35 / 4)
    w.update({"trec-covid-local": .10, "touche-v2": .10, "fiqa": .25, "scifact": .20})
    return w


def scen_adhoc():
    w = dict.fromkeys(DATASETS, .30 / 4)
    w.update({"trec-covid-local": .15, "touche-v2": .30, "fiqa": .15, "scifact": .10})
    return w


SCENARIOS = {
    "current-proxy": CURRENT,
    "equal-domain": dict.fromkeys(DATASETS, 1 / 8),
    "sparse-heavy": scen_sparse(),
    "ad-hoc-heavy": scen_adhoc(),
    "no-Touche": norm({k: v for k, v in CURRENT.items() if k != "touche-v2"}),
    "no-TREC": norm({k: v for k, v in CURRENT.items() if k != "trec-covid-local"}),
    "no-feedback-trust (BM25-lean)": {**dict.fromkeys(DATASETS, .1),
                                      "fiqa": .25, "scifact": .2, "scidocs": .15},
}


def rank(w, pool=None):
    items = [(lbl, wproxy(c, w)) for lbl, c in CFG.items()
             if pool is None or lbl in pool]
    items.sort(key=lambda x: -x[1])
    return items


print("=" * 92)
print("SCENARIO SENSITIVITY  (winner among all", len(CFG), "cached configs)")
print("=" * 92)
print(f"{'scenario':30s} {'winning config':26s} {'wProxy':>7s}  nbhd?   runner-up")
for name, w in SCENARIOS.items():
    r = rank(w)
    top, sec = r[0], r[1]
    flag = "IN " if in_neighbourhood(CFG[top[0]]) else "OUT"
    print(f"{name:30s} {top[0]:26s} {top[1]:7.4f}  [{flag}]  {sec[0]} ({sec[1]:.4f})")

print()
print("  top-5 for each scenario:")
for name, w in SCENARIOS.items():
    r = rank(w)[:5]
    print(f"  {name:30s} " + " | ".join(f"{l.split('/')[0]}:{l.split('/')[1]}={s:.4f}" for l, s in r))

print()
print("=" * 92)
print("LEAVE-ONE-DATASET-OUT  (current-proxy weights, target dataset removed + renormalised)")
print("=" * 92)
print(f"{'held out':12s} {'winner (all configs)':30s} {'wProxy':>7s} nbhd   {'winner in plateau-only':26s}")
PLATEAU = [lbl for lbl, c in CFG.items() if in_neighbourhood(c)]
for hold in DATASETS:
    w = norm({k: v for k, v in CURRENT.items() if k != hold})
    r_all = rank(w)
    r_pl = rank(w, pool=PLATEAU)
    flag = "IN " if in_neighbourhood(CFG[r_all[0][0]]) else "OUT"
    print(f"{SHORT[hold]:12s} {r_all[0][0]:30s} {r_all[0][1]:7.4f} [{flag}]  {r_pl[0][0]:26s} ({r_pl[0][1]:.4f})")

print()
print("=" * 92)
print("PLATEAU vs CONTRAST — where does each land under current-proxy?")
print("=" * 92)
r = rank(CURRENT)
lut = {lbl: i + 1 for i, (lbl, _) in enumerate(r)}
for lbl, c in sorted(CFG.items(), key=lambda x: -wproxy(x[1], CURRENT)):
    tag = "plateau" if in_neighbourhood(c) else "       "
    print(f"  #{lut[lbl]:2d}  {lbl:30s} wProxy {wproxy(c, CURRENT):.4f}  {tag}  "
          f"(b{c['bm25']} p{c['prf2']} r{c['rm3']} k{c['k1']})")

print()
print("NEIGHBOURHOOD = k1 in [1.5,2.1], BM25 arm in [0.15,0.45], PRF2* >= 0.85, RM3 in [0.55,0.75]")
print(f"plateau members evaluated: {len(PLATEAU)}")
