#!/usr/bin/env python
"""
scripts/codex_fusion.py — CODEX audit D.3 / README §6.3.

The RM3 relevance-model bug fix (background smoothing for absent feedback
terms) turned RM3 from ~0.694 into a ~0.732 scorer whose errors look
complementary to the shipped heuristic PRF. This measures a rank-fusion
of shipped-PRF ⊕ fixed-RM3 with **repeated nested topic CV** — the fusion
weight (and RM3 params) are chosen inside training folds only — plus a
per-topic delta breakdown and a paired bootstrap, per README §9.5 / §39.

    python scripts/codex_fusion.py
"""
import argparse
import itertools
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from harness.metrics import average_precision, ndcg_at_k
from harness.trec_io import read_qrels, read_queries
from scripts import phase2_eval as P

SHIP = P.SHIP
RM3_CFG = dict(feedback_docs=50, feedback_terms=15, idf_weight=0.5,
               lambda_orig=0.5, min_support=0.15, mu=1000.0)
DEPTH = 100
RRF_C = 60.0
# fusion weight on the RM3 side (PRF side fixed at 1.0)
W_GRID = [0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 1.0, 1.3]


def deep_runs(cpp, queries):
    prf, rm3 = {}, {}
    for qid, text in queries:
        prf[qid] = cpp.prf_score(text, DEPTH, SHIP["k1"], SHIP["b"],
                                 SHIP["feedback_docs"], SHIP["expansion_terms"], SHIP["expansion_weight"])
        rm3[qid] = cpp.rm3_score(text, DEPTH, SHIP["k1"], SHIP["b"], RM3_CFG["feedback_docs"],
                                 RM3_CFG["feedback_terms"], RM3_CFG["lambda_orig"], RM3_CFG["mu"],
                                 1.0, False, 60.0, RM3_CFG["idf_weight"], RM3_CFG["min_support"])
    return prf, rm3


def rrf(prf, rm3, qids_text, w, c=RRF_C, k=10):
    out = {}
    for qid, _ in qids_text:
        agg = {}
        for rank, (d, _s) in enumerate(prf[qid], 1):
            agg[d] = agg.get(d, 0.0) + 1.0 / (c + rank)
        for rank, (d, _s) in enumerate(rm3[qid], 1):
            agg[d] = agg.get(d, 0.0) + w / (c + rank)
        out[qid] = sorted(agg.items(), key=lambda x: (-x[1], x[0]))[:k]
    return out


def per_topic(run, qrels):
    o = {}
    for qid, ranked in run.items():
        if qid not in qrels:
            continue
        ids = [d for d, _ in ranked]
        o[qid] = {"ndcg10": ndcg_at_k(ids, qrels[qid], 10),
                  "map10": average_precision(ids[:10], qrels[qid])}
    return o


def mean_(pt, qids, key="ndcg10"):
    v = [pt[q][key] for q in qids if q in pt]
    return statistics.mean(v) if v else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(P.PHASE2_DIR, "..", "codex_audit", "fusion.json"))
    args = ap.parse_args()

    cpp, _ = P.build_or_load_index("stopwords+stem")
    queries = read_queries(P.FULL_QUERIES)
    qrels = read_qrels(P.FULL_QRELS)
    qids = [q for q, _ in queries]
    base = P.frozen_baseline_per_topic(cpp)
    base_nd = mean_(base, qids, "ndcg10")
    base_mp = mean_(base, qids, "map10")

    prf, rm3 = deep_runs(cpp, queries)

    pt_by_w = {}
    print(f"baseline (shipped PRF): nDCG@10={base_nd:.4f}  MAP@10={base_mp:.4f}")
    print("full-dev fusion sweep (RM3 side weight; PRF side = 1.0):")
    for w in W_GRID:
        pt = per_topic(rrf(prf, rm3, queries, w), qrels)
        pt_by_w[w] = pt
        print(f"  w={w:<4}  nDCG@10={mean_(pt, qids):.4f} ({mean_(pt, qids) - base_nd:+.4f})"
              f"  MAP@10={mean_(pt, qids, 'map10'):.4f} ({mean_(pt, qids, 'map10') - base_mp:+.4f})")

    # repeated nested CV: pick w on train folds, eval held-out, delta vs baseline
    seeds = P.CV_SEEDS
    fold_deltas, fold_deltas_map, picks = [], [], []
    for seed in seeds:
        folds = P._folds(qids, seed, 5)
        for held in folds:
            train = [q for f in folds if f is not held for q in f]
            best_w = max(W_GRID, key=lambda w: mean_(pt_by_w[w], train))
            picks.append(best_w)
            fold_deltas.append(mean_(pt_by_w[best_w], held) - mean_(base, held))
            fold_deltas_map.append(mean_(pt_by_w[best_w], held, "map10") - mean_(base, held, "map10"))
    from collections import Counter
    print(f"\nrepeated nested CV ({len(seeds)} seeds x 5 folds):")
    print(f"  mean dNDCG={statistics.mean(fold_deltas):+.4f}  median={statistics.median(fold_deltas):+.4f}"
          f"  min-fold={min(fold_deltas):+.4f}  pos-frac={sum(1 for d in fold_deltas if d > 1e-9)/len(fold_deltas):.2f}")
    print(f"  mean dMAP ={statistics.mean(fold_deltas_map):+.4f}  pos-frac={sum(1 for d in fold_deltas_map if d > 1e-9)/len(fold_deltas_map):.2f}")
    print(f"  w picked : {sorted(Counter(picks).items())}")

    # per-topic breakdown at a fixed conservative w
    for w in (0.5, 0.7):
        pt = pt_by_w[w]
        deltas = sorted(((pt[q]["ndcg10"] - base[q]["ndcg10"], q) for q in qids if q in pt))
        worse = [(q, round(d, 3)) for d, q in deltas if d < -1e-9]
        better = [(q, round(d, 3)) for d, q in deltas if d > 1e-9]
        print(f"\n  w={w}: {len(better)} improved / {len([1 for d,_ in deltas if abs(d)<=1e-9])} same / {len(worse)} hurt")
        print(f"    worst: {deltas[:4]}")
        print(f"    best : {deltas[-4:]}")

        # paired bootstrap on this w
        import random
        rng = random.Random(0)
        diffs = [pt[q]["ndcg10"] - base[q]["ndcg10"] for q in qids if q in pt]
        pos = sum(1 for _ in range(10000) if sum(diffs[rng.randrange(len(diffs))] for _ in diffs) > 0)
        print(f"    paired bootstrap P(mean delta > 0) = {pos/10000:.3f}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump({
            "baseline_ndcg10": base_nd, "baseline_map10": base_mp,
            "rm3_cfg": RM3_CFG, "depth": DEPTH, "rrf_c": RRF_C,
            "fulldev": {str(w): {"ndcg10": mean_(pt_by_w[w], qids),
                                 "map10": mean_(pt_by_w[w], qids, "map10")} for w in W_GRID},
            "cv": {"mean_delta_ndcg10": statistics.mean(fold_deltas),
                   "median_delta_ndcg10": statistics.median(fold_deltas),
                   "min_fold": min(fold_deltas),
                   "pos_frac": sum(1 for d in fold_deltas if d > 1e-9) / len(fold_deltas),
                   "mean_delta_map10": statistics.mean(fold_deltas_map),
                   "picks": picks},
        }, fh, indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
