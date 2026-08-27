#!/usr/bin/env python
"""
scripts/tune_prf.py — nested 5-fold CV ablation for pseudo-relevance
feedback (submission/cpp/custom_scorer.cpp's prf_score, idea 9 in
NEXT_RETRIEVAL_OPTIMIZATIONS.md), against the tuned BM25 baseline.
Same fold split (seed=42) as scripts/tune_bm25.py / tune_custom_scorer.py
/ tune_proximity.py so results are directly comparable.

PRF's own topic-drift risk (documented in prf_score's own header comment)
is exactly why this uses the same nested-CV discipline as everything
else, not a single dev-set grid search -- a hand-inspection of 4 queries
during development (see conversation/report) already showed PRF can
swing a single topic's nDCG@10 by +0.48 or -0.08 depending on whether the
feedback set for that specific query happens to be on-topic, so the
aggregate, cross-validated picture is the only way to know if it's a net
win.

Usage:
    python scripts/tune_prf.py
"""
import argparse
import itertools
import json
import os
import statistics
import sys
import time
from typing import Dict, List, Tuple

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from harness.metrics import average_precision, ndcg_at_k
from harness.trec_io import read_qrels, read_queries
from submission.indexer import InvertedIndex

ANALYZER = {"remove_stopwords": True, "stem": True}
BASE_K1, BASE_B = 2.4, 0.6
N_FOLDS = 5
SEED = 42


# First pass used [5,10,15,20]x[5,10,15,20]x[0.25,0.5,0.75,1.0] and every
# dimension's winner landed at a grid edge (fb=exp=20, weight=0.25).
# A manual boundary check (same discipline as the k1 sweep in
# scripts/tune_bm25.py) found the true peak much further out --
# nDCG@10 kept climbing to ~0.72 around fb=exp=50, weight=0.15-0.20 before
# flattening/declining -- so this grid is centered there instead.
FEEDBACK_DOCS_GRID = [20, 30, 40, 50, 60]
EXPANSION_TERMS_GRID = [10, 20, 30, 40, 50]
EXPANSION_WEIGHT_GRID = [0.10, 0.15, 0.20, 0.25, 0.30]


def make_folds(qids: List[str], n_folds: int, seed: int) -> List[List[str]]:
    import random
    qids = sorted(qids)
    random.Random(seed).shuffle(qids)
    folds: List[List[str]] = [[] for _ in range(n_folds)]
    for i, qid in enumerate(qids):
        folds[i % n_folds].append(qid)
    return folds


def per_topic_scores(run, qrels):
    out = {}
    for qid, ranked in run.items():
        if qid not in qrels:
            continue
        ranked_ids = [doc_id for doc_id, _score in ranked]
        out[qid] = {"ndcg10": ndcg_at_k(ranked_ids, qrels[qid], k=10), "map10": average_precision(ranked_ids[:10], qrels[qid])}
    return out


def mean_ndcg(per_topic, qids):
    vals = [per_topic[q]["ndcg10"] for q in qids if q in per_topic]
    return statistics.mean(vals) if vals else 0.0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", default="data/full/corpus.jsonl")
    parser.add_argument("--queries", default="data/full/queries_dev.tsv")
    parser.add_argument("--qrels", default="data/full/qrels_dev.txt")
    parser.add_argument("--out", default="runs/prf_ablation.json")
    args = parser.parse_args()

    queries = read_queries(args.queries)
    qrels = read_qrels(args.qrels)
    qids = [qid for qid, _ in queries]
    folds = make_folds(qids, N_FOLDS, SEED)
    print(f"{len(qids)} topics -> {N_FOLDS} folds (seed={SEED}, matches earlier ablations)")

    t0 = time.perf_counter()
    index = InvertedIndex()
    index.build_from_path(args.corpus, **ANALYZER)
    cpp = index._cpp
    print(f"built in {time.perf_counter() - t0:.1f}s")

    baseline_run = {qid: cpp.bm25_score(text, 10, BASE_K1, BASE_B) for qid, text in queries}
    baseline_per_topic = per_topic_scores(baseline_run, qrels)
    baseline_ndcg = mean_ndcg(baseline_per_topic, qids)
    print(f"baseline (plain BM25): full-dev nDCG@10={baseline_ndcg:.4f}")

    grid = list(itertools.product(FEEDBACK_DOCS_GRID, EXPANSION_TERMS_GRID, EXPANSION_WEIGHT_GRID))
    print(f"sweeping {len(grid)} PRF configs x {len(queries)} queries...")

    t0 = time.perf_counter()
    per_topic: Dict[Tuple, Dict[str, Dict[str, float]]] = {}
    candidates: List[Tuple[int, int, float]] = []
    for fb, exp, w in grid:
        run = {qid: cpp.prf_score(text, 10, BASE_K1, BASE_B, fb, exp, w) for qid, text in queries}
        key = (fb, exp, w)
        per_topic[key] = per_topic_scores(run, qrels)
        candidates.append(key)
    print(f"swept in {time.perf_counter() - t0:.1f}s")

    print("\n" + "=" * 78)
    print("NESTED CROSS-VALIDATION")
    print("=" * 78)
    outer_results = []
    for held_out in folds:
        train_qids = [q for f in folds if f is not held_out for q in f]
        best_key = max(candidates, key=lambda k: mean_ndcg(per_topic[k], train_qids))
        held = mean_ndcg(per_topic[best_key], held_out)
        outer_results.append({"selected": best_key, "heldout_ndcg10": held})
        print(f"  fold: selected feedback_docs={best_key[0]:2d} expansion_terms={best_key[1]:2d} "
              f"weight={best_key[2]:.2f}  held-out nDCG@10={held:.4f}")

    heldout_scores = [r["heldout_ndcg10"] for r in outer_results]
    cv_mean = statistics.mean(heldout_scores)
    cv_std = statistics.pstdev(heldout_scores)
    print(f"\nheld-out nDCG@10: mean={cv_mean:.4f}  std={cv_std:.4f}  "
          f"min={min(heldout_scores):.4f}  max={max(heldout_scores):.4f}")

    ranked = sorted(candidates, key=lambda k: mean_ndcg(per_topic[k], qids), reverse=True)
    print("\nTop 10 by full-dev nDCG@10:")
    for key in ranked[:10]:
        nd = mean_ndcg(per_topic[key], qids)
        mp = statistics.mean([per_topic[key][q]["map10"] for q in qids if q in per_topic[key]])
        print(f"  feedback_docs={key[0]:2d} expansion_terms={key[1]:2d} weight={key[2]:.2f}  "
              f"nDCG@10={nd:.4f}  MAP@10={mp:.4f}")

    best = ranked[0]
    best_ndcg = mean_ndcg(per_topic[best], qids)
    delta = best_ndcg - baseline_ndcg
    print(f"\nbaseline (plain BM25):        nDCG@10={baseline_ndcg:.4f}")
    print(f"best PRF config:              feedback_docs={best[0]} expansion_terms={best[1]} weight={best[2]}  "
          f"nDCG@10={best_ndcg:.4f}  (delta={delta:+.4f})")
    verdict = "IMPROVES" if delta > cv_std else ("worse" if delta < -cv_std else "no clear effect")
    print(f"verdict: {verdict}  (delta vs CV fold-to-fold std={cv_std:.4f})")

    # Per-topic win/loss breakdown at the best config, vs. baseline -- how
    # many topics does PRF help/hurt/leave unchanged, and by how much at
    # the extremes (the topic-drift risk should show up here directly).
    deltas = [(per_topic[best][q]["ndcg10"] - baseline_per_topic[q]["ndcg10"], q) for q in qids if q in per_topic[best]]
    deltas.sort()
    n_worse = sum(1 for d, _ in deltas if d < -1e-9)
    n_same = sum(1 for d, _ in deltas if abs(d) <= 1e-9)
    n_better = sum(1 for d, _ in deltas if d > 1e-9)
    print(f"\nper-topic at best config: {n_better} improved, {n_same} unchanged, {n_worse} hurt (of {len(deltas)})")
    print(f"  worst topic-level regression: {deltas[0]}")
    print(f"  best topic-level improvement: {deltas[-1]}")

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({
            "seed": SEED, "folds": folds, "baseline_ndcg10": baseline_ndcg,
            "nested_cv": outer_results, "cv_heldout_mean": cv_mean, "cv_heldout_std": cv_std,
            "best": {"feedback_docs": best[0], "expansion_terms": best[1], "expansion_weight": best[2], "ndcg10": best_ndcg},
            "verdict": verdict,
            "per_topic_deltas_at_best": [{"qid": q, "delta": d} for d, q in deltas],
            "all_candidates": [
                {"feedback_docs": k[0], "expansion_terms": k[1], "expansion_weight": k[2], "ndcg10": mean_ndcg(per_topic[k], qids)}
                for k in candidates
            ],
        }, f, indent=2)
    print(f"\nFull results written to {args.out}")


if __name__ == "__main__":
    main()
