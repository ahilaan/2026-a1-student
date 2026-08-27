#!/usr/bin/env python
"""
scripts/tune_proximity.py — measures whether the proximity bonus
(submission/cpp/custom_scorer.cpp's proximity_score, idea 5 in
NEXT_RETRIEVAL_OPTIMIZATIONS.md) is worth its systems cost: nDCG@10/
MAP@10 gain via the same nested 5-fold CV used for BM25 tuning and the
ideas-2-4 ablation, AND the index-size and query-latency cost of the
positional data it requires -- unlike ideas 2-4, this one changes what
the index stores, not just how existing statistics are scored.

Usage:
    python scripts/tune_proximity.py
"""
import argparse
import itertools
import json
import os
import statistics
import sys
import tempfile
import time
from typing import Dict, List, Tuple

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from harness.metrics import average_precision, ndcg_at_k
from harness.trec_io import read_qrels, read_queries
from submission import custom_scorer
from submission.indexer import InvertedIndex

ANALYZER = {"remove_stopwords": True, "stem": True}
BASE_K1, BASE_B = 2.4, 0.6
N_FOLDS = 5
SEED = 42

LAMBDA_GRID = [0.0, 1.0, 2.0, 4.0, 8.0, 16.0]
MODES = ["smooth", "discrete"]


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


def dir_size_bytes(path):
    total = 0
    for dirpath, _dirnames, filenames in os.walk(path):
        for fn in filenames:
            total += os.path.getsize(os.path.join(dirpath, fn))
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default="data/full/corpus.jsonl")
    parser.add_argument("--queries", default="data/full/queries_dev.tsv")
    parser.add_argument("--qrels", default="data/full/qrels_dev.txt")
    parser.add_argument("--out", default="runs/proximity_ablation.json")
    args = parser.parse_args()

    queries = read_queries(args.queries)
    qrels = read_qrels(args.qrels)
    qids = [qid for qid, _ in queries]
    folds = make_folds(qids, N_FOLDS, SEED)
    print(f"{len(qids)} topics -> {N_FOLDS} folds (seed={SEED}, matches tune_bm25.py / tune_custom_scorer.py)")

    # ---- Build once with positions captured; measure the index-size ----
    # ---- cost by saving the SAME index with/without positions.bin. -----
    t0 = time.perf_counter()
    index = InvertedIndex()
    index.build_from_path(args.corpus, capture_positions=True, **ANALYZER)
    print(f"built (with position capture) in {time.perf_counter() - t0:.1f}s")

    dir_no_pos = tempfile.mkdtemp(prefix="prox_nopos_")
    dir_with_pos = tempfile.mkdtemp(prefix="prox_withpos_")
    index.save(dir_no_pos, with_positions=False)
    index.save(dir_with_pos, with_positions=True)
    size_no_pos = dir_size_bytes(dir_no_pos)
    size_with_pos = dir_size_bytes(dir_with_pos)
    print(f"index size WITHOUT positions: {size_no_pos / 1e6:.1f}MB")
    print(f"index size WITH positions:    {size_with_pos / 1e6:.1f}MB  "
          f"(+{(size_with_pos - size_no_pos) / 1e6:.1f}MB, "
          f"{(size_with_pos / size_no_pos - 1) * 100:.1f}% larger)")

    index = InvertedIndex.load(dir_with_pos)
    custom_scorer.build(index)
    print(f"has_positions after reload: {index.has_positions()}")

    # ---- Query latency: plain BM25 vs proximity_score, same queries ----
    N_LATENCY_REPEATS = 3
    t0 = time.perf_counter()
    for _ in range(N_LATENCY_REPEATS):
        for qid, text in queries:
            index._cpp.bm25_score(text, 10, BASE_K1, BASE_B)
    bm25_latency_ms = (time.perf_counter() - t0) / (N_LATENCY_REPEATS * len(queries)) * 1000

    t0 = time.perf_counter()
    for _ in range(N_LATENCY_REPEATS):
        for qid, text in queries:
            custom_scorer.proximity_score(text, 10, BASE_K1, BASE_B, 4.0, "smooth")
    prox_latency_ms = (time.perf_counter() - t0) / (N_LATENCY_REPEATS * len(queries)) * 1000
    print(f"mean query latency: plain BM25={bm25_latency_ms:.3f}ms  proximity={prox_latency_ms:.3f}ms  "
          f"({prox_latency_ms / bm25_latency_ms:.1f}x)")

    # ---- Quality: nested CV over (mode, lambda), same shape as before --
    per_topic: Dict[Tuple, Dict[str, Dict[str, float]]] = {}
    candidates: List[Tuple[str, float]] = []
    for mode, lam in itertools.product(MODES, LAMBDA_GRID):
        run: Dict[str, List[Tuple[str, float]]] = {}
        for qid, text in queries:
            run[qid] = custom_scorer.proximity_score(text, 10, BASE_K1, BASE_B, lam, mode)
        key = (mode, lam)
        per_topic[key] = per_topic_scores(run, qrels)
        candidates.append(key)

    baseline_ndcg = mean_ndcg(per_topic[("smooth", 0.0)], qids)  # lambda=0 == plain BM25 in both modes

    print("\n" + "=" * 78)
    print("NESTED CROSS-VALIDATION")
    print("=" * 78)
    outer_heldout = []
    for held_out in folds:
        train_qids = [q for f in folds if f is not held_out for q in f]
        best_key = max(candidates, key=lambda k: mean_ndcg(per_topic[k], train_qids))
        outer_heldout.append(mean_ndcg(per_topic[best_key], held_out))
        print(f"  fold: selected mode={best_key[0]:9s} lambda={best_key[1]:.1f}  "
              f"held-out nDCG@10={outer_heldout[-1]:.4f}")

    cv_mean = statistics.mean(outer_heldout)
    cv_std = statistics.pstdev(outer_heldout)

    ranked = sorted(candidates, key=lambda k: mean_ndcg(per_topic[k], qids), reverse=True)
    print("\nTop candidates by full-dev nDCG@10:")
    for key in ranked[:6]:
        print(f"  mode={key[0]:9s} lambda={key[1]:.1f}  nDCG@10={mean_ndcg(per_topic[key], qids):.4f}")

    best = ranked[0]
    best_ndcg = mean_ndcg(per_topic[best], qids)
    delta = best_ndcg - baseline_ndcg
    print(f"\nbaseline (plain BM25, lambda=0): nDCG@10={baseline_ndcg:.4f}")
    print(f"best proximity config:           mode={best[0]} lambda={best[1]}  nDCG@10={best_ndcg:.4f}  "
          f"(delta={delta:+.4f})")
    print(f"CV held-out mean={cv_mean:.4f}  std={cv_std:.4f}")
    verdict = "IMPROVES" if delta > cv_std else ("worse" if delta < -cv_std else "no clear effect")
    print(f"verdict: {verdict}  (delta vs CV fold-to-fold std)")
    print(f"cost: +{(size_with_pos - size_no_pos) / 1e6:.1f}MB index size, "
          f"{prox_latency_ms / bm25_latency_ms:.1f}x query latency")

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({
            "seed": SEED, "folds": folds,
            "index_size_no_positions_bytes": size_no_pos, "index_size_with_positions_bytes": size_with_pos,
            "bm25_latency_ms": bm25_latency_ms, "proximity_latency_ms": prox_latency_ms,
            "baseline_ndcg10": baseline_ndcg, "best": {"mode": best[0], "lambda": best[1], "ndcg10": best_ndcg},
            "cv_heldout_mean": cv_mean, "cv_heldout_std": cv_std, "verdict": verdict,
            "all_candidates": [{"mode": k[0], "lambda": k[1], "ndcg10": mean_ndcg(per_topic[k], qids)} for k in candidates],
        }, f, indent=2)
    print(f"\nFull results written to {args.out}")


if __name__ == "__main__":
    main()
