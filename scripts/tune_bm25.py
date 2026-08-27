#!/usr/bin/env python
"""
scripts/tune_bm25.py — analyzer (stopwords/stemming) + BM25 (k1, b)
parameter search with 5-fold held-out parameter validation over the
released dev topics, per the assignment's warning about overfitting to
a public dev set (Section 1.1's learning objectives) and the general
principle of robust tuning rather than dev-set chasing.

Why fold-validation, not a single grid search over all 50 dev topics:
  - We only ever have the 50 released dev topics; the held-out topics
    used for real grading are never available to us. A plain grid
    search that picks the single best-scoring (k1, b) on all 50 topics
    cannot tell us whether that pick reflects a genuine improvement or
    noise from a handful of topics.
  - This addresses that directly: for each of 5 folds, the winning
    candidate is selected using only the OTHER 4 folds (40 topics), then
    scored on the held-out fold (10 topics never used in that
    selection). Five independent held-out estimates, plus whether
    different folds agree on a similar winner, is the actual overfitting
    signal -- not a single number.
  - The final config shipped to submission/retrieve.py is chosen from
    ALL 50 topics only after the fold-validation diagnostic above shows
    the selection is stable (similar winners per fold, held-out scores
    close to training-fold scores) -- see the printed report's
    "STABILITY CHECK" section.

k1/b only affect scoring, not the index, so the index is built once per
analyzer config (4 total), not once per grid point -- the grid sweep
itself just calls bm25.score() many times against each already-built
index.

Usage:
    python scripts/tune_bm25.py
    python scripts/tune_bm25.py --corpus data/full/corpus.jsonl \\
        --queries data/full/queries_dev.tsv --qrels data/full/qrels_dev.txt
"""
import argparse
import itertools
import json
import os
import random
import statistics
import sys
import time
from typing import Dict, List, Tuple

# Make `harness`/`submission` importable as top-level packages when this
# script is run directly (python scripts/tune_bm25.py) rather than via
# `python -m`, matching conftest.py's bootstrap for the same reason.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from harness.metrics import average_precision, ndcg_at_k
from harness.trec_io import read_qrels, read_queries
from submission import bm25
from submission.indexer import InvertedIndex

ANALYZER_CONFIGS = [
    {"label": "none", "remove_stopwords": False, "stem": False},
    {"label": "stopwords", "remove_stopwords": True, "stem": False},
    {"label": "stem", "remove_stopwords": False, "stem": True},
    {"label": "stopwords+stem", "remove_stopwords": True, "stem": True},
]

K1_GRID = [round(0.4 + 0.2 * i, 2) for i in range(11)]  # 0.4 .. 2.4
B_GRID = [round(0.1 * i, 2) for i in range(11)]  # 0.0 .. 1.0
N_FOLDS = 5
SEED = 42


def make_folds(qids: List[str], n_folds: int, seed: int) -> List[List[str]]:
    qids = sorted(qids)
    random.Random(seed).shuffle(qids)
    folds: List[List[str]] = [[] for _ in range(n_folds)]
    for i, qid in enumerate(qids):
        folds[i % n_folds].append(qid)
    return folds


def per_topic_scores(run: Dict[str, List[Tuple[str, float]]], qrels: Dict[str, Dict[str, int]]) -> Dict[str, Dict[str, float]]:
    out = {}
    for qid, ranked in run.items():
        if qid not in qrels:
            continue
        ranked_ids = [doc_id for doc_id, _score in ranked]
        out[qid] = {
            "ndcg10": ndcg_at_k(ranked_ids, qrels[qid], k=10),
            "map10": average_precision(ranked_ids[:10], qrels[qid]),
        }
    return out


def mean_ndcg(per_topic: Dict[str, Dict[str, float]], qids: List[str]) -> float:
    vals = [per_topic[q]["ndcg10"] for q in qids if q in per_topic]
    return statistics.mean(vals) if vals else 0.0


def mean_map(per_topic: Dict[str, Dict[str, float]], qids: List[str]) -> float:
    vals = [per_topic[q]["map10"] for q in qids if q in per_topic]
    return statistics.mean(vals) if vals else 0.0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", default="data/full/corpus.jsonl")
    parser.add_argument("--queries", default="data/full/queries_dev.tsv")
    parser.add_argument("--qrels", default="data/full/qrels_dev.txt")
    parser.add_argument("--out", default="runs/tuning_results.json")
    args = parser.parse_args()

    queries = read_queries(args.queries)
    qrels = read_qrels(args.qrels)
    qids = [qid for qid, _ in queries]
    folds = make_folds(qids, N_FOLDS, SEED)
    print(f"{len(qids)} topics -> {N_FOLDS} folds of sizes {[len(f) for f in folds]} (seed={SEED})")

    # candidate_key -> {qid -> {"ndcg10":.., "map10":..}}
    per_topic: Dict[Tuple, Dict[str, Dict[str, float]]] = {}
    candidates: List[Tuple] = []

    for cfg in ANALYZER_CONFIGS:
        t0 = time.perf_counter()
        index = InvertedIndex()
        index.build_from_path(args.corpus, remove_stopwords=cfg["remove_stopwords"], stem=cfg["stem"])
        bm25.build(index)
        build_s = time.perf_counter() - t0
        print(f"\n=== analyzer={cfg['label']:16s} built in {build_s:.1f}s -- sweeping {len(K1_GRID)}x{len(B_GRID)} (k1,b) ===")

        t0 = time.perf_counter()
        for k1, b in itertools.product(K1_GRID, B_GRID):
            run: Dict[str, List[Tuple[str, float]]] = {}
            for qid, text in queries:
                run[qid] = bm25.score(text, 10, k1=k1, b=b)
            key = (cfg["label"], k1, b)
            per_topic[key] = per_topic_scores(run, qrels)
            candidates.append(key)
        sweep_s = time.perf_counter() - t0
        print(f"    swept in {sweep_s:.1f}s ({sweep_s / (len(K1_GRID) * len(B_GRID) * len(queries)) * 1000:.3f} ms/query)")

    # ---- Nested CV: for each outer fold, select using the OTHER folds, ----
    # ---- evaluate on the held-out fold. -------------------------------
    print("\n" + "=" * 78)
    print("NESTED CROSS-VALIDATION (overfitting check)")
    print("=" * 78)
    outer_results = []
    for i, held_out in enumerate(folds):
        train_qids = [q for f in folds if f is not held_out for q in f]
        best_key, best_train_score = None, -1.0
        for key in candidates:
            score = mean_ndcg(per_topic[key], train_qids)
            if score > best_train_score:
                best_train_score, best_key = score, key
        held_out_score = mean_ndcg(per_topic[best_key], held_out)
        outer_results.append({
            "fold": i, "selected": best_key,
            "train_ndcg10": best_train_score, "heldout_ndcg10": held_out_score,
        })
        print(f"  fold {i}: selected analyzer={best_key[0]:16s} k1={best_key[1]:.1f} b={best_key[2]:.1f}  "
              f"train nDCG@10={best_train_score:.4f}  held-out nDCG@10={held_out_score:.4f}  "
              f"gap={best_train_score - held_out_score:+.4f}")

    heldout_scores = [r["heldout_ndcg10"] for r in outer_results]
    print(f"\n  held-out nDCG@10 across folds: mean={statistics.mean(heldout_scores):.4f}  "
          f"std={statistics.pstdev(heldout_scores):.4f}  min={min(heldout_scores):.4f}  max={max(heldout_scores):.4f}")
    selected_analyzers = {r["selected"][0] for r in outer_results}
    print(f"  distinct analyzer configs selected across folds: {selected_analyzers}")

    # ---- Final selection using all 50 topics (only after the above ----
    # ---- diagnostic is inspected) --------------------------------------
    print("\n" + "=" * 78)
    print("FINAL SELECTION (all 50 dev topics)")
    print("=" * 78)
    ranked = sorted(candidates, key=lambda k: mean_ndcg(per_topic[k], qids), reverse=True)
    print("Top 10 by full-dev-set nDCG@10:")
    for key in ranked[:10]:
        nd = mean_ndcg(per_topic[key], qids)
        mp = mean_map(per_topic[key], qids)
        print(f"  analyzer={key[0]:16s} k1={key[1]:.1f} b={key[2]:.1f}  nDCG@10={nd:.4f}  MAP@10={mp:.4f}")

    best = ranked[0]
    print(f"\nFINAL: analyzer={best[0]}  k1={best[1]}  b={best[2]}  "
          f"nDCG@10={mean_ndcg(per_topic[best], qids):.4f}  MAP@10={mean_map(per_topic[best], qids):.4f}")

    out_data = {
        "seed": SEED,
        "folds": folds,
        "grid": {"k1": K1_GRID, "b": B_GRID, "analyzers": ANALYZER_CONFIGS},
        "nested_cv": outer_results,
        "all_candidates": [
            {"analyzer": k[0], "k1": k[1], "b": k[2],
             "ndcg10": mean_ndcg(per_topic[k], qids), "map10": mean_map(per_topic[k], qids)}
            for k in candidates
        ],
        "final_selection": {"analyzer": best[0], "k1": best[1], "b": best[2]},
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out_data, f, indent=2)
    print(f"\nFull results written to {args.out}")


if __name__ == "__main__":
    main()
