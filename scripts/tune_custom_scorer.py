#!/usr/bin/env python
"""
scripts/tune_custom_scorer.py — ablation sweep for the experimental
scorers in submission/cpp/custom_scorer.{h,cpp} / NEXT_RETRIEVAL_OPTIMIZATIONS.md
(query-term coverage bonus, BM25+, BM25L, BM25/VSM fusion), against the
already-tuned BM25 baseline (analyzer=stopwords+stem, k1=2.4, b=0.6 --
see scripts/tune_bm25.py). Same nested 5-fold CV methodology and the
SAME fold split (fixed seed=42) as that script, so results are directly
comparable and none of these get credit for topics the BM25 tuning
already "saw" in a different split.

Each family gets a small sweep (per NEXT_RETRIEVAL_OPTIMIZATIONS.md's
"avoid a huge hyperparameter grid" guidance) rather than a joint grid
across all of them -- these are meant to be evaluated as independent
candidate replacements for plain BM25, not composed together in this
pass.

Usage:
    python scripts/tune_custom_scorer.py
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

# Must match scripts/tune_bm25.py's winning config and fold seed exactly.
ANALYZER = {"remove_stopwords": True, "stem": True}
BASE_K1, BASE_B = 2.4, 0.6
N_FOLDS = 5
SEED = 42

EXPERIMENTS = [
    ("baseline_bm25", lambda idx, q, k, p: idx._cpp.bm25_score(q, k, BASE_K1, BASE_B), [{}]),
    ("coverage_mult", lambda idx, q, k, p: custom_scorer.coverage_score(q, k, BASE_K1, BASE_B, p["lambda_"], True),
     [{"lambda_": v} for v in [0.0, 0.05, 0.10, 0.20, 0.30]]),
    ("coverage_add", lambda idx, q, k, p: custom_scorer.coverage_score(q, k, BASE_K1, BASE_B, p["lambda_"], False),
     [{"lambda_": v} for v in [0.0, 0.05, 0.10, 0.20, 0.30]]),
    ("bm25plus", lambda idx, q, k, p: custom_scorer.bm25plus_score(q, k, BASE_K1, BASE_B, p["delta"]),
     [{"delta": v} for v in [0.0, 0.5, 1.0, 1.5, 2.0]]),
    ("bm25l", lambda idx, q, k, p: custom_scorer.bm25l_score(q, k, BASE_K1, BASE_B, p["delta"]),
     [{"delta": v} for v in [0.0, 0.5, 1.0, 1.5, 2.0]]),
    ("fusion_linear", lambda idx, q, k, p: custom_scorer.fusion_linear_score(q, k, BASE_K1, BASE_B, p["alpha"], 200),
     [{"alpha": v} for v in [0.6, 0.7, 0.8, 0.9, 1.0]]),
    ("fusion_rrf", lambda idx, q, k, p: custom_scorer.fusion_rrf_score(q, k, BASE_K1, BASE_B, p["lambda_vsm"], 60.0, 200),
     [{"lambda_vsm": v} for v in [0.0, 0.25, 0.5, 0.75, 1.0]]),
]


def make_folds(qids: List[str], n_folds: int, seed: int) -> List[List[str]]:
    import random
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
    parser.add_argument("--out", default="runs/custom_scorer_ablation.json")
    args = parser.parse_args()

    queries = read_queries(args.queries)
    qrels = read_qrels(args.qrels)
    qids = [qid for qid, _ in queries]
    folds = make_folds(qids, N_FOLDS, SEED)
    print(f"{len(qids)} topics -> {N_FOLDS} folds of sizes {[len(f) for f in folds]} (seed={SEED}, matches tune_bm25.py)")

    # Build once, then SAVE + LOAD (not just build in-process) so VSM's
    # document norms are actually populated -- they're deliberately left
    # zero right after build() (see index.cpp) since real grading only
    # ever scores after a real load_index() in a fresh process, and the
    # fusion experiments below need real VSM scores, not degenerate zeros.
    t0 = time.perf_counter()
    index = InvertedIndex()
    index.build_from_path(args.corpus, **ANALYZER)
    tmp_dir = tempfile.mkdtemp(prefix="tune_custom_scorer_")
    index.save(tmp_dir)
    index = InvertedIndex.load(tmp_dir)
    custom_scorer.build(index)
    print(f"index built + saved + reloaded in {time.perf_counter() - t0:.1f}s")

    per_topic: Dict[Tuple, Dict[str, Dict[str, float]]] = {}
    candidates: List[Tuple[str, dict]] = []

    for name, fn, param_grid in EXPERIMENTS:
        t0 = time.perf_counter()
        for params in param_grid:
            run: Dict[str, List[Tuple[str, float]]] = {}
            for qid, text in queries:
                run[qid] = fn(index, text, 10, params)
            key = (name, tuple(sorted(params.items())))
            per_topic[key] = per_topic_scores(run, qrels)
            candidates.append(key)
        print(f"{name:16s} swept {len(param_grid)} configs in {time.perf_counter() - t0:.1f}s")

    # ---- Nested CV, same shape as tune_bm25.py --------------------------
    print("\n" + "=" * 78)
    print("NESTED CROSS-VALIDATION (per family, best config selected on train folds)")
    print("=" * 78)

    baseline_key = ("baseline_bm25", ())
    baseline_full_ndcg = mean_ndcg(per_topic[baseline_key], qids)

    family_names = [name for name, _fn, _grid in EXPERIMENTS if name != "baseline_bm25"]
    summary = []
    for family in family_names:
        family_keys = [k for k in candidates if k[0] == family]
        outer_heldout = []
        for held_out in folds:
            train_qids = [q for f in folds if f is not held_out for q in f]
            best_key = max(family_keys, key=lambda k: mean_ndcg(per_topic[k], train_qids))
            outer_heldout.append(mean_ndcg(per_topic[best_key], held_out))
        full_best_key = max(family_keys, key=lambda k: mean_ndcg(per_topic[k], qids))
        full_ndcg = mean_ndcg(per_topic[full_best_key], qids)
        cv_mean = statistics.mean(outer_heldout)
        cv_std = statistics.pstdev(outer_heldout)
        delta_vs_baseline = full_ndcg - baseline_full_ndcg
        summary.append({
            "family": family, "best_params": dict(full_best_key[1]),
            "full_dev_ndcg10": full_ndcg, "cv_heldout_mean": cv_mean, "cv_heldout_std": cv_std,
            "delta_vs_baseline": delta_vs_baseline,
        })
        verdict = "IMPROVES" if delta_vs_baseline > cv_std else ("worse" if delta_vs_baseline < -cv_std else "no clear effect")
        print(f"  {family:16s} best={dict(full_best_key[1])!s:28s} full-dev nDCG@10={full_ndcg:.4f}  "
              f"CV held-out mean={cv_mean:.4f} (std={cv_std:.4f})  vs baseline={delta_vs_baseline:+.4f}  [{verdict}]")

    print(f"\n  baseline plain BM25 (k1={BASE_K1}, b={BASE_B}): full-dev nDCG@10={baseline_full_ndcg:.4f}")

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({
            "seed": SEED, "folds": folds, "baseline_full_dev_ndcg10": baseline_full_ndcg,
            "summary": summary,
            "all_candidates": [
                {"family": k[0], "params": dict(k[1]), "ndcg10": mean_ndcg(per_topic[k], qids)}
                for k in candidates
            ],
        }, f, indent=2)
    print(f"\nFull results written to {args.out}")


if __name__ == "__main__":
    main()
