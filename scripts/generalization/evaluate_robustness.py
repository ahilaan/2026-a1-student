#!/usr/bin/env python
"""Evaluate conservative BM25 safety-arm weights and query diagnostics.

This is research-only: qrels are used to score and label failure cases, but
the candidate rankings themselves use only rankings already produced at
query time by frozen BM25, PRF2, and RM3.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import statistics
import sys
from typing import Any

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from harness.metrics import evaluate_run
from harness.trec_io import read_qrels, read_queries
from submission import retrieve as frozen


WEIGHTS = (0.0, 0.1, 0.2, 0.3, 0.5)
DEPTH = 100


def _dataset_file(dataset_dir: Path, meta: dict[str, Any], name: str) -> Path:
    location = meta.get("file_locations", {}).get(name, name)
    return (dataset_dir / location).resolve()


def _weighted_rrf(
    bm25: list[tuple[str, float]],
    prf2: list[tuple[str, float]],
    rm3: list[tuple[str, float]],
    bm25_weight: float,
    k: int = 10,
) -> list[tuple[str, float]]:
    scores: dict[str, float] = {}
    c = frozen._FUSION_C
    arms = ((prf2, 1.0), (rm3, frozen._FUSION_W), (bm25, bm25_weight))
    for ranking, weight in arms:
        if weight == 0.0:
            continue
        for rank, (doc_id, _score) in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + weight / (c + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:k]


def _overlap(a: list[tuple[str, float]], b: list[tuple[str, float]], depth: int) -> float:
    if depth <= 0:
        return 0.0
    return len({doc for doc, _ in a[:depth]} & {doc for doc, _ in b[:depth]}) / depth


def _rbo(a: list[tuple[str, float]], b: list[tuple[str, float]], depth: int = 50, p: float = 0.9) -> float:
    left: set[str] = set()
    right: set[str] = set()
    weighted = 0.0
    limit = min(depth, len(a), len(b))
    for d in range(1, limit + 1):
        left.add(a[d - 1][0])
        right.add(b[d - 1][0])
        agreement = len(left & right) / d
        weighted += (1.0 - p) * (p ** (d - 1)) * agreement
    if limit:
        weighted += (p**limit) * len(left & right) / limit
    return weighted


def _score_features(ranking: list[tuple[str, float]]) -> dict[str, float]:
    scores = [score for _doc, score in ranking[:10]]
    if not scores:
        return {name: 0.0 for name in (
            "top1", "top5_mean", "top10_mean", "top1_minus_top2",
            "top1_minus_top10", "score_std", "score_cv", "score_entropy",
        )}
    mean = statistics.mean(scores)
    std = statistics.pstdev(scores)
    scale = max(abs(scores[0]), 1e-12)
    # Softmax over top-10 scores after scale normalization. Dividing by the
    # leading absolute score makes entropy comparable across query lengths.
    logits = [(score - max(scores)) / scale for score in scores]
    exps = [math.exp(value) for value in logits]
    total = sum(exps)
    probabilities = [value / total for value in exps]
    entropy = -sum(p * math.log(p) for p in probabilities if p > 0.0)
    if len(probabilities) > 1:
        entropy /= math.log(len(probabilities))
    return {
        "top1": scores[0],
        "top5_mean": statistics.mean(scores[:5]),
        "top10_mean": mean,
        "top1_minus_top2": (scores[0] - scores[min(1, len(scores) - 1)]) / scale,
        "top1_minus_top10": (scores[0] - scores[-1]) / scale,
        "score_std": std,
        "score_cv": std / max(abs(mean), 1e-12),
        "score_entropy": entropy,
    }


def _query_features(cpp: Any, text: str) -> dict[str, Any]:
    tokens = list(cpp.analyze(text))
    n_docs = cpp.num_docs()
    idfs = [
        math.log(1.0 + (n_docs - cpp.document_frequency(term) + 0.5) /
                 (cpp.document_frequency(term) + 0.5))
        for term in tokens
    ]
    return {
        "query_tokens": len(tokens),
        "distinct_query_tokens": len(set(tokens)),
        "mean_query_idf": statistics.mean(idfs) if idfs else 0.0,
        "min_query_idf": min(idfs, default=0.0),
        "max_query_idf": max(idfs, default=0.0),
        "query_idf_variance": statistics.pvariance(idfs) if len(idfs) > 1 else 0.0,
        "fraction_oov": (sum(cpp.document_frequency(term) == 0 for term in tokens) / len(tokens)) if tokens else 0.0,
    }


def _relevance_labels(
    bm25: list[tuple[str, float]], qrels: dict[str, int], feedback_depth: int
) -> dict[str, Any]:
    relevant = {doc for doc, rel in qrels.items() if rel > 0}
    ids = [doc for doc, _ in bm25]
    hits = [index + 1 for index, doc in enumerate(ids) if doc in relevant]
    result: dict[str, Any] = {
        "num_relevant": len(relevant),
        "first_relevant_rank_top100": hits[0] if hits else None,
    }
    for depth in (5, 10, 20, feedback_depth):
        result[f"relevant_in_top{depth}"] = sum(doc in relevant for doc in ids[:depth])
    result[f"relevant_fraction_top{feedback_depth}"] = (
        result[f"relevant_in_top{feedback_depth}"] / feedback_depth
    )
    return result


def _shared_feedback(cpp: Any, text: str) -> tuple[list[tuple[str, float]], list[tuple[str, float]]]:
    return cpp.prf2_rm3_fusion_score(
        text, DEPTH, frozen._BM25_K1, frozen._BM25_B,
        frozen._PRF2_FEEDBACK_DOCS, frozen._PRF2_EXPANSION_TERMS,
        frozen._PRF2_EXPANSION_WEIGHT, frozen._PRF2_SUPPORT_FRAC,
        True, frozen._PRF2_RANK_C, True, 0,
        frozen._RM3_FEEDBACK_DOCS, frozen._RM3_FEEDBACK_TERMS,
        frozen._RM3_LAMBDA_ORIG, frozen._RM3_MU, 1.0, False, 60.0,
        frozen._RM3_IDF_WEIGHT, frozen._RM3_MIN_SUPPORT, frozen._PRF2_RESCORE_POOL,
    )


def evaluate(dataset_dir: Path, index_dir: Path, rebuild: bool = False) -> dict[str, Any]:
    meta = json.loads((dataset_dir / "meta.json").read_text(encoding="utf-8"))
    if rebuild:
        index_dir.mkdir(parents=True, exist_ok=True)
        for item in index_dir.iterdir():
            if not item.is_file():
                raise RuntimeError(f"refusing to clear non-file index entry: {item}")
            item.unlink()
        frozen.build_index(str(_dataset_file(dataset_dir, meta, "corpus.jsonl")), str(index_dir))
    frozen.load_index(str(index_dir))
    cpp = frozen._INDEX._cpp
    queries = read_queries(str(_dataset_file(dataset_dir, meta, "queries.tsv")))
    qrels = read_qrels(str(_dataset_file(dataset_dir, meta, "qrels.txt")))

    runs: dict[str, dict[str, list[tuple[str, float]]]] = {
        "bm25": {}, "current": {}, **{f"bm25_w{weight:g}": {} for weight in WEIGHTS if weight > 0.0}
    }
    diagnostics: dict[str, dict[str, Any]] = {}
    for query_id, text in queries:
        bm25 = cpp.bm25_score(text, DEPTH, frozen._BM25_K1, frozen._BM25_B)
        prf2, rm3 = _shared_feedback(cpp, text)
        current = _weighted_rrf(bm25, prf2, rm3, 0.0)
        runs["bm25"][query_id] = bm25[:10]
        runs["current"][query_id] = current
        for weight in WEIGHTS:
            if weight > 0.0:
                runs[f"bm25_w{weight:g}"][query_id] = _weighted_rrf(bm25, prf2, rm3, weight)

        features = _query_features(cpp, text)
        features.update({f"bm25_{key}": value for key, value in _score_features(bm25).items()})
        features.update({
            "prf2_rm3_overlap10": _overlap(prf2, rm3, 10),
            "prf2_rm3_overlap50": _overlap(prf2, rm3, 50),
            "prf2_rm3_rbo50_p09": _rbo(prf2, rm3),
            "prf2_bm25_overlap10": _overlap(prf2, bm25, 10),
            "rm3_bm25_overlap10": _overlap(rm3, bm25, 10),
            "prf2_rm3_top1_agree": prf2[0][0] == rm3[0][0] if prf2 and rm3 else False,
        })
        features.update(_relevance_labels(bm25, qrels.get(query_id, {}), frozen._PRF2_FEEDBACK_DOCS))
        diagnostics[query_id] = features

    evaluations = {name: evaluate_run(run, qrels, k=10) for name, run in runs.items()}
    baseline = evaluations["bm25"]
    for query_id, features in diagnostics.items():
        base_metrics = baseline["per_query"][query_id]
        for system, evaluation in evaluations.items():
            metrics = evaluation["per_query"][query_id]
            features[f"{system}_ndcg"] = metrics["ndcg@10"]
            features[f"{system}_delta_ndcg"] = metrics["ndcg@10"] - base_metrics["ndcg@10"]
            features[f"{system}_delta_map"] = metrics["map@10"] - base_metrics["map@10"]

    systems: dict[str, Any] = {}
    for name, evaluation in evaluations.items():
        agg = evaluation["aggregate"]
        systems[name] = {
            "aggregate": agg,
            "delta_ndcg_vs_bm25": agg["ndcg@10"] - baseline["aggregate"]["ndcg@10"],
            "delta_map_vs_bm25": agg["map@10"] - baseline["aggregate"]["map@10"],
        }
    return {
        "schema_version": 1,
        "dataset": meta,
        "policy": {
            "formula": "RRF(PRF2=1.0, RM3=0.4, BM25=w), c=60, depth=100",
            "bm25_weights": list(WEIGHTS),
            "qrels_used_at_runtime": False,
        },
        "systems": systems,
        "diagnostics": diagnostics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", required=True, type=Path)
    parser.add_argument("--index-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()
    result = evaluate(args.dataset_dir, args.index_dir, args.rebuild)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"dataset": result["dataset"]["ir_datasets_id"], "systems": result["systems"]}, indent=2))


if __name__ == "__main__":
    main()
