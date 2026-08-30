#!/usr/bin/env python
"""Run the frozen BM25/PRF2/RM3/fusion stack on one converted dataset."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time
from typing import Any

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from harness.metrics import evaluate_run
from harness.trec_io import read_qrels, read_queries
from submission import _core
from submission import retrieve as frozen


SYSTEMS = ("bm25", "prf2", "rm3", "fusion")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _directory_bytes(path: Path) -> int:
    return sum(
        item.stat().st_size
        for item in path.iterdir()
        if item.is_file() and item.name != "_generalization_index.json"
    )


def _percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = fraction * (len(ordered) - 1)
    lo, hi = math.floor(position), math.ceil(position)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (position - lo)


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def frozen_parameters() -> dict[str, Any]:
    return {
        "bm25": {"k1": frozen._BM25_K1, "b": frozen._BM25_B},
        "prf2": {
            "feedback_docs": frozen._PRF2_FEEDBACK_DOCS,
            "expansion_terms": frozen._PRF2_EXPANSION_TERMS,
            "expansion_weight": frozen._PRF2_EXPANSION_WEIGHT,
            "support_frac": frozen._PRF2_SUPPORT_FRAC,
            "rank_weight": True,
            "rank_c": frozen._PRF2_RANK_C,
            "tf_in_doc": True,
            "weight_mode": 0,
            "rescore_pool": frozen._PRF2_RESCORE_POOL,
        },
        "rm3": {
            "feedback_docs": frozen._RM3_FEEDBACK_DOCS,
            "feedback_terms": frozen._RM3_FEEDBACK_TERMS,
            "lambda_orig": frozen._RM3_LAMBDA_ORIG,
            "mu": frozen._RM3_MU,
            "idf_weight": frozen._RM3_IDF_WEIGHT,
            "min_support": frozen._RM3_MIN_SUPPORT,
            "rescore_pool": frozen._RM3_RESCORE_POOL,
        },
        "fusion": {"rm3_weight": frozen._FUSION_W, "rrf_c": frozen._FUSION_C, "depth": frozen._FUSION_DEPTH},
    }


def _clear_flat_index(index_dir: Path) -> None:
    index_dir.mkdir(parents=True, exist_ok=True)
    for item in index_dir.iterdir():
        if item.is_file():
            item.unlink()
        else:
            raise RuntimeError(f"refusing to clear non-file entry in index directory: {item}")


def _ranking_digest(run: dict[str, list[tuple[str, float]]]) -> str:
    digest = hashlib.sha256()
    for query_id in sorted(run):
        digest.update(query_id.encode())
        digest.update(b"\0")
        for doc_id, _score in run[query_id]:
            digest.update(doc_id.encode())
            digest.update(b"\0")
    return digest.hexdigest()


def _summarize_latency(values: list[float]) -> dict[str, float]:
    return {
        "mean_ms": statistics.mean(values) if values else 0.0,
        "median_ms": statistics.median(values) if values else 0.0,
        "p95_ms": _percentile(values, 0.95),
        "max_ms": max(values, default=0.0),
    }


def _per_query_summary(evaluation: dict, baseline: dict) -> dict[str, Any]:
    deltas = {
        query_id: evaluation["per_query"][query_id]["ndcg@10"] - baseline["per_query"][query_id]["ndcg@10"]
        for query_id in baseline["per_query"]
    }
    map_deltas = {
        query_id: evaluation["per_query"][query_id]["map@10"] - baseline["per_query"][query_id]["map@10"]
        for query_id in baseline["per_query"]
    }
    return {
        "queries_helped_ndcg": sum(delta > 1e-12 for delta in deltas.values()),
        "queries_hurt_ndcg": sum(delta < -1e-12 for delta in deltas.values()),
        "queries_unchanged_ndcg": sum(abs(delta) <= 1e-12 for delta in deltas.values()),
        "mean_delta_ndcg": statistics.mean(deltas.values()) if deltas else 0.0,
        "median_delta_ndcg": statistics.median(deltas.values()) if deltas else 0.0,
        "mean_delta_map": statistics.mean(map_deltas.values()) if map_deltas else 0.0,
        "median_delta_map": statistics.median(map_deltas.values()) if map_deltas else 0.0,
        "worst_query": min(deltas.items(), key=lambda item: item[1]) if deltas else None,
        "best_query": max(deltas.items(), key=lambda item: item[1]) if deltas else None,
    }


def run(dataset_dir: Path, index_dir: Path, rebuild: bool, determinism_check: bool) -> dict[str, Any]:
    dataset_meta = json.loads((dataset_dir / "meta.json").read_text(encoding="utf-8"))
    locations = dataset_meta.get("file_locations", {})

    def dataset_file(name: str) -> Path:
        return (dataset_dir / locations.get(name, name)).resolve()

    corpus = dataset_file("corpus.jsonl")
    queries_path = dataset_file("queries.tsv")
    qrels_path = dataset_file("qrels.txt")
    expected_corpus_hash = dataset_meta["files"]["corpus.jsonl"]["sha256"]
    cache_meta_path = index_dir / "_generalization_index.json"

    build_seconds = None
    if rebuild or not (index_dir / "meta.bin").exists():
        _clear_flat_index(index_dir)
        start = time.perf_counter()
        frozen.build_index(str(corpus), str(index_dir))
        build_seconds = time.perf_counter() - start
        cache_meta_path.write_text(
            json.dumps({"corpus_sha256": expected_corpus_hash, "git_commit": _git_commit()}, indent=2) + "\n",
            encoding="utf-8",
        )
    elif not cache_meta_path.exists():
        raise RuntimeError("index lacks _generalization_index.json; use --rebuild")
    else:
        cache_meta = json.loads(cache_meta_path.read_text(encoding="utf-8"))
        if cache_meta.get("corpus_sha256") != expected_corpus_hash:
            raise RuntimeError("index corpus fingerprint mismatch; use --rebuild")

    load_start = time.perf_counter()
    frozen.load_index(str(index_dir))
    load_seconds = time.perf_counter() - load_start
    cpp = frozen._INDEX._cpp

    queries = read_queries(str(queries_path))
    qrels = read_qrels(str(qrels_path))
    runs: dict[str, dict[str, list[tuple[str, float]]]] = {name: {} for name in SYSTEMS}
    bm25_latency: list[float] = []
    fusion_latency: list[float] = []
    depth = frozen._FUSION_DEPTH

    for query_id, text in queries:
        start = time.perf_counter_ns()
        bm25 = cpp.bm25_score(text, 10, frozen._BM25_K1, frozen._BM25_B)
        bm25_latency.append((time.perf_counter_ns() - start) / 1_000_000.0)

        start = time.perf_counter_ns()
        # Uses whatever robustification constants retrieve.py currently
        # ships (_RM3_ADAPT_TARGET, _PRF2_STAB_DEMOTE); pass 0 / 1.0 to
        # reproduce the pre-robustification frozen system.
        prf2, rm3 = cpp.prf2_rm3_fusion_score(
            text, depth, frozen._BM25_K1, frozen._BM25_B,
            frozen._PRF2_FEEDBACK_DOCS, frozen._PRF2_EXPANSION_TERMS,
            frozen._PRF2_EXPANSION_WEIGHT, frozen._PRF2_SUPPORT_FRAC,
            True, frozen._PRF2_RANK_C, True, 0,
            frozen._RM3_FEEDBACK_DOCS, frozen._RM3_FEEDBACK_TERMS,
            frozen._RM3_LAMBDA_ORIG, frozen._RM3_MU, 1.0, False, 60.0,
            frozen._RM3_IDF_WEIGHT, frozen._RM3_MIN_SUPPORT, frozen._PRF2_RESCORE_POOL,
            getattr(frozen, "_RM3_ADAPT_TARGET", 0), getattr(frozen, "_PRF2_STAB_DEMOTE", 1.0),
        )
        fusion = frozen._rrf_fuse(prf2, rm3, 10)
        fusion_latency.append((time.perf_counter_ns() - start) / 1_000_000.0)

        runs["bm25"][query_id] = bm25
        runs["prf2"][query_id] = prf2[:10]
        runs["rm3"][query_id] = rm3[:10]
        runs["fusion"][query_id] = fusion

    deterministic = None
    if determinism_check:
        shuffled = list(queries)
        random.Random(764).shuffle(shuffled)
        check: dict[str, list[tuple[str, float]]] = {}
        for query_id, text in shuffled:
            check[query_id] = frozen.retrieve(text, 10)
        deterministic = _ranking_digest(check) == _ranking_digest(runs["fusion"])

    evaluations = {name: evaluate_run(run, qrels, k=10) for name, run in runs.items()}
    bm25_eval = evaluations["bm25"]
    systems = {}
    for name in SYSTEMS:
        systems[name] = {
            "aggregate": evaluations[name]["aggregate"],
            "ranking_sha256": _ranking_digest(runs[name]),
            "vs_bm25": None if name == "bm25" else _per_query_summary(evaluations[name], bm25_eval),
            "per_query": evaluations[name]["per_query"],
        }

    return {
        "schema_version": 1,
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit(),
        "core_sha256": _sha256(Path(_core.__file__)),
        "dataset": dataset_meta,
        "frozen_parameters": frozen_parameters(),
        "systems": systems,
        "engineering": {
            "build_seconds": build_seconds,
            "load_seconds": load_seconds,
            "index_size_bytes": _directory_bytes(index_dir),
            "bm25_query_latency": _summarize_latency(bm25_latency),
            "fusion_query_latency": _summarize_latency(fusion_latency),
            "fusion_ranking_deterministic": deterministic,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", required=True, type=Path)
    parser.add_argument("--index-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--determinism-check", action="store_true")
    args = parser.parse_args()
    report = run(args.dataset_dir, args.index_dir, args.rebuild, args.determinism_check)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    aggregate = {name: report["systems"][name]["aggregate"] for name in SYSTEMS}
    print(json.dumps({"dataset": report["dataset"]["ir_datasets_id"], "aggregate": aggregate,
                      "engineering": report["engineering"]}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
