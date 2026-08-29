#!/usr/bin/env python
"""Repeatable warm-cache benchmark for a persisted competition index.

This intentionally measures the public ``retrieve()`` entrypoint rather than
an internal scorer.  One unmeasured pass pays warm-up effects, then each
repetition visits every query in a deterministic shuffled order.  The JSON
record includes ranking quality, a stable ranking digest, per-repetition
means, and distributional latency statistics.
"""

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

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from harness.metrics import evaluate_run
from harness.trec_io import read_qrels, read_queries, write_run
from submission import _core
from submission import retrieve as submission


def _percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = fraction * (len(ordered) - 1)
    lo = math.floor(position)
    hi = math.ceil(position)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (position - lo)


def _ranking_digest(run: dict[str, list[tuple[str, float]]]) -> str:
    digest = hashlib.sha256()
    for qid in sorted(run):
        digest.update(qid.encode("utf-8"))
        digest.update(b"\0")
        for doc_id, _score in run[qid]:
            digest.update(doc_id.encode("utf-8"))
            digest.update(b"\0")
    return digest.hexdigest()


def _directory_bytes(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def benchmark(
    index_dir: Path,
    queries_path: Path,
    qrels_path: Path,
    repetitions: int,
    seed: int,
    k: int,
) -> tuple[dict, dict[str, list[tuple[str, float]]]]:
    queries = read_queries(str(queries_path))
    qrels = read_qrels(str(qrels_path))

    load_start = time.perf_counter()
    submission.load_index(str(index_dir))
    load_seconds = time.perf_counter() - load_start

    # Warm the scorer, allocator, and relevant cache lines without allowing
    # that first pass to influence the reported latency distribution.
    for _qid, text in queries:
        submission.retrieve(text, k)

    canonical_run: dict[str, list[tuple[str, float]]] = {}
    repetition_means_ms: list[float] = []
    all_query_ms: list[float] = []
    deterministic = True

    for repetition in range(repetitions):
        order = list(queries)
        random.Random(seed + repetition).shuffle(order)
        elapsed_this_rep: list[float] = []
        for qid, text in order:
            start_ns = time.perf_counter_ns()
            results = submission.retrieve(text, k)
            elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
            elapsed_this_rep.append(elapsed_ms)
            all_query_ms.append(elapsed_ms)
            if repetition == 0:
                canonical_run[qid] = results
            elif [doc for doc, _score in results] != [doc for doc, _score in canonical_run[qid]]:
                deterministic = False
        repetition_means_ms.append(statistics.mean(elapsed_this_rep))

    evaluation = evaluate_run(canonical_run, qrels, k=k)
    report = {
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit(),
        "core_extension": str(Path(_core.__file__).resolve()),
        "core_sha256": _file_sha256(Path(_core.__file__)),
        "index_dir": str(index_dir.resolve()),
        "index_size_bytes": _directory_bytes(index_dir),
        "queries": len(queries),
        "k": k,
        "repetitions": repetitions,
        "seed": seed,
        "load_seconds": load_seconds,
        "quality": evaluation["aggregate"],
        "ranking_sha256": _ranking_digest(canonical_run),
        "ranking_deterministic_across_repetitions": deterministic,
        "latency_ms": {
            "median_repetition_mean": statistics.median(repetition_means_ms),
            "mean_all_queries": statistics.mean(all_query_ms),
            "median_query": statistics.median(all_query_ms),
            "p95_query": _percentile(all_query_ms, 0.95),
            "p99_query": _percentile(all_query_ms, 0.99),
            "max_query": max(all_query_ms),
            "repetition_means": repetition_means_ms,
        },
    }
    return report, canonical_run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index-dir", required=True, type=Path)
    parser.add_argument("--queries", default=Path("data/full/queries_dev.tsv"), type=Path)
    parser.add_argument("--qrels", default=Path("data/full/qrels_dev.txt"), type=Path)
    parser.add_argument("--repetitions", default=30, type=int)
    parser.add_argument("--seed", default=764, type=int)
    parser.add_argument("--k", default=10, type=int)
    parser.add_argument("--report-out", required=True, type=Path)
    parser.add_argument("--run-out", type=Path)
    args = parser.parse_args()

    if args.repetitions <= 0:
        parser.error("--repetitions must be positive")
    report, run = benchmark(
        args.index_dir, args.queries, args.qrels, args.repetitions, args.seed, args.k
    )
    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.run_out:
        args.run_out.parent.mkdir(parents=True, exist_ok=True)
        write_run(str(args.run_out), run, run_tag="codex-audit")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
