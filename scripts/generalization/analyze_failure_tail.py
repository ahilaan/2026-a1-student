#!/usr/bin/env python
"""Summarize per-query negative-transfer tails from a zero-shot report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
from typing import Any


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    position = fraction * (len(ordered) - 1)
    lo = int(position)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (position - lo)


def _read_query_texts(path: Path) -> dict[str, str]:
    result = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            query_id, text = line.rstrip("\n").split("\t", 1)
            result[query_id] = text
    return result


def analyze(report: dict[str, Any], query_texts: dict[str, str], tail: int = 20) -> dict[str, Any]:
    baseline = report["systems"]["bm25"]["per_query"]
    result: dict[str, Any] = {
        "dataset": report["dataset"]["ir_datasets_id"],
        "baseline": "bm25",
        "num_queries": len(baseline),
        "systems": {},
    }
    for system in ("prf2", "rm3", "fusion"):
        evaluation = report["systems"][system]["per_query"]
        deltas = {
            query_id: evaluation[query_id]["ndcg@10"] - baseline[query_id]["ndcg@10"]
            for query_id in baseline
        }
        ordered = sorted((delta, query_id) for query_id, delta in deltas.items())

        def tail_record(item: tuple[float, str]) -> dict[str, Any]:
            delta, query_id = item
            return {
                "query_id": query_id,
                "query": query_texts.get(query_id, ""),
                "delta_ndcg": delta,
                "bm25_ndcg": baseline[query_id]["ndcg@10"],
                "system_ndcg": evaluation[query_id]["ndcg@10"],
            }

        values = list(deltas.values())
        result["systems"][system] = {
            "aggregate": report["systems"][system]["aggregate"],
            "delta_ndcg_vs_bm25": statistics.mean(values) if values else 0.0,
            "helped": sum(value > 1e-12 for value in values),
            "hurt": sum(value < -1e-12 for value in values),
            "unchanged": sum(abs(value) <= 1e-12 for value in values),
            "median_delta": statistics.median(values) if values else 0.0,
            "p10_delta": _percentile(values, 0.10),
            "catastrophic_le_005": sum(value <= -0.05 for value in values),
            "catastrophic_le_010": sum(value <= -0.10 for value in values),
            "catastrophic_le_020": sum(value <= -0.20 for value in values),
            "worst": [tail_record(item) for item in ordered[:tail]],
            "best": [tail_record(item) for item in reversed(ordered[-tail:])],
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--queries", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--tail", type=int, default=20)
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    result = analyze(report, _read_query_texts(args.queries), args.tail)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    compact = {
        system: {key: value for key, value in details.items() if key not in {"worst", "best", "aggregate"}}
        for system, details in result["systems"].items()
    }
    print(json.dumps({"dataset": result["dataset"], "systems": compact}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
