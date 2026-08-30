#!/usr/bin/env python
"""Aggregate zero-shot and robustness reports without third-party packages."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics
from typing import Any


def _pearson(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 3 or len(xs) != len(ys):
        return None
    mx, my = statistics.mean(xs), statistics.mean(ys)
    dx = [x - mx for x in xs]
    dy = [y - my for y in ys]
    denominator = math.sqrt(sum(x * x for x in dx) * sum(y * y for y in dy))
    return sum(x * y for x, y in zip(dx, dy)) / denominator if denominator else None


def _ranks(values: list[float]) -> list[float]:
    ordered = sorted(enumerate(values), key=lambda item: item[1])
    ranks = [0.0] * len(values)
    start = 0
    while start < len(ordered):
        end = start + 1
        while end < len(ordered) and ordered[end][1] == ordered[start][1]:
            end += 1
        rank = (start + 1 + end) / 2.0
        for index in range(start, end):
            ranks[ordered[index][0]] = rank
        start = end
    return ranks


def _spearman(xs: list[float], ys: list[float]) -> float | None:
    return _pearson(_ranks(xs), _ranks(ys))


def _load_reports(directory: Path, suffix: str) -> dict[str, dict[str, Any]]:
    reports = {}
    for path in sorted(directory.glob(f"*{suffix}")):
        report = json.loads(path.read_text(encoding="utf-8"))
        dataset_id = report["dataset"]["ir_datasets_id"]
        reports[dataset_id] = report
    return reports


def _zero_shot_row(report: dict[str, Any]) -> dict[str, Any]:
    systems = report["systems"]
    bm25 = systems["bm25"]["aggregate"]
    row: dict[str, Any] = {
        "dataset": report["dataset"]["ir_datasets_id"],
        "docs": report["dataset"]["num_docs"],
        "queries": report["dataset"]["num_queries"],
        "rel_per_query": report["dataset"]["mean_relevant_per_query"],
        "mean_query_tokens": report["dataset"]["mean_query_tokens"],
        "index_size_bytes": report["engineering"]["index_size_bytes"],
        "build_seconds": report["engineering"]["build_seconds"],
        "query_mean_ms": report["engineering"]["fusion_query_latency"]["mean_ms"],
        "query_p95_ms": report["engineering"]["fusion_query_latency"]["p95_ms"],
    }
    for name in ("bm25", "prf2", "rm3", "fusion"):
        aggregate = systems[name]["aggregate"]
        row[f"{name}_ndcg"] = aggregate["ndcg@10"]
        row[f"{name}_map"] = aggregate["map@10"]
    row["fusion_delta_ndcg"] = row["fusion_ndcg"] - row["bm25_ndcg"]
    row["fusion_delta_map"] = row["fusion_map"] - row["bm25_map"]
    row["helped"] = systems["fusion"]["vs_bm25"]["queries_helped_ndcg"]
    row["hurt"] = systems["fusion"]["vs_bm25"]["queries_hurt_ndcg"]
    row["median_query_delta_ndcg"] = systems["fusion"]["vs_bm25"]["median_delta_ndcg"]
    row["worst_query"] = systems["fusion"]["vs_bm25"]["worst_query"]
    row["best_query"] = systems["fusion"]["vs_bm25"]["best_query"]
    return row


def _robust_objective(gains: list[float]) -> float:
    worst = min(gains)
    return statistics.mean(gains) - abs(min(0.0, worst))


def _policy_summary(robustness: dict[str, dict[str, Any]]) -> dict[str, Any]:
    policy_names = sorted(next(iter(robustness.values()))["systems"])
    by_policy: dict[str, Any] = {}
    for policy in policy_names:
        ndcg_gains = [report["systems"][policy]["delta_ndcg_vs_bm25"] for report in robustness.values()]
        map_gains = [report["systems"][policy]["delta_map_vs_bm25"] for report in robustness.values()]
        by_policy[policy] = {
            "mean_gain_ndcg": statistics.mean(ndcg_gains),
            "median_gain_ndcg": statistics.median(ndcg_gains),
            "worst_gain_ndcg": min(ndcg_gains),
            "positive_datasets": sum(gain > 1e-12 for gain in ndcg_gains),
            "negative_datasets": sum(gain < -1e-12 for gain in ndcg_gains),
            "mean_gain_map": statistics.mean(map_gains),
            "worst_gain_map": min(map_gains),
            "robust_objective": _robust_objective(ndcg_gains),
        }

    lodo = []
    datasets = sorted(robustness)
    candidates = [name for name in policy_names if name != "bm25"]
    for held_out in datasets:
        training = [dataset for dataset in datasets if dataset != held_out]
        eligible = []
        for policy in candidates:
            # Enforce the TREC guard whenever TREC is visible during selection.
            trec_ok = True
            for dataset in training:
                if "trec-covid" in dataset:
                    system = robustness[dataset]["systems"][policy]["aggregate"]
                    current = robustness[dataset]["systems"]["current"]["aggregate"]
                    trec_ok = (
                        system["ndcg@10"] >= current["ndcg@10"] - 0.003 and
                        system["map@10"] >= current["map@10"] - 0.0005
                    )
            if trec_ok:
                gains = [robustness[dataset]["systems"][policy]["delta_ndcg_vs_bm25"] for dataset in training]
                eligible.append((_robust_objective(gains), policy))
        # Deterministic preference for the simpler/current or smaller-weight rule on ties.
        eligible.sort(key=lambda item: (-item[0], item[1]))
        selected = eligible[0][1]
        held = robustness[held_out]["systems"]
        lodo.append({
            "held_out": held_out,
            "selected_policy": selected,
            "delta_ndcg_vs_bm25": held[selected]["delta_ndcg_vs_bm25"],
            "delta_map_vs_bm25": held[selected]["delta_map_vs_bm25"],
            "delta_ndcg_vs_current": held[selected]["aggregate"]["ndcg@10"] - held["current"]["aggregate"]["ndcg@10"],
            "delta_map_vs_current": held[selected]["aggregate"]["map@10"] - held["current"]["aggregate"]["map@10"],
        })
    return {"policies": by_policy, "leave_one_dataset_out": lodo}


def _diagnostic_correlations(robustness: dict[str, dict[str, Any]]) -> dict[str, Any]:
    records = [record for report in robustness.values() for record in report["diagnostics"].values()]
    target = [record["current_delta_ndcg"] for record in records]
    feature_names = [
        "query_tokens", "mean_query_idf", "query_idf_variance", "fraction_oov",
        "bm25_top1_minus_top2", "bm25_top1_minus_top10", "bm25_score_cv", "bm25_score_entropy",
        "prf2_rm3_overlap10", "prf2_rm3_overlap50", "prf2_rm3_rbo50_p09",
        "prf2_bm25_overlap10", "rm3_bm25_overlap10", "relevant_fraction_top60",
        "relevant_in_top10",
    ]
    correlations = {}
    for feature in feature_names:
        xs = [float(record[feature]) for record in records]
        correlations[feature] = {"pearson": _pearson(xs, target), "spearman": _spearman(xs, target)}
    by_dataset = {}
    for dataset, report in robustness.items():
        dataset_records = list(report["diagnostics"].values())
        dataset_target = [record["current_delta_ndcg"] for record in dataset_records]
        by_dataset[dataset] = {}
        for feature in feature_names:
            xs = [float(record[feature]) for record in dataset_records]
            by_dataset[dataset][feature] = {
                "pearson": _pearson(xs, dataset_target),
                "spearman": _spearman(xs, dataset_target),
            }
    return {
        "num_queries": len(records),
        "target": "current fusion nDCG@10 delta vs BM25",
        "pooled_features_descriptive_only": correlations,
        "within_dataset": by_dataset,
    }


def analyze(zero_shot_dir: Path, robustness_dir: Path) -> dict[str, Any]:
    zero_shot = _load_reports(zero_shot_dir, ".zero_shot.json")
    robustness = _load_reports(robustness_dir, ".robustness.json")
    rows = [_zero_shot_row(report) for report in zero_shot.values()]
    result: dict[str, Any] = {"zero_shot": rows}
    if len(rows) >= 3:
        rel = [row["rel_per_query"] for row in rows]
        gain = [row["fusion_delta_ndcg"] for row in rows]
        result["dataset_level_correlations"] = {
            "rel_per_query_vs_fusion_gain": {"pearson": _pearson(rel, gain), "spearman": _spearman(rel, gain)},
        }
    if robustness:
        result["robustness"] = _policy_summary(robustness)
        result["query_diagnostics"] = _diagnostic_correlations(robustness)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zero-shot-dir", type=Path, default=Path("runs/generalization"))
    parser.add_argument("--robustness-dir", type=Path, default=Path("runs/generalization"))
    parser.add_argument("--output", type=Path, default=Path("runs/generalization/summary.json"))
    args = parser.parse_args()
    result = analyze(args.zero_shot_dir, args.robustness_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
