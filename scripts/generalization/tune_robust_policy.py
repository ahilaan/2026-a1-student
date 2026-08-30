#!/usr/bin/env python
"""Select a one-threshold BM25 fallback gate with dataset-level LODO.

The gate sees only qrel-free query/retrieval features. Qrels-derived per-query
metric deltas are offline labels used to select and evaluate the rule.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
from typing import Any


FEATURES = (
    "query_tokens", "distinct_query_tokens", "mean_query_idf", "query_idf_variance", "fraction_oov",
    "bm25_top1_minus_top2", "bm25_top1_minus_top10", "bm25_score_cv", "bm25_score_entropy",
    "prf2_rm3_overlap10", "prf2_rm3_overlap50", "prf2_rm3_rbo50_p09",
    "prf2_bm25_overlap10", "rm3_bm25_overlap10",
)
QUANTILES = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def _quantile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    position = fraction * (len(ordered) - 1)
    lo = int(position)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (position - lo)


def _load(directory: Path) -> dict[str, dict[str, Any]]:
    reports = {}
    for path in sorted(directory.glob("*.robustness.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        reports[report["dataset"]["ir_datasets_id"]] = report
    return reports


def _use_current(value: float, direction: str, threshold: float) -> bool:
    return value >= threshold if direction == "ge" else value <= threshold


def _dataset_gain(report: dict[str, Any], rule: dict[str, Any], metric: str) -> float:
    suffix = "delta_ndcg" if metric == "ndcg" else "delta_map"
    values = []
    for record in report["diagnostics"].values():
        if _use_current(float(record[rule["feature"]]), rule["direction"], rule["threshold"]):
            values.append(float(record[f"current_{suffix}"]))
        else:
            values.append(0.0)
    return statistics.mean(values) if values else 0.0


def _objective(gains: list[float]) -> float:
    return statistics.mean(gains) - abs(min(0.0, min(gains)))


def _visible_trec_guard(reports: dict[str, dict[str, Any]], datasets: list[str], rule: dict[str, Any]) -> bool:
    for dataset in datasets:
        if "trec-covid" not in dataset:
            continue
        candidate_ndcg = _dataset_gain(reports[dataset], rule, "ndcg")
        candidate_map = _dataset_gain(reports[dataset], rule, "map")
        current = reports[dataset]["systems"]["current"]
        if candidate_ndcg < current["delta_ndcg_vs_bm25"] - 0.003:
            return False
        if candidate_map < current["delta_map_vs_bm25"] - 0.0005:
            return False
    return True


def _candidate_rules(reports: dict[str, dict[str, Any]], datasets: list[str]):
    for feature in FEATURES:
        values = [
            float(record[feature])
            for dataset in datasets
            for record in reports[dataset]["diagnostics"].values()
        ]
        for fraction in QUANTILES:
            threshold = _quantile(values, fraction)
            for direction in ("ge", "le"):
                yield {"feature": feature, "direction": direction, "threshold": threshold, "training_quantile": fraction}


def _select(reports: dict[str, dict[str, Any]], datasets: list[str]) -> dict[str, Any]:
    scored = []
    for rule in _candidate_rules(reports, datasets):
        if not _visible_trec_guard(reports, datasets, rule):
            continue
        gains = [_dataset_gain(reports[dataset], rule, "ndcg") for dataset in datasets]
        maps = [_dataset_gain(reports[dataset], rule, "map") for dataset in datasets]
        scored.append((
            _objective(gains), statistics.mean(gains), min(gains), statistics.mean(maps),
            json.dumps(rule, sort_keys=True), rule,
        ))
    if not scored:
        raise RuntimeError("no one-threshold rule satisfies the visible TREC guard")
    scored.sort(key=lambda item: (-item[0], -item[1], -item[2], -item[3], item[4]))
    rule = scored[0][-1]
    rule["training_objective"] = scored[0][0]
    return rule


def _evaluate_rule(reports: dict[str, dict[str, Any]], rule: dict[str, Any], dataset: str) -> dict[str, Any]:
    ndcg = _dataset_gain(reports[dataset], rule, "ndcg")
    map_gain = _dataset_gain(reports[dataset], rule, "map")
    current = reports[dataset]["systems"]["current"]
    records = list(reports[dataset]["diagnostics"].values())
    feedback_queries = sum(
        _use_current(float(record[rule["feature"]]), rule["direction"], rule["threshold"])
        for record in records
    )
    return {
        "dataset": dataset,
        "queries_using_feedback": feedback_queries,
        "queries_using_bm25": len(records) - feedback_queries,
        "delta_ndcg_vs_bm25": ndcg,
        "delta_map_vs_bm25": map_gain,
        "delta_ndcg_vs_current": ndcg - current["delta_ndcg_vs_bm25"],
        "delta_map_vs_current": map_gain - current["delta_map_vs_bm25"],
    }


def tune(reports: dict[str, dict[str, Any]]) -> dict[str, Any]:
    datasets = sorted(reports)
    lodo = []
    for held_out in datasets:
        training = [dataset for dataset in datasets if dataset != held_out]
        rule = _select(reports, training)
        lodo.append({"held_out": held_out, "selected_rule": rule, "result": _evaluate_rule(reports, rule, held_out)})
    final_rule = _select(reports, datasets)
    final_results = [_evaluate_rule(reports, final_rule, dataset) for dataset in datasets]
    return {
        "protocol": "one qrel-free feature, one threshold; dataset-level leave-one-dataset-out selection",
        "objective": "mean dataset nDCG gain vs BM25 - absolute worst negative gain",
        "trec_guard": {"ndcg_loss_vs_current_max": 0.003, "map_loss_vs_current_max": 0.0005},
        "leave_one_dataset_out": lodo,
        "final_rule_selected_on_all_audit_datasets": final_rule,
        "final_rule_results": final_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("runs/generalization"))
    parser.add_argument("--output", type=Path, default=Path("runs/generalization/gated_policy.json"))
    args = parser.parse_args()
    result = tune(_load(args.input_dir))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
