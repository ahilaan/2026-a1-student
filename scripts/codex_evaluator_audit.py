#!/usr/bin/env python
"""Generate a machine-readable audit of the local scoring/evaluation path."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import subprocess

from harness.leaderboard import efficiency_modifier
from harness.metrics import average_precision, dcg_at_k, evaluate_run, ndcg_at_k
from harness.trec_io import read_qrels
from scripts.phase2_eval import _folds


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def audit(qrels_path: Path) -> dict:
    qrels = read_qrels(str(qrels_path))

    # Independent hand-worked nDCG example: relevances [2,0,1] versus
    # ideal [2,1,0].
    ranked = ["a", "b", "c"]
    tiny_qrels = {"a": 2, "b": 0, "c": 1}
    expected_dcg = 3.0 + 0.5
    expected_idcg = 3.0 + 1.0 / math.log2(3.0)
    actual_dcg = dcg_at_k([2, 0, 1], 10)
    actual_ndcg = ndcg_at_k(ranked, tiny_qrels, 10)

    # AP@10 must stop at rank ten but normalize by every positive qrel.
    ap_qrels = {f"r{i}": 1 for i in range(1, 16)}
    ap_ranked = ["r1", "i1", "i2", "i3", "r2", "i4", "i5", "i6", "i7", "r3", "r4"]
    expected_ap10 = (1.0 + 2.0 / 5.0 + 3.0 / 10.0) / 15.0
    actual_ap10 = average_precision(ap_ranked[:10], ap_qrels)

    # Static run-file evaluation deduplicates; the live harness rejects
    # duplicate IDs before this layer.
    duplicate_result = evaluate_run(
        {"q1": [("d1", float(10 - rank)) for rank in range(10)]},
        {"q1": {"d1": 3}},
        k=10,
    )

    # A missing qrels topic must contribute a zero rather than disappear.
    missing_result = evaluate_run(
        {"q1": [("d1", 1.0)]},
        {"q1": {"d1": 1}, "q2": {"d2": 1}},
        k=10,
    )

    qrel_histogram = Counter(rel for per_query in qrels.values() for rel in per_query.values())
    negative_judgments = [
        {"qid": qid, "doc_id": doc_id, "relevance": rel}
        for qid, per_query in qrels.items()
        for doc_id, rel in per_query.items()
        if rel < 0
    ]

    # Check deterministic topic-only folds: every topic appears once per
    # seed and no document/qrel row participates in the split key.
    qids = sorted(qrels)
    folds = _folds(qids, seed=764, n=5)
    flattened = [qid for fold in folds for qid in fold]

    efficiency_probes = {
        str(ratio): efficiency_modifier(ratio, ratio, 1.0, 1.0)
        for ratio in (0.0, 0.5, 1.0, 2.0, 3.0, 5.0)
    }
    efficiency_within_documented_bounds = all(
        -0.1 <= value <= 0.1 for value in efficiency_probes.values()
    )

    checks = {
        "dcg_hand_example": math.isclose(actual_dcg, expected_dcg, rel_tol=1e-12),
        "ndcg_hand_example": math.isclose(actual_ndcg, expected_dcg / expected_idcg, rel_tol=1e-12),
        "map10_hand_example": math.isclose(actual_ap10, expected_ap10, rel_tol=1e-12),
        "duplicate_defense": (
            duplicate_result["aggregate"]["ndcg@10"] == 1.0
            and duplicate_result["aggregate"]["map@10"] == 1.0
            and duplicate_result["per_query"]["q1"]["num_ranked"] == 1
        ),
        "missing_qrels_topic_scores_zero": (
            missing_result["num_queries_scored"] == 2
            and missing_result["per_query"]["q2"]["ndcg@10"] == 0.0
        ),
        "topic_folds_are_complete_and_disjoint": (
            len(flattened) == len(qids) and sorted(flattened) == qids
        ),
    }

    return {
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit(),
        "status": "PASS_WITH_LOCAL_HELPER_FINDINGS" if all(checks.values()) else "FAIL",
        "official_quality_contract": {
            "ndcg_at_10_weight": 0.70,
            "map_at_10_weight": 0.10,
            "efficiency_modifier_nominal_range": [-0.10, 0.10],
            "index_size_score_range": [0.0, 0.10],
        },
        "checks": checks,
        "hand_examples": {
            "dcg": {"expected": expected_dcg, "actual": actual_dcg},
            "ndcg": {"expected": expected_dcg / expected_idcg, "actual": actual_ndcg},
            "map_at_10": {"expected": expected_ap10, "actual": actual_ap10},
        },
        "public_qrels": {
            "topics": len(qrels),
            "judgments": sum(qrel_histogram.values()),
            "relevance_histogram": dict(sorted(qrel_histogram.items())),
            "negative_judgments": negative_judgments,
            "note": (
                "The trusted harness passes negative grades through exponential nDCG gain; "
                "neither negative judgment occurs in the frozen baseline top ten."
            ),
        },
        "topic_fold_sizes_seed_764": [len(fold) for fold in folds],
        "local_efficiency_helper": {
            "probes_equal_build_and_query_ratio": efficiency_probes,
            "within_documented_bounds": efficiency_within_documented_bounds,
            "classification": "IMPLEMENTATION_BUG_FOUND" if not efficiency_within_documented_bounds else "PASS",
            "scope": (
                "Local projection helper only; staff aggregation is absent and may use a recalibrated curve."
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qrels", default=Path("data/full/qrels_dev.txt"), type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = audit(args.qrels)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    if report["status"] == "FAIL":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
