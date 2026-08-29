#!/usr/bin/env python
"""
scripts/phase2_rm3_sweep.py — coarse-to-fine sweep of the RM3 (and Bo1)
weighted-feedback parameters against the frozen phase2 baseline, using the
shared harness in scripts/phase2_eval.py.

    python scripts/phase2_rm3_sweep.py --stage coarse
    python scripts/phase2_rm3_sweep.py --stage fine
    python scripts/phase2_rm3_sweep.py --stage bo1
"""
import argparse
import itertools
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from harness.trec_io import read_qrels, read_queries
from scripts import phase2_eval as P


COARSE = dict(
    feedback_docs=[10, 20, 40, 60],
    feedback_terms=[20, 50, 100],
    lambda_orig=[0.5, 0.7, 0.85],
    mu=[1000.0],
    temp=[1.0],
)
FINE = dict(
    feedback_docs=[15, 20, 30, 40],
    feedback_terms=[40, 60, 80],
    lambda_orig=[0.5, 0.6, 0.7],
    mu=[1000.0, 2000.0],
    temp=[1.0, 2.0],
)
BO1 = dict(
    feedback_docs=[5, 10, 20, 40],
    feedback_terms=[10, 20, 40],
    expansion_weight=[0.2, 0.3, 0.4, 0.6],
)
# IDF-lifted / support-gated RM3 — pull the relevance model toward the same
# collection-rarity + recurrence signal that makes the heuristic prf_score
# strong on this corpus.
RSJ = dict(
    feedback_docs=[30, 50, 60],
    feedback_terms=[15, 20, 30],
    lambda_orig=[0.5, 0.6, 0.7],
    mu=[1000.0],
    temp=[1.0],
    idf_weight=[0.5, 1.0, 1.5],
    min_support=[0.0, 0.2, 0.3],
)
RSJ_FINE = dict(
    feedback_docs=[40, 50, 60, 80],
    feedback_terms=[15, 20, 25],
    lambda_orig=[0.4, 0.5, 0.6],
    mu=[500.0, 1000.0, 2000.0],
    temp=[0.5, 1.0, 2.0],
    idf_weight=[1.0, 1.25, 1.5],
    min_support=[0.2, 0.3],
    rank_weight=[False, True],
)


def sweep(cpp, queries, qrels, qids, baseline_pt, grid_spec, scorer_name):
    keys = sorted(grid_spec)
    combos = list(itertools.product(*(grid_spec[k] for k in keys)))
    print(f"{scorer_name}: {len(combos)} configs x {len(queries)} queries")
    rows = []
    per_topic_by_key = {}
    t0 = time.perf_counter()
    for combo in combos:
        params = dict(zip(keys, combo))
        scorer = P.make_scorer(cpp, scorer_name, params)
        run = P.run_scorer(scorer, queries)
        pt = P.per_topic_metrics(run, qrels)
        nd = P.mean_metric(pt, qids, "ndcg10")
        mp = P.mean_metric(pt, qids, "map10")
        gk = tuple(sorted(params.items()))
        per_topic_by_key[gk] = pt
        rows.append((nd, mp, params))
    print(f"  swept in {time.perf_counter() - t0:.1f}s")
    rows.sort(key=lambda r: -r[0])
    base_nd = P.mean_metric(baseline_pt, qids, "ndcg10")
    print(f"  baseline nDCG@10 = {base_nd:.4f}")
    print("  top 12:")
    for nd, mp, params in rows[:12]:
        print(f"    nDCG@10={nd:.4f} (d{nd - base_nd:+.4f})  MAP@10={mp:.4f}  {params}")
    return rows, per_topic_by_key


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["coarse", "fine", "bo1", "rsj", "rsj_fine"], default="coarse")
    ap.add_argument("--analyzer", default="stopwords+stem")
    args = ap.parse_args()

    cpp, meta = P.build_or_load_index(args.analyzer)
    queries = read_queries(P.FULL_QUERIES)
    qrels = read_qrels(P.FULL_QRELS)
    qids = [q for q, _ in queries]
    baseline_pt = P.frozen_baseline_per_topic(cpp)

    spec = {"coarse": COARSE, "fine": FINE, "bo1": BO1, "rsj": RSJ, "rsj_fine": RSJ_FINE}[args.stage]
    scorer_name = "bo1" if args.stage == "bo1" else "rm3"
    rows, per_topic_by_key = sweep(cpp, queries, qrels, qids, baseline_pt, spec, scorer_name)

    # nested CV over the whole swept grid (selection uses train folds only)
    cv = P.repeated_nested_cv(per_topic_by_key, baseline_pt, qids)
    print("\n  repeated nested CV over the swept grid vs frozen baseline:")
    print(f"    mean dNDCG={cv['mean_delta_ndcg10']:+.4f}  median={cv['median_delta_ndcg10']:+.4f}"
          f"  min-fold={cv['min_fold_delta']:+.4f}  pos-frac={cv['positive_fold_fraction']:.2f}")
    print(f"    selections: {cv['selection_counts'][:4]}")

    out = os.path.join(P.PHASE2_DIR, f"rm3_sweep_{args.stage}.json")
    with open(out, "w") as fh:
        json.dump({
            "stage": args.stage, "scorer": scorer_name, "analyzer": args.analyzer,
            "baseline_ndcg10": P.mean_metric(baseline_pt, qids, "ndcg10"),
            "results": [{"ndcg10": nd, "map10": mp, "params": pp} for nd, mp, pp in rows],
            "nested_cv": cv,
        }, fh, indent=2)
    print(f"\n  wrote {out}")


if __name__ == "__main__":
    main()
