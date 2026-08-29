#!/usr/bin/env python
"""
scripts/phase2_prf2_sweep.py — sweep the weighted-evidence knobs added to
the heuristic PRF (prf2_score) against the frozen phase2 baseline.
"""
import argparse
import itertools
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from harness.trec_io import read_qrels, read_queries
from scripts import phase2_eval as P

STAGES = {
    # anchor: should reproduce the shipped heuristic PRF (delta ~0)
    "anchor": dict(feedback_docs=[60], expansion_terms=[20], expansion_weight=[0.25],
                   support_frac=[0.3], rank_weight=[False], tf_in_doc=[False], weight_mode=[0]),
    "coarse": dict(feedback_docs=[40, 60, 80], expansion_terms=[15, 20, 30],
                   expansion_weight=[0.2, 0.25, 0.3], support_frac=[0.2, 0.3, 0.4],
                   rank_weight=[False, True], tf_in_doc=[False, True], weight_mode=[0, 1]),
    # tight neighbourhood of the coarse winner (F=60, rank_weight, tf_in_doc,
    # support_frac~0.2, weight_mode=0 flat)
    "fine": dict(feedback_docs=[50, 60, 75], expansion_terms=[25, 30, 35, 40],
                 expansion_weight=[0.15, 0.18, 0.2, 0.22, 0.25], support_frac=[0.15, 0.2, 0.25],
                 rank_weight=[True], rank_c=[5.0, 10.0, 20.0], tf_in_doc=[True], weight_mode=[0]),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=list(STAGES), default="coarse")
    args = ap.parse_args()

    cpp, meta = P.build_or_load_index("stopwords+stem")
    queries = read_queries(P.FULL_QUERIES)
    qrels = read_qrels(P.FULL_QRELS)
    qids = [q for q, _ in queries]
    baseline_pt = P.frozen_baseline_per_topic(cpp)
    base_nd = P.mean_metric(baseline_pt, qids, "ndcg10")

    spec = STAGES[args.stage]
    keys = sorted(spec)
    combos = list(itertools.product(*(spec[k] for k in keys)))
    print(f"prf2 {args.stage}: {len(combos)} configs x {len(queries)} queries  (baseline {base_nd:.4f})")

    rows, per_topic_by_key = [], {}
    t0 = time.perf_counter()
    for combo in combos:
        params = dict(zip(keys, combo))
        run = P.run_scorer(P.make_scorer(cpp, "prf2", params), queries)
        pt = P.per_topic_metrics(run, qrels)
        nd = P.mean_metric(pt, qids, "ndcg10")
        mp = P.mean_metric(pt, qids, "map10")
        per_topic_by_key[tuple(sorted(params.items()))] = pt
        rows.append((nd, mp, params))
    print(f"  swept in {time.perf_counter() - t0:.1f}s")
    rows.sort(key=lambda r: -r[0])
    for nd, mp, params in rows[:15]:
        print(f"    nDCG@10={nd:.4f} (d{nd - base_nd:+.4f})  MAP@10={mp:.4f}  {params}")

    cv = P.repeated_nested_cv(per_topic_by_key, baseline_pt, qids)
    print(f"\n  nested CV vs frozen baseline: mean dNDCG={cv['mean_delta_ndcg10']:+.4f}"
          f"  median={cv['median_delta_ndcg10']:+.4f}  min-fold={cv['min_fold_delta']:+.4f}"
          f"  pos-frac={cv['positive_fold_fraction']:.2f}")
    for s in cv["selection_counts"][:4]:
        print(f"    selected {s['count']}x: {dict(s['key'])}")

    out = os.path.join(P.PHASE2_DIR, f"prf2_sweep_{args.stage}.json")
    with open(out, "w") as fh:
        json.dump({"stage": args.stage, "baseline_ndcg10": base_nd,
                   "results": [{"ndcg10": nd, "map10": mp, "params": pp} for nd, mp, pp in rows],
                   "nested_cv": cv}, fh, indent=2)
    print(f"  wrote {out}")


if __name__ == "__main__":
    main()
