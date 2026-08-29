#!/usr/bin/env python
"""
scripts/codex_quality_c.py — post-audit endgame Workstream C.

Four query-expansion experiments evaluated against the SHIPPED
PRF2 (RRF) RM3 fusion baseline (nDCG@10 0.7501), not the pre-fusion
0.7314 PRF:

  1. second-round feedback seeded from the fused ranking (seed_mode=1)
  2. PRF2/RM3 consensus expansion            (feedback_lab_score method 4)
  3. Rocchio + pseudo-negative feedback grid (method 3)
  4. KL-divergence feedback-term selection   (method 2)

Each is judged BOTH standalone and by complementarity: a 2-arm RRF
(shipped-fusion  new-method) and a 3-arm RRF (prf2  rm3  new-method),
with the fusion weight chosen inside training folds only, under repeated
nested topic CV (5 seeds x 5 folds). "Do not judge a model only by
standalone nDCG."

    python scripts/codex_quality_c.py
"""
import argparse
import itertools
import json
import os
import statistics
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from harness.metrics import average_precision, ndcg_at_k
from harness.trec_io import read_qrels, read_queries
from scripts import phase2_eval as P

DEPTH = 100
K1, B = 2.4, 0.6

# shipped fusion arms (submission/retrieve.py constants)
PRF2 = dict(feedback_docs=60, expansion_terms=30, expansion_weight=0.20,
            support_frac=0.20, rank_c=10.0)
RM3 = dict(feedback_docs=50, feedback_terms=15, lambda_orig=0.5, mu=1000.0,
           idf_weight=0.5, min_support=0.15)
FUSION_W, FUSION_C = 0.4, 60.0


def per_topic(run, qrels):
    o = {}
    for qid, ranked in run.items():
        if qid not in qrels:
            continue
        ids = [d for d, _ in ranked]
        o[qid] = {"ndcg10": ndcg_at_k(ids, qrels[qid], 10),
                  "map10": average_precision(ids[:10], qrels[qid])}
    return o


def mean_(pt, qids, key="ndcg10"):
    v = [pt[q][key] for q in qids if q in pt]
    return statistics.mean(v) if v else 0.0


def rrf(rankings, weights, qids_text, c=FUSION_C, k=10):
    """rankings: list of {qid: [(doc, score), ...]}; weights: parallel list."""
    out = {}
    for qid, _ in qids_text:
        agg = {}
        for run, w in zip(rankings, weights):
            for rank, (d, _s) in enumerate(run.get(qid, []), 1):
                agg[d] = agg.get(d, 0.0) + w / (c + rank)
        out[qid] = sorted(agg.items(), key=lambda x: (-x[1], x[0]))[:k]
    return out


def shipped_arms(cpp, queries):
    prf2, rm3 = {}, {}
    for qid, t in queries:
        p, r = cpp.prf2_rm3_fusion_score(
            t, DEPTH, K1, B, PRF2["feedback_docs"], PRF2["expansion_terms"],
            PRF2["expansion_weight"], PRF2["support_frac"], True, PRF2["rank_c"], True, 0,
            RM3["feedback_docs"], RM3["feedback_terms"], RM3["lambda_orig"], RM3["mu"], 1.0,
            False, 60.0, RM3["idf_weight"], RM3["min_support"], 500)
        prf2[qid], rm3[qid] = p, r
    return prf2, rm3


def lab_run(cpp, queries, **kw):
    d = dict(method=0, seed_mode=0, feedback_docs=50, feedback_terms=15, expansion_weight=0.2,
             lambda_orig=0.5, mu=1000.0, idf_weight=0.5, support_frac=0.15, rank_c=10.0,
             neg_start=400, neg_docs=100, neg_weight=0.25, rescore_pool=500)
    d.update(kw)
    out = {}
    for qid, t in queries:
        out[qid] = cpp.feedback_lab_score(
            t, DEPTH, K1, B, d["method"], d["seed_mode"], d["feedback_docs"], d["feedback_terms"],
            d["expansion_weight"], d["lambda_orig"], d["mu"], d["idf_weight"], d["support_frac"],
            d["rank_c"], d["neg_start"], d["neg_docs"], d["neg_weight"], d["rescore_pool"])
    return out


def nested_cv(pt_by_key, base_pt, qids, keys):
    fd, fm, picks = [], [], []
    for seed in P.CV_SEEDS:
        folds = P._folds(qids, seed, 5)
        for held in folds:
            train = [q for f in folds if f is not held for q in f]
            bk = max(keys, key=lambda kk: mean_(pt_by_key[kk], train))
            picks.append(bk)
            fd.append(mean_(pt_by_key[bk], held) - mean_(base_pt, held))
            fm.append(mean_(pt_by_key[bk], held, "map10") - mean_(base_pt, held, "map10"))
    return {
        "mean_dNDCG": statistics.mean(fd), "median_dNDCG": statistics.median(fd),
        "min_fold": min(fd), "pos_frac": sum(1 for d in fd if d > 1e-9) / len(fd),
        "mean_dMAP": statistics.mean(fm),
        "top_picks": [(str(k), c) for k, c in Counter(picks).most_common(3)],
    }


def evaluate_experiment(name, cpp, queries, qrels, qids, base_pt, base_nd,
                        variants, prf2, rm3):
    """variants: dict label -> run. Reports standalone CV, 2-arm CV
    (fusion  variant), 3-arm CV (prf2  rm3  variant)."""
    print(f"\n{'='*70}\n{name}\n{'='*70}")
    fusion_run = rrf([prf2, rm3], [1.0, FUSION_W], queries)  # == shipped
    fus_nd = mean_(per_topic(fusion_run, qrels), qids)
    print(f"shipped fusion baseline nDCG@10 = {base_nd:.4f}  (recomputed {fus_nd:.4f})")

    standalone_pt, two_pt, three_pt = {}, {}, {}
    for label, run in variants.items():
        pt = per_topic(run, qrels)
        standalone_pt[label] = pt
        nd = mean_(pt, qids)
        print(f"  [{label:26s}] standalone nDCG@10={nd:.4f} ({nd-base_nd:+.4f})  MAP={mean_(pt,qids,'map10'):.4f}")
        for w in (0.3, 0.5, 0.7, 1.0):
            two_pt[(label, "2arm", w)] = per_topic(rrf([fusion_run, run], [1.0, w], queries), qrels)
            three_pt[(label, "3arm", w)] = per_topic(
                rrf([prf2, rm3, run], [1.0, FUSION_W, w], queries), qrels)

    sa = nested_cv(standalone_pt, base_pt, qids, list(standalone_pt))
    tw = nested_cv({**standalone_pt, **two_pt}, base_pt, qids, list(two_pt) + list(standalone_pt))
    th = nested_cv({**standalone_pt, **three_pt}, base_pt, qids, list(three_pt) + list(standalone_pt))
    print(f"  nested CV  standalone-best : mean dNDCG {sa['mean_dNDCG']:+.4f}  median {sa['median_dNDCG']:+.4f}"
          f"  min-fold {sa['min_fold']:+.4f}  pos {sa['pos_frac']:.2f}")
    print(f"  nested CV  + 2-arm fusion  : mean dNDCG {tw['mean_dNDCG']:+.4f}  median {tw['median_dNDCG']:+.4f}"
          f"  min-fold {tw['min_fold']:+.4f}  pos {tw['pos_frac']:.2f}  picks {tw['top_picks'][:2]}")
    print(f"  nested CV  + 3-arm fusion  : mean dNDCG {th['mean_dNDCG']:+.4f}  median {th['median_dNDCG']:+.4f}"
          f"  min-fold {th['min_fold']:+.4f}  pos {th['pos_frac']:.2f}  picks {th['top_picks'][:2]}")
    return {"standalone_cv": sa, "two_arm_cv": tw, "three_arm_cv": th,
            "standalone_fulldev": {l: mean_(standalone_pt[l], qids) for l in standalone_pt}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(P.PHASE2_DIR, "..", "codex_audit", "quality_c.json"))
    args = ap.parse_args()

    cpp, _ = P.build_or_load_index("stopwords+stem")
    queries = read_queries(P.FULL_QUERIES)
    qrels = read_qrels(P.FULL_QRELS)
    qids = [q for q, _ in queries]

    prf2, rm3 = shipped_arms(cpp, queries)
    base_run = rrf([prf2, rm3], [1.0, FUSION_W], queries)
    base_pt = per_topic(base_run, qrels)
    base_nd = mean_(base_pt, qids)
    base_mp = mean_(base_pt, qids, "map10")
    print(f"SHIPPED fusion baseline: nDCG@10={base_nd:.4f}  MAP@10={base_mp:.4f}")

    results = {}

    # ---- Exp 1: second-round feedback seeded from the fused ranking ----
    v1 = {}
    for m in (0, 1):
        for fd in (30, 50):
            v1[f"m{m}_seed1_F{fd}"] = lab_run(cpp, queries, method=m, seed_mode=1, feedback_docs=fd,
                                              feedback_terms=15 if m == 0 else 25,
                                              expansion_weight=0.15)
            v1[f"m{m}_seed0_F{fd}"] = lab_run(cpp, queries, method=m, seed_mode=0, feedback_docs=fd,
                                              feedback_terms=15 if m == 0 else 25,
                                              expansion_weight=0.15)
    results["exp1_second_round"] = evaluate_experiment(
        "EXP 1  second-round feedback seeded from the fused ranking",
        cpp, queries, qrels, qids, base_pt, base_nd, v1, prf2, rm3)

    # ---- Exp 2: PRF2/RM3 consensus expansion ----
    v2 = {}
    for fd in (40, 50, 60):
        for et in (12, 18, 25):
            v2[f"cons_F{fd}_M{et}"] = lab_run(cpp, queries, method=4, seed_mode=0, feedback_docs=fd,
                                              feedback_terms=et, expansion_weight=0.20, idf_weight=0.5)
    results["exp2_consensus"] = evaluate_experiment(
        "EXP 2  PRF2/RM3 consensus expansion",
        cpp, queries, qrels, qids, base_pt, base_nd, v2, prf2, rm3)

    # ---- Exp 3: Rocchio + pseudo-negative feedback grid ----
    v3 = {}
    for fd in (20, 40):
        for (ns, nd) in ((300, 200), (500, 300), (700, 300)):
            for gw in (0.1, 0.25, 0.5):
                v3[f"roc_F{fd}_n{ns}+{nd}_g{gw}"] = lab_run(
                    cpp, queries, method=3, seed_mode=0, feedback_docs=fd, feedback_terms=20,
                    expansion_weight=0.15, neg_start=ns, neg_docs=nd, neg_weight=gw, rescore_pool=800)
    results["exp3_rocchio"] = evaluate_experiment(
        "EXP 3  Rocchio + pseudo-negative feedback",
        cpp, queries, qrels, qids, base_pt, base_nd, v3, prf2, rm3)

    # ---- Exp 4: KL-divergence feedback-term selection ----
    v4 = {}
    for fd in (30, 50, 70):
        for et in (10, 15, 25):
            for ew in (0.10, 0.18):
                v4[f"kl_F{fd}_M{et}_w{ew}"] = lab_run(
                    cpp, queries, method=2, seed_mode=0, feedback_docs=fd, feedback_terms=et,
                    expansion_weight=ew, support_frac=0.15)
    results["exp4_kl"] = evaluate_experiment(
        "EXP 4  KL-divergence feedback-term selection",
        cpp, queries, qrels, qids, base_pt, base_nd, v4, prf2, rm3)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump({"baseline_ndcg10": base_nd, "baseline_map10": base_mp,
                   "cv_seeds": P.CV_SEEDS, "results": results}, fh, indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
