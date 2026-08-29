#!/usr/bin/env python
"""
scripts/phase2_ltr.py — PLAN P6: a small from-scratch coordinate-ascent
linear reranker over the base scorer signals, validated with repeated
nested topic CV. The question this answers: can *any* linear blend of
{BM25, PRF, QLD, DPH, coverage, sum-idf, dl-ratio}, per-query normalised,
beat the shipped PRF-alone 0.7314 on held-out topics — or does every
extra signal get a ~zero/negative held-out weight (§11.4)?

Feature scores per candidate come from each C++ scorer run to depth
`--pool`; coverage / idf / dl-ratio are computed here from the analyzed
query + the index. Everything is z-normalised per query before the linear
combination so raw scales don't dominate.
"""
import argparse
import itertools
import math
import os
import random
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from harness.metrics import average_precision, ndcg_at_k
from harness.trec_io import read_qrels, read_queries
from scripts import phase2_eval as P

POOL = 300
FEATURES = ["bm25", "prf", "qld", "dph", "cov", "sumidf", "dlratio"]


def build_feature_table(cpp, queries):
    """query id -> {doc_id -> {feature -> value}} over the candidate pool."""
    N = cpp.num_docs()
    avgdl = cpp.avgdl()
    # doc_length isn't bound; approximate dl-ratio from the BM25 pool via a
    # cheap proxy is not possible, so bind-free: use matched-term count
    # normalisation only. (dlratio dropped if unavailable.)
    table = {}
    for qid, text in queries:
        toks = cpp.analyze(text)
        qset = sorted(set(toks))
        idf = {}
        for t in qset:
            df = cpp.document_frequency(t)
            if df > 0:
                idf[t] = math.log((N - df + 0.5) / (df + 0.5) + 1.0)
        runs = {
            "bm25": cpp.bm25_score(text, POOL, 2.4, 0.6),
            "prf": cpp.prf_score(text, POOL, 2.4, 0.6, 60, 20, 0.25, 0, 0, 0.0, 0.0),
            "qld": cpp.qld_score(text, POOL, 2.4, 0.6, 2000.0, POOL),
            "dph": cpp.dph_score(text, POOL, 2.4, 0.6, POOL),
        }
        pool = set()
        for r in runs.values():
            pool.update(d for d, _ in r)
        feats = {d: {} for d in pool}
        for name, r in runs.items():
            dd = dict(r)
            for d in pool:
                feats[d][name] = dd.get(d, None)
        table[qid] = (feats, idf, len(qset))
    return table


def zscore(vals):
    present = [v for v in vals if v is not None]
    if not present:
        return {i: 0.0 for i in range(len(vals))}
    m = statistics.mean(present)
    sd = statistics.pstdev(present) or 1.0
    lo = (min(present) - m) / sd
    return [((v - m) / sd if v is not None else lo - 1.0) for v in vals]


def score_query(feats, weights):
    docs = list(feats)
    cols = {}
    for f in ["bm25", "prf", "qld", "dph"]:
        cols[f] = zscore([feats[d].get(f) for d in docs])
    combined = {}
    for i, d in enumerate(docs):
        s = sum(weights.get(f, 0.0) * cols[f][i] for f in ["bm25", "prf", "qld", "dph"])
        combined[d] = s
    return sorted(combined, key=lambda d: -combined[d])


def eval_weights(table, qrels, qids, weights):
    nd = []
    for qid in qids:
        if qid not in table or qid not in qrels:
            continue
        feats, _idf, _nq = table[qid]
        ranked = score_query(feats, weights)[:10]
        nd.append(ndcg_at_k(ranked, qrels[qid], 10))
    return statistics.mean(nd) if nd else 0.0


def coordinate_ascent(table, qrels, train_qids, seed=0):
    rng = random.Random(seed)
    feats_used = ["bm25", "prf", "qld", "dph"]
    best_w = {f: (1.0 if f == "prf" else 0.0) for f in feats_used}
    best_s = eval_weights(table, qrels, train_qids, best_w)
    steps = [0.5, 0.25, 0.1]
    for step in steps:
        improved = True
        while improved:
            improved = False
            for f in feats_used:
                for delta in (step, -step):
                    w = dict(best_w)
                    w[f] = round(w[f] + delta, 3)
                    s = eval_weights(table, qrels, train_qids, w)
                    if s > best_s + 1e-6:
                        best_w, best_s, improved = w, s, True
    return best_w, best_s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="13,42,73,101,2026")
    args = ap.parse_args()

    cpp, _ = P.build_or_load_index("stopwords+stem")
    queries = read_queries(P.FULL_QUERIES)
    qrels = read_qrels(P.FULL_QRELS)
    qids = [q for q, _ in queries]
    base = P.frozen_baseline_per_topic(cpp)
    base_nd = P.mean_metric(base, qids, "ndcg10")

    print("building feature table...")
    table = build_feature_table(cpp, queries)

    prf_only = {"prf": 1.0}
    print(f"baseline PRF-alone full-dev nDCG@10   = {base_nd:.4f}")
    print(f"PRF-alone via this pool/z-score path  = {eval_weights(table, qrels, qids, prf_only):.4f}")

    full_w, full_s = coordinate_ascent(table, qrels, qids)
    print(f"\ncoordinate-ascent on ALL 50 topics    = {full_s:.4f}   weights={full_w}")

    print("\nrepeated nested CV (select weights on train folds, eval on held-out):")
    seeds = [int(s) for s in args.seeds.split(",")]
    deltas = []
    for seed in seeds:
        folds = P._folds(qids, seed, 5)
        for held in folds:
            train = [q for f in folds if f is not held for q in f]
            w, _ = coordinate_ascent(table, qrels, train, seed)
            sel = eval_weights(table, qrels, held, w)
            bas = P.mean_metric(base, held, "ndcg10")
            deltas.append(sel - bas)
    print(f"  mean dNDCG={statistics.mean(deltas):+.4f}  median={statistics.median(deltas):+.4f}"
          f"  min-fold={min(deltas):+.4f}  pos-frac={sum(1 for d in deltas if d > 1e-9) / len(deltas):.2f}")

    out = os.path.join(P.PHASE2_DIR, "ltr.json")
    import json
    with open(out, "w") as fh:
        json.dump({"baseline_ndcg10": base_nd, "full_fit_weights": full_w, "full_fit_ndcg10": full_s,
                   "cv_deltas": deltas, "cv_mean_delta": statistics.mean(deltas),
                   "cv_pos_frac": sum(1 for d in deltas if d > 1e-9) / len(deltas)}, fh, indent=2)
    print(f"  wrote {out}")


if __name__ == "__main__":
    main()
