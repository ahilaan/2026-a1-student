#!/usr/bin/env python
"""
scripts/codex_fusion2.py — refine the shipped-PRF ⊕ fixed-RM3 fusion.
Compares RRF (c sweep), z-score linear fusion, and near-tie-only reranking
(README §9.4), all under repeated nested topic CV, and does a small joint
RM3-parameter check. Builds each base run once.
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

SHIP = P.SHIP
DEPTH = 100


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


def zfuse(prf, rm3, queries, a, k=10):
    out = {}
    for qid, _ in queries:
        def z(run):
            ss = [s for _, s in run[qid]]
            if not ss:
                return {}
            m = statistics.mean(ss)
            sd = statistics.pstdev(ss) or 1.0
            return {d: (s - m) / sd for d, s in run[qid]}
        zp, zr = z(prf), z(rm3)
        docs = set(zp) | set(zr)
        lo_p = min(zp.values()) - 1.0 if zp else 0.0
        lo_r = min(zr.values()) - 1.0 if zr else 0.0
        agg = {d: zp.get(d, lo_p) + a * zr.get(d, lo_r) for d in docs}
        out[qid] = sorted(agg.items(), key=lambda x: (-x[1], x[0]))[:k]
    return out


def rrf(prf, rm3, queries, w, c, k=10):
    out = {}
    for qid, _ in queries:
        agg = {}
        for rank, (d, _s) in enumerate(prf[qid], 1):
            agg[d] = agg.get(d, 0.0) + 1.0 / (c + rank)
        for rank, (d, _s) in enumerate(rm3[qid], 1):
            agg[d] = agg.get(d, 0.0) + w / (c + rank)
        out[qid] = sorted(agg.items(), key=lambda x: (-x[1], x[0]))[:k]
    return out


def neartie(prf, rm3, queries, margin, k=10):
    """Keep PRF order; only reorder a contiguous run of docs whose PRF
    scores are within `margin` (relative to the top PRF score) using RM3
    rank as the key."""
    out = {}
    for qid, _ in queries:
        pl = prf[qid][:max(k * 3, 30)]
        if not pl:
            out[qid] = []
            continue
        top = pl[0][1] or 1.0
        rm_rank = {d: i for i, (d, _s) in enumerate(rm3[qid])}
        big = len(rm3[qid]) + 1
        order = []
        i = 0
        while i < len(pl):
            j = i
            while j + 1 < len(pl) and (pl[i][1] - pl[j + 1][1]) / abs(top) <= margin:
                j += 1
            grp = pl[i:j + 1]
            grp.sort(key=lambda ds: (rm_rank.get(ds[0], big), ds[0]))
            order.extend(grp)
            i = j + 1
        out[qid] = [(d, -rank) for rank, (d, _s) in enumerate(order[:k])]
    return out


def ncv(pt_by_key, base, qids, keys):
    fd, fm, picks = [], [], []
    for seed in P.CV_SEEDS:
        folds = P._folds(qids, seed, 5)
        for held in folds:
            train = [q for f in folds if f is not held for q in f]
            bk = max(keys, key=lambda kk: mean_(pt_by_key[kk], train))
            picks.append(bk)
            fd.append(mean_(pt_by_key[bk], held) - mean_(base, held))
            fm.append(mean_(pt_by_key[bk], held, "map10") - mean_(base, held, "map10"))
    return {
        "mean_delta_ndcg10": statistics.mean(fd), "median_delta_ndcg10": statistics.median(fd),
        "min_fold": min(fd), "pos_frac": sum(1 for d in fd if d > 1e-9) / len(fd),
        "mean_delta_map10": statistics.mean(fm), "map_pos_frac": sum(1 for d in fm if d > 1e-9) / len(fm),
        "picks": Counter(str(k) for k in picks).most_common(5),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "runs", "codex_audit", "fusion2.json"))
    args = ap.parse_args()

    cpp, _ = P.build_or_load_index("stopwords+stem")
    queries = read_queries(P.FULL_QUERIES)
    qrels = read_qrels(P.FULL_QRELS)
    qids = [q for q, _ in queries]
    base = P.frozen_baseline_per_topic(cpp)
    bnd, bmp = mean_(base, qids), mean_(base, qids, "map10")
    print(f"baseline nDCG@10={bnd:.4f} MAP@10={bmp:.4f}\n")

    prf = {qid: cpp.prf_score(t, DEPTH, SHIP["k1"], SHIP["b"], SHIP["feedback_docs"],
                              SHIP["expansion_terms"], SHIP["expansion_weight"]) for qid, t in queries}

    # a few RM3 configs to check fusion isn't sensitive to the exact params
    rm3_cfgs = {
        "F50M15": dict(feedback_docs=50, feedback_terms=15, idf_weight=0.5, lambda_orig=0.5, min_support=0.15, mu=1000.0),
        "F60M15": dict(feedback_docs=60, feedback_terms=15, idf_weight=0.5, lambda_orig=0.5, min_support=0.2, mu=1000.0),
        "F50M20i0": dict(feedback_docs=50, feedback_terms=20, idf_weight=0.0, lambda_orig=0.5, min_support=0.15, mu=1000.0),
    }
    results = {}
    for name, c in rm3_cfgs.items():
        rm3 = {qid: cpp.rm3_score(t, DEPTH, SHIP["k1"], SHIP["b"], c["feedback_docs"], c["feedback_terms"],
                                  c["lambda_orig"], c["mu"], 1.0, False, 60.0, c["idf_weight"], c["min_support"])
               for qid, t in queries}

        rrf_keys, rrf_pt = [], {}
        for w, cc in itertools.product([0.4, 0.5, 0.6, 0.7, 0.8], [40.0, 60.0, 80.0]):
            k = ("rrf", w, cc)
            rrf_pt[k] = per_topic(rrf(prf, rm3, queries, w, cc), qrels)
            rrf_keys.append(k)
        z_keys, z_pt = [], {}
        for a in [0.2, 0.35, 0.5, 0.65, 0.8]:
            k = ("z", a)
            z_pt[k] = per_topic(zfuse(prf, rm3, queries, a), qrels)
            z_keys.append(k)
        nt_keys, nt_pt = [], {}
        for mgn in [0.02, 0.05, 0.1, 0.2]:
            k = ("nt", mgn)
            nt_pt[k] = per_topic(neartie(prf, rm3, queries, mgn), qrels)
            nt_keys.append(k)

        all_pt = {**rrf_pt, **z_pt, **nt_pt}
        best_full = max(all_pt, key=lambda kk: mean_(all_pt[kk], qids))
        print(f"[{name}] {c}")
        print(f"  best full-dev: {best_full}  nDCG={mean_(all_pt[best_full], qids):.4f}"
              f" ({mean_(all_pt[best_full], qids)-bnd:+.4f})  MAP={mean_(all_pt[best_full], qids,'map10'):.4f}")
        for label, keys, pts in (("RRF", rrf_keys, rrf_pt), ("z-score", z_keys, z_pt), ("near-tie", nt_keys, nt_pt)):
            cv = ncv(pts, base, qids, keys)
            print(f"  {label:9s} CV: mean dNDCG={cv['mean_delta_ndcg10']:+.4f} median={cv['median_delta_ndcg10']:+.4f}"
                  f" min={cv['min_fold']:+.4f} pos={cv['pos_frac']:.2f}  dMAP={cv['mean_delta_map10']:+.4f}"
                  f"  picks={cv['picks'][:2]}")
        results[name] = {
            "cfg": c,
            "best_full": {"key": str(best_full), "ndcg10": mean_(all_pt[best_full], qids),
                          "map10": mean_(all_pt[best_full], qids, "map10")},
            "rrf_cv": ncv(rrf_pt, base, qids, rrf_keys),
            "z_cv": ncv(z_pt, base, qids, z_keys),
            "nt_cv": ncv(nt_pt, base, qids, nt_keys),
        }
        print()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump({"baseline_ndcg10": bnd, "baseline_map10": bmp, "results": results}, fh, indent=2)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
