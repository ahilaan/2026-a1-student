#!/usr/bin/env python
"""CROSS_DATASET_SCORE_MAXIMIZATION_ENDGAME harness.

Two stages, so the expensive retrieval is paid once:

  --stage cache    Per dataset, per query: retrieve and cache the top-N doc
                   ID lists for BM25, PRF2 (frozen arm, p_cov_gamma=0), PRF2*
                   (shipped arm, p_cov_gamma=0.25) and adaptive RM3. Writes
                   runs/generalization/portfolio_cache/<ds>.json (gitignored).
                   RM3 is independent of p_cov_gamma so only one fusion call
                   per query is needed (plus one bm25_score call).

  --stage eval     Pure rank-list arithmetic over the cache: the A0-A6
                   portfolio, arm-weight grid, RRF c/depth grid. No retrieval.
                   Writes runs/generalization/portfolio_<name>.json + prints
                   the master table (nDCG@10 / MAP@10, deltas vs BM25 and vs
                   current production, weighted proxy score, catastrophic
                   counts).

One global parameter set, no dataset-name branching. Selection uses the
plan's competition weights (Section 7), reported alongside mean/median/worst
domain delta.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from harness.metrics import evaluate_run
from harness.trec_io import read_qrels, read_queries
from submission import retrieve as F

DATA = Path("data/generalization")
INDEX_ROOT = Path("runs/generalization")
CACHE = INDEX_ROOT / "portfolio_cache"
CACHE_N = 200

INDEX_DIR = {
    "trec-covid-local": "trec_covid_index", "touche-v2": "touche_v2_index",
    "quora": "quora_index", "scifact": "scifact_index", "fiqa": "fiqa_index",
    "nfcorpus": "nfcorpus_index", "arguana": "arguana_index", "scidocs": "scidocs_index",
}
ALL_DS = list(INDEX_DIR)

# plan Section 7 competition selection weights (proxy for a sparse/ad-hoc
# private evaluator); used for candidate comparison only, not "truth".
PROXY_W = {
    "trec-covid-local": 0.20, "touche-v2": 0.20, "fiqa": 0.20, "scifact": 0.15,
    "scidocs": 0.10, "nfcorpus": 0.05, "arguana": 0.05, "quora": 0.05,
}


def _files(name: str):
    ddir = DATA / name
    meta = json.loads((ddir / "meta.json").read_text(encoding="utf-8"))
    loc = meta.get("file_locations", {})
    return (ddir / loc.get("queries.tsv", "queries.tsv"),
            ddir / loc.get("qrels.txt", "qrels.txt"), meta)


# ---------------------------------------------------------------- stage: cache
# The unsuffixed cache is the ORIGINAL BM25 tuning (k1=2.4, b=0.6) -- a fixed
# literal, NOT F._BM25_K1 (which the student-competition branch changes to
# 1.8; keying the filename off a mutable module constant silently loads the
# wrong cache on that branch).
_BASE_K1, _BASE_B = 2.4, 0.6


def _cache_path(name: str, k1: float, b: float) -> Path:
    if (k1, b) == (_BASE_K1, _BASE_B):
        return CACHE / f"{name}.json"
    return CACHE / f"{name}__k{k1}_b{b}.json"


def build_cache(names: list[str], k1: float, b: float) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    for name in names:
        qp, qr, _meta = _files(name)
        F.load_index(str(INDEX_ROOT / INDEX_DIR[name]))
        cpp = F._INDEX._cpp
        qrels = read_qrels(str(qr))
        out: dict[str, dict] = {}
        t0 = time.perf_counter()
        n = 0
        for qid, text in read_queries(str(qp)):
            if qid not in qrels:
                continue
            bm25 = [d for d, _s in cpp.bm25_score(text, CACHE_N, k1, b)]
            p_raw, rm3 = cpp.prf2_rm3_fusion_score(
                text, CACHE_N, k1, b,
                F._PRF2_FEEDBACK_DOCS, F._PRF2_EXPANSION_TERMS, F._PRF2_EXPANSION_WEIGHT,
                F._PRF2_SUPPORT_FRAC, True, F._PRF2_RANK_C, True, 0,
                F._RM3_FEEDBACK_DOCS, F._RM3_FEEDBACK_TERMS, F._RM3_LAMBDA_ORIG, F._RM3_MU, 1.0,
                False, 60.0, F._RM3_IDF_WEIGHT, F._RM3_MIN_SUPPORT, F._PRF2_RESCORE_POOL,
                F._RM3_ADAPT_TARGET, 1.0, 0.0, 0.0, 0.0, 0.0)
            p_p3, _rm3b = cpp.prf2_rm3_fusion_score(
                text, CACHE_N, k1, b,
                F._PRF2_FEEDBACK_DOCS, F._PRF2_EXPANSION_TERMS, F._PRF2_EXPANSION_WEIGHT,
                F._PRF2_SUPPORT_FRAC, True, F._PRF2_RANK_C, True, 0,
                F._RM3_FEEDBACK_DOCS, F._RM3_FEEDBACK_TERMS, F._RM3_LAMBDA_ORIG, F._RM3_MU, 1.0,
                False, 60.0, F._RM3_IDF_WEIGHT, F._RM3_MIN_SUPPORT, F._PRF2_RESCORE_POOL,
                F._RM3_ADAPT_TARGET, 1.0, 0.0, 0.0, 0.0, F._PRF2_COV_GAMMA)
            out[qid] = {
                "bm25": bm25,
                "prf2": [d for d, _s in p_raw],
                "prf2p3": [d for d, _s in p_p3],
                "rm3": [d for d, _s in rm3],
            }
            n += 1
        p = _cache_path(name, k1, b)
        p.write_text(json.dumps(out), encoding="utf-8")
        print(f"[{name}] cached {n} q (k1={k1}, b={b}) in {time.perf_counter() - t0:.1f}s "
              f"-> {p.name} {p.stat().st_size / 1e6:.1f} MB", flush=True)


# ----------------------------------------------------------------- stage: eval
def rrf(rankings: list[tuple[list[str], float]], c: float, depth: int, k: int = 10):
    """rankings = [(ranked_ids, weight), ...]; standard RRF, doc-id tiebreak."""
    agg: dict[str, float] = {}
    for ids, w in rankings:
        if w == 0.0:
            continue
        for r, d in enumerate(ids[:depth], start=1):
            agg[d] = agg.get(d, 0.0) + w / (c + r)
    return sorted(agg.items(), key=lambda x: (-x[1], x[0]))[:k]


def load_cache(name: str, k1: float = None, b: float = None) -> dict:
    k1 = _BASE_K1 if k1 is None else k1
    b = _BASE_B if b is None else b
    return json.loads(_cache_path(name, k1, b).read_text(encoding="utf-8"))


def eval_candidate(cache: dict, qrels: dict, arms: dict, c: float, depth: int):
    """arms: {'bm25': w, 'prf2': w, 'prf2p3': w, 'rm3': w} (0 = off)."""
    run = {}
    for qid, r in cache.items():
        if qid not in qrels:
            continue
        rk = [(r[a], w) for a, w in arms.items() if w and a in r]
        if not rk:
            run[qid] = []
            continue
        if len(rk) == 1:
            run[qid] = [(d, 1.0 / (60 + i)) for i, d in enumerate(rk[0][0][:10], 1)]
        else:
            run[qid] = rrf(rk, c, depth)
    ev = evaluate_run(run, qrels, k=10)
    return ev


def per_query_deltas(ev_cand, ev_base, qids):
    ds = [ev_cand["per_query"][q]["ndcg@10"] - ev_base["per_query"][q]["ndcg@10"] for q in qids]
    o = sorted(ds)
    return {
        "le05": sum(x <= -0.05 for x in ds), "le10": sum(x <= -0.10 for x in ds),
        "le20": sum(x <= -0.20 for x in ds),
        "p10": round(o[max(0, int(0.10 * (len(o) - 1)))], 4) if o else 0.0,
        "worst": round(min(ds), 4) if ds else 0.0,
    }


PORTFOLIO = {
    "A0_bm25": {"bm25": 1.0},
    "A1_prf2": {"prf2p3": 1.0},
    "A2_rm3": {"rm3": 1.0},
    "A3_current": {"prf2p3": 1.0, "rm3": 0.4},
    "A4_bm25_prf2": {"bm25": 1.0, "prf2p3": 1.0},
    "A5_bm25_rm3": {"bm25": 1.0, "rm3": 0.4},
    "A6_bm25_prf2_rm3": {"bm25": 1.0, "prf2p3": 1.0, "rm3": 0.4},
    "A1raw_prf2": {"prf2": 1.0},
    "A3raw_current": {"prf2": 1.0, "rm3": 0.4},
}


def run_eval(names: list[str], candidates: dict, c: float, depth: int, out_path: Path,
             k1: float = None, b: float = None) -> None:
    caches = {n: load_cache(n, k1, b) for n in names}
    qrels = {n: read_qrels(str(_files(n)[1])) for n in names}
    evs: dict[str, dict[str, dict]] = {n: {} for n in names}
    for n in names:
        qids = [q for q in caches[n] if q in qrels[n]]
        evs[n]["_qids"] = qids
        evs[n]["bm25"] = eval_candidate(caches[n], qrels[n], {"bm25": 1.0}, c, depth)
        for lbl, arms in candidates.items():
            evs[n][lbl] = eval_candidate(caches[n], qrels[n], arms, c, depth)

    per_dataset = {}
    for n in names:
        qids = evs[n]["_qids"]
        bm = evs[n]["bm25"]["aggregate"]
        row = {"n": len(qids), "bm25_ndcg": round(bm["ndcg@10"], 5), "bm25_map": round(bm["map@10"], 5),
               "cand": {}}
        for lbl in candidates:
            a = evs[n][lbl]["aggregate"]
            row["cand"][lbl] = {
                "ndcg@10": round(a["ndcg@10"], 5), "map@10": round(a["map@10"], 5),
                "d_bm25": round(a["ndcg@10"] - bm["ndcg@10"], 5),
                "cat_vs_bm25": per_query_deltas(evs[n][lbl], evs[n]["bm25"], qids),
            }
        per_dataset[n] = row

    cur = next((l for l in ("A3_current", "b0.0_p1.0_r0.4", "current") if l in candidates), None)
    summary = {}
    for lbl in candidates:
        d_bm = {n: per_dataset[n]["cand"][lbl]["d_bm25"] for n in names}
        d_cur = ({n: round(per_dataset[n]["cand"][lbl]["ndcg@10"]
                           - per_dataset[n]["cand"][cur]["ndcg@10"], 5) for n in names}
                 if cur else {})
        proxy = sum(PROXY_W.get(n, 0.0) * per_dataset[n]["cand"][lbl]["ndcg@10"] for n in names) \
            / sum(PROXY_W.get(n, 0.0) for n in names)
        proxy_d_bm = sum(PROXY_W.get(n, 0.0) * d_bm[n] for n in names) \
            / sum(PROXY_W.get(n, 0.0) for n in names)
        gains = list(d_bm.values())
        summary[lbl] = {
            "proxy_ndcg": round(proxy, 5),
            "proxy_delta_vs_bm25": round(proxy_d_bm, 5),
            "mean_d_bm25": round(statistics.mean(gains), 5),
            "median_d_bm25": round(statistics.median(gains), 5),
            "worst_d_bm25": round(min(gains), 5),
            "worst_ds": min(d_bm, key=d_bm.get),
            "pos_domains": sum(x > 1e-9 for x in gains),
            "trec": per_dataset["trec-covid-local"]["cand"][lbl]["ndcg@10"] if "trec-covid-local" in names else None,
            "d_vs_current": d_cur,
            "cat20_total": sum(per_dataset[n]["cand"][lbl]["cat_vs_bm25"]["le20"] for n in names),
        }

    out = {"c": c, "depth": depth, "datasets": names, "candidates": candidates,
           "per_dataset": per_dataset, "summary": summary}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")

    ab = "trec-covid-local"
    print(f"\n=== {out_path.name}  (c={c}, depth={depth}) ===")
    hdr = f"{'candidate':20s} " + " ".join(f"{n[:7]:>8s}" for n in names) + \
          f" {'proxyD':>8s} {'meanD':>8s} {'worstD':>8s} {'cat20':>6s}"
    print(hdr)
    for n in names:
        pass
    print(f"{'BM25':20s} " + " ".join(f"{per_dataset[n]['bm25_ndcg']:8.4f}" for n in names))
    for lbl in candidates:
        s = summary[lbl]
        cells = " ".join(f"{per_dataset[n]['cand'][lbl]['ndcg@10']:8.4f}" for n in names)
        print(f"{lbl:20s} {cells} {s['proxy_delta_vs_bm25']:+8.4f} {s['mean_d_bm25']:+8.4f} "
              f"{s['worst_d_bm25']:+8.4f} {s['cat20_total']:6d}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", required=True, choices=["cache", "eval", "bm25sweep", "fullsweep"])
    ap.add_argument("--datasets", default=",".join(ALL_DS))
    ap.add_argument("--which", default="portfolio",
                    help="eval: portfolio | a JSON file of {label: arms} | armgrid | cdepth")
    ap.add_argument("--c", type=float, default=F._FUSION_C)
    ap.add_argument("--depth", type=int, default=F._FUSION_DEPTH)
    ap.add_argument("--k1", type=float, default=_BASE_K1)  # the unsuffixed cache
    ap.add_argument("--b", type=float, default=_BASE_B)
    ap.add_argument("--output", type=Path, default=None)
    args = ap.parse_args()
    names = [x for x in args.datasets.split(",") if x]

    if args.stage == "cache":
        build_cache(names, args.k1, args.b)
        return

    if args.stage in ("bm25sweep", "fullsweep"):
        K1S = [0.8, 1.0, 1.2, 1.5, 1.8, 2.1, 2.4]
        BS = [0.3, 0.45, 0.6, 0.75, 0.9]
        res = {}
        for name in names:
            qp, qr, _m = _files(name)
            F.load_index(str(INDEX_ROOT / INDEX_DIR[name]))
            cpp = F._INDEX._cpp
            qrels = read_qrels(str(qr))
            queries = [(q, t) for q, t in read_queries(str(qp)) if q in qrels]
            res[name] = {}
            for k1 in K1S:
                for b in BS:
                    run = {}
                    for qid, text in queries:
                        if args.stage == "bm25sweep":
                            run[qid] = cpp.bm25_score(text, 10, k1, b)
                        else:
                            p, r = cpp.prf2_rm3_fusion_score(
                                text, F._FUSION_DEPTH, k1, b,
                                F._PRF2_FEEDBACK_DOCS, F._PRF2_EXPANSION_TERMS, F._PRF2_EXPANSION_WEIGHT,
                                F._PRF2_SUPPORT_FRAC, True, F._PRF2_RANK_C, True, 0,
                                F._RM3_FEEDBACK_DOCS, F._RM3_FEEDBACK_TERMS, F._RM3_LAMBDA_ORIG, F._RM3_MU, 1.0,
                                False, 60.0, F._RM3_IDF_WEIGHT, F._RM3_MIN_SUPPORT, F._PRF2_RESCORE_POOL,
                                F._RM3_ADAPT_TARGET, 1.0, 0.0, 0.0, 0.0, F._PRF2_COV_GAMMA)
                            run[qid] = F._rrf_fuse(p, r, 10)
                    a = evaluate_run(run, qrels, k=10)["aggregate"]
                    res[name][f"k{k1}_b{b}"] = {"ndcg@10": round(a["ndcg@10"], 5),
                                                "map@10": round(a["map@10"], 5)}
            print(f"[{name}] done", flush=True)
        out = args.output or (INDEX_ROOT / f"portfolio_{args.stage}.json")
        wsum = sum(PROXY_W.values())
        summ = {}
        for cfg in res[names[0]]:
            nd = {n: res[n][cfg]["ndcg@10"] for n in names}
            proxy = sum(PROXY_W.get(n, 0) * nd[n] for n in names) / wsum
            summ[cfg] = {"proxy_ndcg": round(proxy, 5),
                         "trec": nd.get("trec-covid-local"),
                         "per_ds": nd}
        out.write_text(json.dumps({"stage": args.stage, "datasets": names,
                                   "per_dataset": res, "summary": summ}, indent=1) + "\n",
                       encoding="utf-8")
        print(f"\n{'cfg':12s} {'proxy':>8s} {'TREC':>8s} " + " ".join(f"{n[:6]:>7s}" for n in names))
        for cfg, s in sorted(summ.items(), key=lambda x: -x[1]["proxy_ndcg"]):
            print(f"{cfg:12s} {s['proxy_ndcg']:8.4f} {(s['trec'] or 0):8.4f} "
                  + " ".join(f"{s['per_ds'][n]:7.4f}" for n in names))
        return

    if args.which == "portfolio":
        cands = PORTFOLIO
        out = args.output or (INDEX_ROOT / "portfolio_A.json")
    elif args.which == "armgrid":
        cands = {}
        for wb in (0.0, 0.25, 0.5, 0.75, 1.0):
            for wp in (0.0, 0.25, 0.5, 0.75, 1.0):
                for wr in (0.0, 0.2, 0.4, 0.6):
                    if wb == wp == wr == 0.0:
                        continue
                    cands[f"b{wb}_p{wp}_r{wr}"] = {"bm25": wb, "prf2p3": wp, "rm3": wr}
        out = args.output or (INDEX_ROOT / "portfolio_armgrid.json")
    else:
        cands = json.loads(Path(args.which).read_text(encoding="utf-8"))
        out = args.output or (INDEX_ROOT / "portfolio_custom.json")
    run_eval(names, cands, args.c, args.depth, out, args.k1, args.b)


if __name__ == "__main__":
    main()
