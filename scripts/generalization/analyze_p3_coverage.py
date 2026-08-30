#!/usr/bin/env python
"""P3 (result-side original-query coverage modulation) analyses for
FINAL_PRF2_ROBUSTNESS_LOG.md: the secondary evidence the headline grid in
robust_rm3_experiments.py does not cover.

  --mode lodo        Leave-one-domain-out gamma-selection stability
                     (plan Section 19), read from an existing
                     runs/generalization/p3_coverage_full.json.
  --mode perquery    Per-query nDCG@10 delta P3 vs the shipped adaptive-RM3
                     fusion, on one dataset (plan Section 16) -- is the TREC
                     cost a few catastrophic topics or diffuse?
  --mode arm         Section-15 table: the modified PRF2 arm STANDALONE
                     (first ranking from prf2_rm3_fusion_score), gamma=0 vs
                     gamma, per dataset. Production decisions use the fusion;
                     this is insight only.

Usage:
  python -m scripts.generalization.analyze_p3_coverage --mode lodo
  python -m scripts.generalization.analyze_p3_coverage --mode perquery --dataset trec-covid-local --gamma 0.25
  python -m scripts.generalization.analyze_p3_coverage --mode arm --gamma 0.25
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from harness.metrics import evaluate_run
from harness.trec_io import read_qrels, read_queries
from submission import retrieve as F

DATA = Path("data/generalization")
INDEX_ROOT = Path("runs/generalization")
INDEX_DIR = {
    "trec-covid-local": "trec_covid_index", "touche-v2": "touche_v2_index",
    "quora": "quora_index", "scifact": "scifact_index", "fiqa": "fiqa_index",
    "nfcorpus": "nfcorpus_index", "arguana": "arguana_index", "scidocs": "scidocs_index",
}
DEPTH = F._FUSION_DEPTH
TREC_GUARDRAIL = -0.003


def _files(name: str):
    ddir = DATA / name
    meta = json.loads((ddir / "meta.json").read_text(encoding="utf-8"))
    loc = meta.get("file_locations", {})
    return (ddir / loc.get("queries.tsv", "queries.tsv"),
            ddir / loc.get("qrels.txt", "qrels.txt"), meta)


def _fusion(cpp, text, gamma):
    p, r = cpp.prf2_rm3_fusion_score(
        text, DEPTH, F._BM25_K1, F._BM25_B,
        F._PRF2_FEEDBACK_DOCS, F._PRF2_EXPANSION_TERMS, F._PRF2_EXPANSION_WEIGHT,
        F._PRF2_SUPPORT_FRAC, True, F._PRF2_RANK_C, True, 0,
        F._RM3_FEEDBACK_DOCS, F._RM3_FEEDBACK_TERMS, F._RM3_LAMBDA_ORIG, F._RM3_MU, 1.0, False, 60.0,
        F._RM3_IDF_WEIGHT, F._RM3_MIN_SUPPORT, F._PRF2_RESCORE_POOL,
        F._RM3_ADAPT_TARGET, 1.0, 0.0, 0.0, 0.0, gamma)
    return p, r


def mode_lodo(_args) -> None:
    d = json.loads((INDEX_ROOT / "p3_coverage_full.json").read_text(encoding="utf-8"))
    pd = d["per_dataset"]
    names = list(pd.keys())
    labels = ["adapt_only", "p3_gamma0.15", "p3_gamma0.25", "p3_gamma0.35", "p3_gamma0.5"]
    show = {"adapt_only": "0.00", "p3_gamma0.15": "0.15", "p3_gamma0.25": "0.25",
            "p3_gamma0.35": "0.35", "p3_gamma0.5": "0.50"}

    def gain(n, g):
        return pd[n]["aggregate"][g]["ndcg@10"] - pd[n]["aggregate"]["bm25"]["ndcg@10"]

    def trec_delta(g):
        return (pd["trec-covid-local"]["aggregate"][g]["ndcg@10"]
                - pd["trec-covid-local"]["aggregate"]["adapt_only"]["ndcg@10"])

    print(f"{'held-out':18s} {'best gamma (other 7)':20s} {'held-out delta vs g=0':>22s}")
    for ho in names:
        others = [n for n in names if n != ho]
        feasible = [g for g in labels
                    if ho == "trec-covid-local" or trec_delta(g) >= TREC_GUARDRAIL]
        best = max(feasible, key=lambda g: statistics.mean(gain(n, g) for n in others))
        note = "" if ho != "trec-covid-local" else "   (TREC guardrail N/A held out)"
        print(f"{ho:18s} {show[best]:20s} {gain(ho, best) - gain(ho, 'adapt_only'):>+22.5f}{note}")
    print("\nguardrail-feasible gammas (TREC in-sample):",
          [show[g] for g in labels if trec_delta(g) >= TREC_GUARDRAIL])
    for g in labels:
        ms = [gain(n, g) for n in names]
        print(f"  gamma {show[g]}: mean {statistics.mean(ms):+.5f}  worst {min(ms):+.5f}  "
              f"trec {trec_delta(g):+.5f}  +dom {sum(x > 1e-9 for x in ms)}")


def mode_perquery(args) -> None:
    qp, qr, _meta = _files(args.dataset)
    F.load_index(str(INDEX_ROOT / INDEX_DIR[args.dataset]))
    cpp = F._INDEX._cpp
    qrels = read_qrels(str(qr))
    base, cand = {}, {}
    for qid, text in read_queries(str(qp)):
        if qid not in qrels:
            continue
        p0, r0 = _fusion(cpp, text, 0.0)
        pg, rg = _fusion(cpp, text, args.gamma)
        base[qid] = F._rrf_fuse(p0, r0, 10)
        cand[qid] = F._rrf_fuse(pg, rg, 10)
    eb = evaluate_run(base, qrels, k=10)["per_query"]
    ec = evaluate_run(cand, qrels, k=10)["per_query"]
    deltas = sorted((ec[q]["ndcg@10"] - eb[q]["ndcg@10"], q) for q in base)
    print(f"{args.dataset}  gamma={args.gamma}  n={len(deltas)}  "
          f"mean {statistics.mean(x for x, _ in deltas):+.5f}  "
          f"helped {sum(x > 1e-9 for x, _ in deltas)}  hurt {sum(x < -1e-9 for x, _ in deltas)}  "
          f"unchanged {sum(abs(x) <= 1e-9 for x, _ in deltas)}")
    print("  worst:", [(round(x, 3), q) for x, q in deltas[:8]])
    print("  best :", [(round(x, 3), q) for x, q in deltas[-8:]])


def mode_arm(args) -> None:
    names = args.datasets.split(",")
    print(f"{'dataset':16s} {'BM25':>8s} {'PRF2':>8s} {'PRF2*':>8s} {'d*-PRF2':>9s}")
    for name in names:
        qp, qr, _meta = _files(name)
        F.load_index(str(INDEX_ROOT / INDEX_DIR[name]))
        cpp = F._INDEX._cpp
        qrels = read_qrels(str(qr))
        b, p0, pg = {}, {}, {}
        for qid, text in read_queries(str(qp)):
            if qid not in qrels:
                continue
            b[qid] = cpp.bm25_score(text, 10, F._BM25_K1, F._BM25_B)
            p0[qid] = _fusion(cpp, text, 0.0)[0][:10]
            pg[qid] = _fusion(cpp, text, args.gamma)[0][:10]
        eb = evaluate_run(b, qrels, k=10)["aggregate"]["ndcg@10"]
        e0 = evaluate_run(p0, qrels, k=10)["aggregate"]["ndcg@10"]
        eg = evaluate_run(pg, qrels, k=10)["aggregate"]["ndcg@10"]
        print(f"{name:16s} {eb:8.5f} {e0:8.5f} {eg:8.5f} {eg - e0:+9.5f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", required=True, choices=["lodo", "perquery", "arm"])
    ap.add_argument("--dataset", default="trec-covid-local")
    ap.add_argument("--datasets",
                    default="trec-covid-local,touche-v2,scifact,fiqa,nfcorpus,arguana,scidocs")
    ap.add_argument("--gamma", type=float, default=0.25)
    args = ap.parse_args()
    {"lodo": mode_lodo, "perquery": mode_perquery, "arm": mode_arm}[args.mode](args)


if __name__ == "__main__":
    main()
