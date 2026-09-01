#!/usr/bin/env python
"""LEAD SELECTIVE-GATING campaign -- Phases C-F: trust-region / coverage /
decay / low-capacity gate, with leave-one-dataset-out validation.

Architecture: --stage cache runs ONE production fusion pass per query and
stores the three arm rankings + every lead candidate's (production bonus,
raw bonus, repeat bit). Every gate policy in --stage eval is then a pure
re-rank over that cache (sub-ms), so a full LODO sweep is seconds.

Policies (--policies, comma-sep; parameterised ones sweep a grid):
  off                 B0 (no bonus)                      -- lower anchor
  leadi5              production bonus as-is             -- must reproduce campaign
  rankcap             bonus only if B0-fused rank <= R   R in {10,15,20,30,50,100}
  cov                 bonus only if raw coverage >= T    T in {.15..'.50}
  decay               bonus * exp(-(rank-1)/TAU)         TAU in {5,10,20,40}
  repeat              bonus only where the repeat bit is set (else raw bonus)
  covrep              bonus only if coverage>=T AND repeat bit set
  covdecay            cov>=T gate, then exp rank decay

  python -m scripts.quality.lead_gate --stage cache
  python -m scripts.quality.lead_gate --stage eval --policies off,leadi5,rankcap,cov,decay,repeat,covrep
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from harness.metrics import ndcg_at_k
from harness.trec_io import read_qrels, read_queries
from scripts.quality.noprf2 import INDEX_ROOT, INDEX_DIR, SHORT, PW
from scripts.quality.lead_oracle import _files, _fuse_full, _prod_fusion, DS, BEIR7, G_REP
from submission import retrieve as R
import submission.custom_scorer as CS

CACHE = Path("runs/quality/leadgate")
LEAD_BONUS = 0.003


def stage_cache(datasets):
    R._LEAD_BONUS = LEAD_BONUS
    R._LEAD_TF_MODE = "repeat_sqrt2"
    R._LEAD_UPSTREAM_W = 0.0
    CACHE.mkdir(parents=True, exist_ok=True)
    for n in datasets:
        qp, qr = _files(n)
        qrels = read_qrels(str(qr))
        queries = [(qid, t) for qid, t in read_queries(str(qp)) if qid in qrels]
        R.load_index(str(INDEX_ROOT / INDEX_DIR[n]))
        assert R._LEAD_CPP_READY, n
        cpp = R._INDEX._cpp
        out = {}
        for qid, text in queries:
            prf, rm3, bm25 = _prod_fusion(text)
            rec = {"prf": [d for d, _ in prf], "rm3": [d for d, _ in rm3],
                   "bm25": [d for d, _ in bm25], "qlen": len(cpp.analyze(text)), "cand": {}}
            if prf or rm3:
                qid_idf, qmass = R._lead_query_ctx(text)
                q_ids = list(qid_idf.keys())
                q_idf = [qid_idf[j] for j in q_ids]
                if qmass > 0.0 and q_ids:
                    cand = {d for d, _ in prf} | {d for d, _ in rm3} | {d for d, _ in bm25}
                    cl = list(cand)
                    bp = cpp.lead_bonuses(cl, q_ids, q_idf, LEAD_BONUS / qmass, G_REP)
                    br = cpp.lead_bonuses(cl, q_ids, q_idf, LEAD_BONUS / qmass, 1.0)
                    for d, p, r in zip(cl, bp, br):
                        if p or r:
                            rec["cand"][d] = [p, r, 1 if p > r + 1e-15 else 0]
            out[qid] = rec
        (CACHE / f"{n}.json").write_text(json.dumps(out), encoding="utf-8")
        print(f"[{n:18s}] {len(out)} q  {(CACHE/f'{n}.json').stat().st_size/1e6:.1f} MB", flush=True)


def _rrf_scores(rec):
    """B0 fused dict (ext_id -> RRF score), matching retrieve._rrf_fuse."""
    c = R._FUSION_C
    f = {}
    for rank, d in enumerate(rec["bm25"], 1):
        f[d] = f.get(d, 0.0) + R._FUSION_W_BM25 / (c + rank)
    for rank, d in enumerate(rec["prf"], 1):
        f[d] = f.get(d, 0.0) + R._FUSION_W_PRF2 / (c + rank)
    for rank, d in enumerate(rec["rm3"], 1):
        f[d] = f.get(d, 0.0) + R._FUSION_W_RM3 / (c + rank)
    return f


def _qfeat(rec, f):
    """Query-local lead features (user's step E), from the cached pool."""
    order = sorted(f.items(), key=lambda kv: (-kv[1], kv[0]))
    top10 = [d for d, _ in order[:10]]
    top20 = [d for d, _ in order[:20]]
    covs = sorted((rb / LEAD_BONUS for _, rb, _ in rec["cand"].values()), reverse=True)
    covs = [c for c in covs if c > 0]
    maxcov = covs[0] if covs else 0.0
    sep = (covs[0] - covs[1]) if len(covs) >= 2 else maxcov
    hit10 = sum(1 for d in top10 if d in rec["cand"] and rec["cand"][d][1] > 0) / max(1, len(top10))
    hit20 = sum(1 for d in top20 if d in rec["cand"] and rec["cand"][d][1] > 0) / max(1, len(top20))
    nstrong = sum(1 for c in covs if c >= 0.5)
    return dict(maxcov=maxcov, sep=sep, hit10=hit10, hit20=hit20, nstrong=nstrong,
               combo=(1.0 if (hit20 >= 0.30 and maxcov >= 0.40) else 0.0))


def _apply(rec, policy, param):
    """Return top-10 ext-id list under `policy`."""
    f = _rrf_scores(rec)
    if not f:
        return [d for d in rec["bm25"][:10]]
    cand = rec["cand"]
    if policy != "off" and cand:
        order = sorted(f.items(), key=lambda kv: (-kv[1], kv[0]))
        b0rank = {d: i + 1 for i, (d, _) in enumerate(order)}
        qg = None
        if policy.startswith("q"):
            qf = _qfeat(rec, f)
            feat = {"qmaxcov": "maxcov", "qsep": "sep", "qhit10": "hit10", "qhit20": "hit20",
                    "qnstrong": "nstrong", "qcombo": "combo"}[policy]
            qg = qf[feat] >= param  # apply the full LEADI5 bonus iff gate open
        for d, (pb, rb, rep) in cand.items():
            if d not in f:
                continue
            r = b0rank[d]
            cov = rb / LEAD_BONUS
            if qg is not None:
                add = pb if qg else 0.0
            elif policy == "leadi5":
                add = pb
            elif policy == "rankcap":
                add = pb if r <= param else 0.0
            elif policy == "cov":
                add = pb if cov >= param else 0.0
            elif policy == "decay":
                add = pb * math.exp(-(r - 1) / param)
            elif policy == "repeat":
                add = pb if rep else 0.0
            elif policy == "covrep":
                add = pb if (cov >= param and rep) else 0.0
            elif policy == "covramp":
                # soft coverage gate: full bonus at cov>=1, linear ramp to 0 at cov<=param
                add = pb * max(0.0, min(1.0, (cov - param) / max(1e-9, 1.0 - param)))
            elif policy == "covpow":
                add = pb * (cov ** param)  # param = gamma
            elif policy == "covdecay":
                add = pb * math.exp(-(r - 1) / 20.0) if cov >= param else 0.0
            else:
                add = pb
            f[d] += add
    return [d for d, _ in sorted(f.items(), key=lambda kv: (-kv[1], kv[0]))[:10]]


GRID = {
    "off": [None], "leadi5": [None], "repeat": [None],
    "rankcap": [10, 15, 20, 30, 50, 100],
    "cov": [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55],
    "decay": [5.0, 10.0, 20.0, 40.0],
    "covrep": [0.15, 0.20, 0.25, 0.30, 0.40],
    "covramp": [0.0, 0.10, 0.20, 0.30, 0.40],
    "covpow": [0.5, 1.0, 1.5, 2.0, 3.0],
    "covdecay": [0.15, 0.20, 0.25, 0.30],
    "qmaxcov": [0.3, 0.4, 0.5, 0.6, 0.7],
    "qsep": [0.05, 0.10, 0.15, 0.20, 0.30],
    "qhit10": [0.15, 0.20, 0.25, 0.30, 0.40],
    "qhit20": [0.20, 0.25, 0.30, 0.35, 0.40, 0.45],
    "qnstrong": [1, 2, 3],
    "qcombo": [1.0],
}


def stage_eval(datasets, policies):
    caches = {n: json.loads((CACHE / f"{n}.json").read_text()) for n in datasets}
    qrels = {n: read_qrels(str(_files(n)[1])) for n in datasets}
    # score every (policy,param) on every dataset
    tbl = {}  # (policy,param) -> {ds -> mean ndcg}
    perq = {}  # (policy,param) -> {ds -> {qid -> ndcg}}
    for pol in policies:
        for param in GRID[pol]:
            key = (pol, param)
            tbl[key] = {}
            perq[key] = {}
            for n in datasets:
                c = caches[n]
                qd = {}
                for qid, rec in c.items():
                    if qid not in qrels[n]:
                        continue
                    top = _apply(rec, pol, param)
                    qd[qid] = ndcg_at_k(top, qrels[n][qid], k=10)
                tbl[key][n] = statistics.mean(qd.values()) if qd else 0.0
                perq[key][n] = qd

    beir = [n for n in datasets if n in BEIR7]
    wk = [n for n in beir if PW.get(n, 0) > 0]
    wsum = sum(PW[n] for n in wk) or 1.0

    def proxy(row):
        return sum(PW[n] * row[n] for n in wk) / wsum

    def eqavg(row, keys):
        return statistics.mean(row[n] for n in keys)

    base = tbl[("leadi5", None)]
    b0 = tbl[("off", None)]
    print(f"\n{'policy':16s} " + " ".join(f"{SHORT[n][:7]:>7s}" for n in datasets)
          + f" {'proxy':>7s} {'eq7':>7s} {'eq9':>7s} {'ΔL5eq7':>8s} {'ΔB0eq7':>8s}")
    for pol in policies:
        for param in GRID[pol]:
            row = tbl[(pol, param)]
            nm = pol if param is None else f"{pol}:{param}"
            d5 = eqavg(row, beir) - eqavg(base, beir)
            db = eqavg(row, beir) - eqavg(b0, beir)
            print(f"{nm:16s} " + " ".join(f"{row[n]:7.4f}" for n in datasets)
                  + f" {proxy(row):7.4f} {eqavg(row, beir):7.4f} {eqavg(row, datasets):7.4f}"
                  + f" {d5:+8.4f} {db:+8.4f}")

    # ---- LODO for each parameterised policy ----
    print("\n=== leave-one-dataset-out (select param on BEIR-6 by eq-avg, score held-out) ===")
    print(f"{'policy':12s} {'heldout-eq7':>12s} {'ΔL5':>9s} {'ΔB0':>9s}   per-fold param (held-out ds -> chosen)")
    for pol in policies:
        if pol in ("off", "leadi5", "repeat") or len(GRID[pol]) < 2:
            continue
        held_scores, chosen = [], []
        for hold in beir:
            train = [n for n in beir if n != hold]
            best_p, best_v = None, -1.0
            for param in GRID[pol]:
                v = statistics.mean(tbl[(pol, param)][n] for n in train)
                if v > best_v:
                    best_v, best_p = v, param
            held_scores.append(tbl[(pol, best_p)][hold])
            chosen.append(f"{SHORT[hold][:4]}->{best_p}")
        h = statistics.mean(held_scores)
        l5h = statistics.mean(base[n] for n in beir)
        b0h = statistics.mean(b0[n] for n in beir)
        print(f"{pol:12s} {h:12.4f} {h - l5h:+9.4f} {h - b0h:+9.4f}   " + "  ".join(chosen))

    Path("runs/quality").mkdir(parents=True, exist_ok=True)
    Path("runs/quality/lead_gate.json").write_text(json.dumps(
        {f"{p}:{q}": tbl[(p, q)] for (p, q) in tbl}, indent=1) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["cache", "eval"])
    ap.add_argument("--datasets", default=",".join(DS))
    ap.add_argument("--policies", default="off,leadi5,rankcap,cov,decay,repeat,covrep,covramp,covpow")
    a = ap.parse_args()
    ds = [x for x in a.datasets.split(",") if x]
    if a.stage == "cache":
        stage_cache(ds)
    else:
        stage_eval(ds, [p for p in a.policies.split(",") if p])


if __name__ == "__main__":
    main()
