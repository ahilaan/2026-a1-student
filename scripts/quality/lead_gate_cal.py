#!/usr/bin/env python
"""LEADI5 GATE FINAL CALIBRATION (LEADI5_GATE_FINAL_CALIBRATION.md).

NOT a feature search. Validates the one LODO-surviving signal `qhitK` only:
  Phase 0  exact reproduction (ungated + qhit10>=0.4 hard)
  Phase 1  threshold neighborhood {0.3,0.4,0.5} + LODO  (plateau vs lucky point)
  Phase 2  one soft family  m(q)=min(1, qhit10/0.4)  ->  bonus *= m(q)
  Phase 3  depth ablation qhit5 / qhit10 / qhit20 (coarse), LODO

Pure re-rank over the cached fusion pass (scripts/quality/lead_gate.py
--stage cache). Replica verified == real retrieve() elsewhere.

  python -m scripts.quality.lead_gate_cal --stage cache-quora
  python -m scripts.quality.lead_gate_cal --stage cal
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from harness.metrics import ndcg_at_k, average_precision
from harness.trec_io import read_qrels, read_queries
from scripts.quality.noprf2 import INDEX_ROOT, INDEX_DIR, SHORT, PW
from scripts.quality.lead_oracle import _files, _prod_fusion, G_REP
from scripts.quality.lead_gate import CACHE, LEAD_BONUS, _rrf_scores
from submission import retrieve as R

DS10 = ["trec-covid-local", "touche-v2", "scifact", "fiqa", "nfcorpus", "arguana", "scidocs",
        "cranfield", "cacm", "quora"]
BEIR7 = DS10[:7]
CAT = -0.20  # catastrophic nDCG drop vs B0


def cache_quora():
    R._LEAD_BONUS = LEAD_BONUS
    R._LEAD_TF_MODE = "repeat_sqrt2"
    R._LEAD_UPSTREAM_W = 0.0
    n = "quora"
    qp, qr = _files(n)
    qrels = read_qrels(str(qr))
    queries = [(qid, t) for qid, t in read_queries(str(qp)) if qid in qrels]
    R.load_index(str(INDEX_ROOT / INDEX_DIR[n]))
    assert R._LEAD_CPP_READY, "quora lead.bin missing -- run tmp/build_quora_lead.py"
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
    (CACHE / "quora.json").write_text(json.dumps(out), encoding="utf-8")
    print(f"[quora] {len(out)} q  {(CACHE/'quora.json').stat().st_size/1e6:.1f} MB")


def _qhitK(rec, f, K):
    order = sorted(f.items(), key=lambda kv: (-kv[1], kv[0]))[:K]
    if not order:
        return 0.0
    return sum(1 for d, _ in order if d in rec["cand"] and rec["cand"][d][1] > 0) / len(order)


def _rank(rec):
    """(top10 list, ndcg-ready) for B0 = no bonus."""
    f = _rrf_scores(rec)
    return [d for d, _ in sorted(f.items(), key=lambda kv: (-kv[1], kv[0]))[:10]], f


def _apply(rec, mode, K=10, T=0.4):
    """mode: 'off' | 'leadi5' | 'hard' | 'soft'. Returns (top10, gate_on_frac_multiplier)."""
    f = _rrf_scores(rec)
    if not f:
        return [d for d in rec["bm25"][:10]], 0.0
    cand = rec["cand"]
    m = 1.0
    if mode == "off" or not cand:
        m = 0.0
    elif mode == "hard":
        m = 1.0 if _qhitK(rec, f, K) >= T else 0.0
    elif mode == "soft":
        m = min(1.0, _qhitK(rec, f, 10) / 0.4)
    if m > 0.0 and mode != "off":
        for d, (pb, rb, rep) in cand.items():
            if d in f:
                f[d] += pb * m
    return [d for d, _ in sorted(f.items(), key=lambda kv: (-kv[1], kv[0]))[:10]], m


def _score(caches, qrels, mode, K=10, T=0.4):
    """-> dict ds -> {ndcg, map, gate_on, perq_ndcg{qid:v}}"""
    res = {}
    for n, c in caches.items():
        nd, mp, gon, pq = [], [], [], {}
        for qid, rec in c.items():
            if qid not in qrels[n]:
                continue
            top, m = _apply(rec, mode, K, T)
            v = ndcg_at_k(top, qrels[n][qid], k=10)
            nd.append(v)
            mp.append(average_precision(top, qrels[n][qid]))
            gon.append(1.0 if m > 0.0 else 0.0)
            pq[qid] = v
        res[n] = dict(ndcg=statistics.mean(nd), map=statistics.mean(mp),
                      gate_on=statistics.mean(gon), perq=pq)
    return res


def _eq(res, keys, key="ndcg"):
    return statistics.mean(res[n][key] for n in keys)


def _cat(res, b0res, datasets):
    return sum(1 for n in datasets for q, v in res[n]["perq"].items()
              if v - b0res[n]["perq"].get(q, 0.0) <= CAT)


def cal(datasets):
    caches = {n: json.loads((CACHE / f"{n}.json").read_text()) for n in datasets}
    qrels = {n: read_qrels(str(_files(n)[1])) for n in datasets}
    beir = [n for n in datasets if n in BEIR7]
    wk = [n for n in beir if PW.get(n, 0) > 0]
    ws = sum(PW[n] for n in wk) or 1.0

    b0 = _score(caches, qrels, "off")
    l5 = _score(caches, qrels, "leadi5")

    def line(tag, res):
        cells = " ".join(f"{res[n]['ndcg']:7.4f}" for n in datasets)
        return (f"{tag:14s} {cells}  eq7 {_eq(res, beir):.4f}  MAPeq7 {_eq(res, beir, 'map'):.5f}  "
                f"eq10 {_eq(res, datasets):.4f}  ΔL5 {_eq(res, beir)-_eq(l5, beir):+.4f}  "
                f"cat {_cat(res, b0, datasets):3d}  gON {statistics.mean(res[n]['gate_on'] for n in beir):.2f}")

    print("           " + " ".join(f"{SHORT[n][:7]:>7s}" for n in datasets))
    print("--- PHASE 0/1: ungated + hard qhit10 threshold neighborhood ---")
    print(line("B0", b0))
    print(line("LEADI5", l5))
    hard = {}
    for T in (0.3, 0.4, 0.5):
        hard[T] = _score(caches, qrels, "hard", 10, T)
        print(line(f"hard10>={T}", hard[T]))

    print("\n--- PHASE 2: soft ramp  m=min(1,qhit10/0.4) ---")
    soft = _score(caches, qrels, "soft")
    print(line("soft/0.4", soft))

    print("\n--- PHASE 3: depth ablation qhitK (coarse) ---")
    depth = {}
    for K in (5, 10, 20):
        for T in (0.2, 0.3, 0.4, 0.5):
            depth[(K, T)] = _score(caches, qrels, "hard", K, T)
            print(line(f"hit{K}>={T}", depth[(K, T)]))

    # ---- LODO ----
    def lodo(grid_scores, grid):
        """grid_scores: {param -> res}. select param on BEIR-6 eq by fold, score held-out."""
        held, chosen = [], []
        for hold in beir:
            tr = [n for n in beir if n != hold]
            bp, bv = None, -9
            for p in grid:
                v = statistics.mean(grid_scores[p][n]["ndcg"] for n in tr)
                if v > bv:
                    bv, bp = v, p
            held.append(grid_scores[bp][hold]["ndcg"])
            chosen.append(f"{SHORT[hold][:4]}->{bp}")
        return statistics.mean(held), chosen

    l5eq = _eq(l5, beir)
    b0eq = _eq(b0, beir)
    print("\n=== LODO (select param on BEIR-6, score held-out 7th; eq7 held-out) ===")
    h, ch = lodo(hard, [0.3, 0.4, 0.5])
    print(f"qhit10 T in {{.3,.4,.5}}   held {h:.4f}  ΔL5 {h-l5eq:+.4f}  ΔB0 {h-b0eq:+.4f}   {'  '.join(ch)}")
    for K in (5, 10, 20):
        g = {T: depth[(K, T)] for T in (0.2, 0.3, 0.4, 0.5)}
        h, ch = lodo(g, [0.2, 0.3, 0.4, 0.5])
        print(f"qhit{K:<2d} T in {{.2..'.5}}   held {h:.4f}  ΔL5 {h-l5eq:+.4f}  ΔB0 {h-b0eq:+.4f}   {'  '.join(ch)}")
    # soft has no param -> its held-out ΔL5 is just its eq7 gap (report per-fold consistency)
    softeq = _eq(soft, beir)
    perfold = [soft[n]["ndcg"] - l5[n]["ndcg"] for n in beir]
    print(f"soft/0.4 (no param)     eq7 {softeq:.4f}  ΔL5 {softeq-l5eq:+.4f}   per-BEIR7 ΔL5: "
          + " ".join(f"{SHORT[n][:4]}{d:+.4f}" for n, d in zip(beir, perfold)))

    out = dict(
        datasets=datasets,
        b0={n: [b0[n]["ndcg"], b0[n]["map"]] for n in datasets},
        leadi5={n: [l5[n]["ndcg"], l5[n]["map"], l5[n]["gate_on"]] for n in datasets},
        hard={str(T): {n: [hard[T][n]["ndcg"], hard[T][n]["map"], hard[T][n]["gate_on"]] for n in datasets}
              for T in hard},
        soft={n: [soft[n]["ndcg"], soft[n]["map"], soft[n]["gate_on"]] for n in datasets},
        depth={f"{K}:{T}": {n: [depth[(K, T)][n]["ndcg"], depth[(K, T)][n]["map"]] for n in datasets}
               for (K, T) in depth},
        catastrophic=dict(b0=_cat(b0, b0, datasets), leadi5=_cat(l5, b0, datasets),
                          hard04=_cat(hard[0.4], b0, datasets), soft=_cat(soft, b0, datasets)),
    )
    Path("runs/quality/lead_gate_cal.json").write_text(json.dumps(out, indent=1), encoding="utf-8")

    # ---- Phase 0 per-query record for the canonical gate (qhit10>=0.4) ----
    rows = []
    for n in datasets:
        for qid, rec in caches[n].items():
            if qid not in qrels[n]:
                continue
            f = _rrf_scores(rec)
            b0top, _ = _rank(rec)
            l5top, _ = _apply(rec, "leadi5")
            g10 = _qhitK(rec, f, 10)
            gon = g10 >= 0.4
            rows.append(dict(ds=n, qid=qid, qhit10=round(g10, 3), gate_on=int(gon),
                             qlen=rec["qlen"], n_cand_lead=len(rec["cand"]),
                             b0_l5_change=len(set(l5top) - set(b0top)),
                             ndcg_b0=round(b0[n]["perq"].get(qid, 0.0), 4),
                             ndcg_l5=round(l5[n]["perq"][qid], 4),
                             ndcg_gate=round(hard[0.4][n]["perq"][qid], 4)))
    Path("runs/quality/lead_gate_cal_perq.json").write_text(json.dumps(rows), encoding="utf-8")
    gon_all = statistics.mean(r["gate_on"] for r in rows)
    chg = [r for r in rows if r["ndcg_gate"] != r["ndcg_l5"]]
    print(f"\nper-query: {len(rows)} q, gate-on {gon_all:.3f} overall, "
          f"{len(chg)} q changed by the gate vs LEADI5")
    print("wrote runs/quality/lead_gate_cal.json + _perq.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["cache-quora", "cal"])
    ap.add_argument("--datasets", default=",".join(DS10))
    a = ap.parse_args()
    if a.stage == "cache-quora":
        cache_quora()
    else:
        cal([x for x in a.datasets.split(",") if x])


if __name__ == "__main__":
    main()
