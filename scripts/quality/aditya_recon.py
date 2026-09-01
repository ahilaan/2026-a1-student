#!/usr/bin/env python
"""ADITYA_RECONSTRUCTION_FINAL_CAMPAIGN harness.

Drives the real production retrieve() with (upstream lead weight, final
lead bonus) configs, reloading the index per config (set_lead_terms fires
at load based on _LEAD_UPSTREAM_W). Full cross-dataset table + catastrophic
count vs a reference config.

  python -m scripts.quality.aditya_recon --configs p1
  python -m scripts.quality.aditya_recon --bm25-dist            # first-pass score magnitudes
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from harness.metrics import evaluate_run
from harness.trec_io import read_qrels, read_queries
from scripts.quality.noprf2 import INDEX_ROOT, INDEX_DIR, SHORT, PW
from submission import retrieve as R

DATA = Path("data/generalization")
DS = ["trec-covid-local", "touche-v2", "scifact", "fiqa", "nfcorpus", "arguana", "scidocs",
      "cranfield", "cacm", "quora"]
CLASSIC = {"cranfield", "cacm"}
ADITYA = {"trec-covid-local": .7438, "touche-v2": .4533, "cranfield": .3322, "cacm": .4942,
          "arguana": .3425, "scidocs": .1555}

# config: (name, _LEAD_UPSTREAM_W, _LEAD_BONUS)
CONFIGS = {
    "p1": [
        ("B0",           0.0,   0.0),
        ("P1-A_leadi3",  0.0,   0.003),
    ],
}


def _files(n):
    d = DATA / n
    m = json.loads((d / "meta.json").read_text(encoding="utf-8")).get("file_locations", {})
    return d / m.get("queries.tsv", "queries.tsv"), d / m.get("qrels.txt", "qrels.txt")


def bm25_dist():
    """First-pass BM25 score magnitudes on a few datasets -> choose upstream weights."""
    R._LEAD_BONUS = 0.0
    R._LEAD_UPSTREAM_W = 0.0
    for n in ("trec-covid-local", "touche-v2", "cranfield", "cacm", "scifact"):
        qp, qr = _files(n)
        qrels = read_qrels(str(qr))
        queries = [(qid, t) for qid, t in read_queries(str(qp)) if qid in qrels][:40]
        R.load_index(str(INDEX_ROOT / INDEX_DIR[n]))
        cpp = R._INDEX._cpp
        rows = []
        for _qid, t in queries:
            sc = [s for _d, s in cpp.bm25_score(t, 300, R._BM25_K1, R._BM25_B)]
            if len(sc) < 20:
                continue
            rows.append((sc[0], sc[9] if len(sc) > 9 else sc[-1],
                         sc[49] if len(sc) > 49 else sc[-1],
                         sc[249] if len(sc) > 249 else sc[-1],
                         sc[0] - (sc[249] if len(sc) > 249 else sc[-1])))
        if not rows:
            print(f"{n}: no rows"); continue
        med = lambda i: statistics.median(r[i] for r in rows)
        print(f"{n:16s} top1~{med(0):6.2f}  r10~{med(1):6.2f}  r50~{med(2):6.2f}  "
              f"r250~{med(3):6.2f}  (top1-r250)~{med(4):6.2f}   [{len(rows)} q]")


def run_configs(configs, tag):
    qrels_c = {n: read_qrels(str(_files(n)[1])) for n in DS}
    queries_c = {n: [(qid, t) for qid, t in read_queries(str(_files(n)[0])) if qid in qrels_c[n]]
                 for n in DS}
    ndcg = {nm: {} for nm, _, _ in configs}
    mp = {nm: {} for nm, _, _ in configs}
    pq = {nm: {} for nm, _, _ in configs}
    for n in DS:
        for nm, uw, fb in configs:
            R._LEAD_UPSTREAM_W = uw
            R._LEAD_BONUS = fb
            R.load_index(str(INDEX_ROOT / INDEX_DIR[n]))
            run = {qid: R.retrieve(t, 10) for qid, t in queries_c[n]}
            ev = evaluate_run(run, qrels_c[n], k=10)
            ndcg[nm][n] = ev["aggregate"]["ndcg@10"]
            mp[nm][n] = ev["aggregate"]["map@10"]
            pq[nm][n] = {q: ev["per_query"][q]["ndcg@10"] for q in ev["per_query"]}
        print(f"  {n} done", flush=True)

    ref = configs[0][0]
    beir = [n for n in DS if n not in CLASSIC]
    wsum = sum(PW[n] for n in beir)
    print(f"\n=== {tag}  (ref = {ref}) ===")
    hdr = f"{'config':16s} " + " ".join(f"{SHORT[n][:7]:>7s}" for n in DS)
    print(hdr + f" {'proxy':>7s} {'eqavg':>7s} {'MAP_eq':>7s} {'medΔ':>8s} {'wrstΔ':>8s} {'cat20':>5s}")
    for nm, uw, fb in configs:
        nd = ndcg[nm]
        proxy = sum(PW[n] * nd[n] for n in beir) / wsum
        eq = statistics.mean(nd[n] for n in beir)
        mapeq = statistics.mean(mp[nm][n] for n in beir)
        dd = [nd[n] - ndcg[ref][n] for n in DS]
        cat = sum(pq[nm][n][q] - pq[ref][n].get(q, 0.0) <= -0.20 for n in DS for q in pq[nm][n])
        print(f"{nm:16s} " + " ".join(f"{nd[n]:7.4f}" for n in DS)
              + f" {proxy:7.4f} {eq:7.4f} {mapeq:7.4f} {statistics.median(dd):+8.4f} {min(dd):+8.4f} {cat:5d}")
    print(f"\n{'Δ vs '+ref:16s} " + " ".join(f"{SHORT[n][:7]:>7s}" for n in DS))
    for nm, uw, fb in configs[1:]:
        print(f"{nm:16s} " + " ".join(f"{ndcg[nm][n]-ndcg[ref][n]:+7.4f}" for n in DS))
    print(f"\n{'dist to Aditya':16s} " + " ".join(f"{SHORT[n][:7]:>7s}" for n in ADITYA))
    for nm, uw, fb in configs:
        s = sum(abs(ndcg[nm][n] - ADITYA[n]) for n in ADITYA)
        print(f"{nm:16s} " + " ".join(f"{abs(ndcg[nm][n]-ADITYA[n]):7.4f}" for n in ADITYA) + f"   sum {s:.4f}")

    Path("runs/quality").mkdir(parents=True, exist_ok=True)
    Path(f"runs/quality/recon_{tag}.json").write_text(json.dumps(
        {nm: {n: round(ndcg[nm][n], 5) for n in DS} for nm, _, _ in configs}, indent=1) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", default="")
    ap.add_argument("--bm25-dist", action="store_true")
    ap.add_argument("--extra", default="", help="ad-hoc configs: name:uw:fb,name:uw:fb")
    a = ap.parse_args()
    if a.bm25_dist:
        bm25_dist()
    if a.configs or a.extra:
        cfgs = list(CONFIGS.get(a.configs, []))
        for spec in [s for s in a.extra.split(",") if s]:
            nm, uw, fb = spec.split(":")
            cfgs.append((nm, float(uw), float(fb)))
        run_configs(cfgs, a.configs or "adhoc")


if __name__ == "__main__":
    main()
