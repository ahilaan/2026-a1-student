#!/usr/bin/env python
"""RM3-only Pareto bridge (historical deep RM3 <-> H1) analysis.

Reads a noprf2.py cache dir (top-200 rankings per candidate per dataset)
and, for each RM3 config, computes TREC-COVID nDCG@10 against sparse-5
(mean nDCG over SciFact/FiQA/NFCorpus/ArguAna/SCIDOCS -- H1's gains) and
equal-domain / proxy aggregates. Emits:

  * the (TREC up, sparse-5 up) Pareto frontier
  * for TREC thresholds 0.70 / 0.71 / 0.72 / 0.725 / 0.73, the configs that
    maximise sparse-5 (then equal-domain) subject to TREC >= threshold

No PRF2, no outer fusion -- these are pure rm3_lab candidates.

  python -m scripts.quality.noprf2_pareto --tag rm3bridge_s1 [--tag2 rm3bridge_s2 ...]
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
from harness.trec_io import read_qrels
from scripts.quality.noprf2 import CACHE, PW, SHORT, _files

CORE = ["trec-covid-local", "touche-v2", "scifact", "fiqa", "nfcorpus", "arguana", "scidocs"]
SPARSE = ["scifact", "fiqa", "nfcorpus", "arguana", "scidocs"]
THRESH = [0.70, 0.71, 0.72, 0.725, 0.73]


def load(tags):
    qr = {n: read_qrels(str(_files(n)[1])) for n in CORE}
    rows = {}  # name -> {ds -> (ndcg, map)}
    for tag in tags:
        d = CACHE / tag
        caches = {n: json.loads((d / f"{n}.json").read_text()) for n in CORE}
        sci = caches["scifact"]
        names = [k for k in sci[next(iter(sci))].keys()
                 if not k.startswith("_") and not k.endswith("__bm")]
        for nm in names:
            if nm in rows:
                continue
            rows[nm] = {}
            for n in CORE:
                c = caches[n]
                qids = [q for q in c if q in qr[n]]
                run = {q: [(doc, 1.0 / i) for i, doc in enumerate(c[q][nm][:10], 1)] for q in qids}
                ev = evaluate_run(run, qr[n], k=10)["aggregate"]
                rows[nm][n] = (ev["ndcg@10"], ev["map@10"])
    return rows


def agg(r):
    nd = {n: r[n][0] for n in CORE}
    wsum = sum(PW[n] for n in CORE)
    return {
        "TREC": nd["trec-covid-local"], "Touche": nd["touche-v2"],
        "sparse5": statistics.mean(nd[n] for n in SPARSE),
        "eq7": statistics.mean(nd.values()),
        "proxy": sum(PW[n] * nd[n] for n in CORE) / wsum,
        "MAP7": statistics.mean(r[n][1] for n in CORE),
        "worst_nonTREC": min(nd[n] for n in CORE if n != "trec-covid-local"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", action="append", required=True, dest="tags")
    ap.add_argument("--detail", default="", help="comma-sep candidate names for per-dataset breakdown")
    args = ap.parse_args()
    rows = load(args.tags)
    A = {nm: agg(r) for nm, r in rows.items()}

    if args.detail:
        want = [x for x in args.detail.split(",") if x]
        print(f"{'candidate':24s} " + " ".join(f"{SHORT[n][:7]:>8s}" for n in CORE)
              + f" {'sparse5':>8s} {'eq7':>7s} {'proxy':>7s} {'MAP7':>7s}")
        for nm in want:
            if nm not in rows:
                print(f"{nm:24s}  (not found)")
                continue
            a = A[nm]
            cells = " ".join(f"{rows[nm][n][0]:8.4f}" for n in CORE)
            print(f"{nm:24s} {cells} {a['sparse5']:8.4f} {a['eq7']:7.4f} {a['proxy']:7.4f} {a['MAP7']:7.4f}")
        return

    ref = {k: A[k] for k in ("B0", "H1", "HISTdeep") if k in A}
    cand = {k: v for k, v in A.items() if k not in ("B0", "H1", "HISTdeep", "B1")}

    def line(nm, a):
        return (f"{nm:26s} TREC {a['TREC']:.4f}  Touche {a['Touche']:.4f}  "
                f"sparse5 {a['sparse5']:.4f}  eq7 {a['eq7']:.4f}  proxy {a['proxy']:.4f}  "
                f"MAP7 {a['MAP7']:.4f}  worst!TREC {a['worst_nonTREC']:.4f}")

    print("=== reference ===")
    for nm, a in ref.items():
        print(line(nm, a))

    # Pareto frontier: maximise (TREC, sparse5)
    items = sorted(cand.items(), key=lambda kv: (-kv[1]["TREC"], -kv[1]["sparse5"]))
    front, best_sp = [], -1.0
    for nm, a in items:
        if a["sparse5"] > best_sp + 1e-9:
            front.append((nm, a))
            best_sp = a["sparse5"]
    print(f"\n=== (TREC up, sparse-5 up) Pareto frontier -- {len(front)} of {len(cand)} configs ===")
    for nm, a in sorted(front, key=lambda kv: kv[1]["TREC"]):
        print(line(nm, a))

    print("\n=== per TREC threshold: best sparse-5 (then eq7) s.t. TREC >= t ===")
    for t in THRESH:
        ok = sorted(((nm, a) for nm, a in cand.items() if a["TREC"] >= t - 1e-9),
                    key=lambda kv: (-kv[1]["sparse5"], -kv[1]["eq7"]))
        print(f"\n--- TREC >= {t:.3f}   ({len(ok)} configs qualify) ---")
        if not ok:
            print("   (none reached this threshold in this sweep)")
            continue
        for nm, a in ok[:4]:
            print("   " + line(nm, a))

    Path("runs/quality").mkdir(parents=True, exist_ok=True)
    Path("runs/quality/noprf2_pareto.json").write_text(json.dumps(
        {nm: {k: round(v, 5) for k, v in a.items()} for nm, a in sorted(A.items())}, indent=1) + "\n")


if __name__ == "__main__":
    main()
