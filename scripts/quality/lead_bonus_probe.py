#!/usr/bin/env python
"""Option 1 -- B0 + additive lead/title bonus, real end-to-end.

Builds a lead.bin next to each generalization index (once), then sweeps
retrieve._LEAD_BONUS and runs the *actual* production retrieve() over
every query. Reports the full fingerprint vs B0 (_LEAD_BONUS = 0) and the
lead.bin byte cost (raw + gzip, and projected fraction of index.pack).

  python -m scripts.quality.lead_bonus_probe --build
  python -m scripts.quality.lead_bonus_probe --sweep 0,0.004,0.006,0.008,0.010,0.015 [--window 12]
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import statistics
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from harness.metrics import evaluate_run
from harness.trec_io import read_qrels, read_queries
from scripts.quality.noprf2 import DATA, INDEX_DIR, INDEX_ROOT, SHORT
from submission import lead_index
from submission import retrieve as R

DS = ["trec-covid-local", "touche-v2", "scifact", "fiqa", "nfcorpus", "arguana", "scidocs", "cranfield", "cacm"]
SPARSE5 = ["scifact", "fiqa", "nfcorpus", "arguana", "scidocs"]
TOP-ENTRY = {"trec-covid-local": .7438, "touche-v2": .4533, "cranfield": .3322, "cacm": .4942,
          "arguana": .3425, "scidocs": .1555}


def _files(n):
    d = DATA / n
    m = json.loads((d / "meta.json").read_text(encoding="utf-8")).get("file_locations", {})
    return (d / m.get("queries.tsv", "queries.tsv"), d / m.get("qrels.txt", "qrels.txt"),
            d / m.get("corpus.jsonl", "corpus.jsonl"))


def build(window, top_k=8):
    import lzma
    R._LEAD_BONUS = 1.0
    R._LEAD_TOPK = top_k
    for n in DS:
        idir = INDEX_ROOT / INDEX_DIR[n]
        R.load_index(str(idir))
        cpp = R._INDEX._cpp
        cpp.ensure_term_ids()
        cpp.ensure_forward_index()
        _qp, _qr, corpus = _files(n)
        toks = cpp.capture_lead_tokens(str(corpus), window)
        sets = lead_index.lead_sets(toks, cpp, window, top_k)
        blob = lead_index.encode(sets, cpp)
        path = str(idir / lead_index.NAME)
        lead_index.save(blob, path)
        raw = len(blob)
        comp = len(lzma.compress(blob, preset=9 | lzma.PRESET_EXTREME))
        mt = statistics.mean(len(v) for v in sets) if sets else 0
        pk = idir / "index.pack"
        frac = f"  (+{100 * comp / os.path.getsize(pk):.0f}% of index.pack)" if pk.is_file() else ""
        print(f"[{n:18s}] {len(sets):6d} docs  mean {mt:4.1f} lead ids  "
              f"raw {raw / 1e6:5.2f} MB  lzma {comp / 1e6:5.2f} MB{frac}", flush=True)


def sweep(bonuses, window):
    R._LEAD_WINDOW = window
    per = {b: {} for b in bonuses}
    mp_ = {b: {} for b in bonuses}
    for n in DS:
        qp, qr, _c = _files(n)
        qrels = read_qrels(str(qr))
        queries = [(qid, t) for qid, t in read_queries(str(qp)) if qid in qrels]
        for b in bonuses:
            R._LEAD_BONUS = b
            R.load_index(str(INDEX_ROOT / INDEX_DIR[n]))
            run = {qid: R.retrieve(t, 10) for qid, t in queries}
            ev = evaluate_run(run, qrels, k=10)["aggregate"]
            per[b][n] = ev["ndcg@10"]
            mp_[b][n] = ev["map@10"]
        print(f"  {n} done", flush=True)

    print(f"\n=== B0 + lead bonus (window {window}) -- nDCG@10 ===")
    print(f"{'bonus':>7s} " + " ".join(f"{SHORT.get(n, n)[:7]:>7s}" for n in DS)
          + f" {'BEIR7eq':>8s} {'sparse5':>8s} {'MAP7':>7s}")
    base = per[bonuses[0]]
    for b in bonuses:
        beir7 = statistics.mean(per[b][n] for n in DS if n not in ("cranfield", "cacm"))
        sp = statistics.mean(per[b][n] for n in SPARSE5)
        m7 = statistics.mean(mp_[b][n] for n in DS if n not in ("cranfield", "cacm"))
        print(f"{b:7.3f} " + " ".join(f"{per[b][n]:7.4f}" for n in DS)
              + f" {beir7:8.4f} {sp:8.4f} {m7:7.4f}")
    print(f"\n=== delta vs bonus={bonuses[0]:.3f} ===")
    for b in bonuses[1:]:
        print(f"{b:7.3f} " + " ".join(f"{per[b][n] - base[n]:+7.4f}" for n in DS))
    print(f"\n=== distance to the top public entry (|cand - top|, lower=closer) ===")
    print(f"{'bonus':>7s} " + " ".join(f"{SHORT.get(n, n)[:7]:>7s}" for n in TOP-ENTRY))
    for b in bonuses:
        print(f"{b:7.3f} " + " ".join(f"{abs(per[b][n] - TOP-ENTRY[n]):7.4f}" for n in TOP-ENTRY)
              + f"   sum {sum(abs(per[b][n] - TOP-ENTRY[n]) for n in TOP-ENTRY):.4f}")

    Path("runs/quality").mkdir(parents=True, exist_ok=True)
    Path("runs/quality/lead_bonus_probe.json").write_text(json.dumps(
        {f"{b:.3f}": {n: round(per[b][n], 5) for n in DS} for b in bonuses}, indent=1) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--sweep", default="")
    ap.add_argument("--window", type=int, default=12)
    ap.add_argument("--topk", type=int, default=8)
    a = ap.parse_args()
    if a.build:
        build(a.window, a.topk)
    if a.sweep:
        sweep([float(x) for x in a.sweep.split(",")], a.window)


if __name__ == "__main__":
    main()
