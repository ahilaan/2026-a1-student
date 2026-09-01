#!/usr/bin/env python
"""Phase E probe -- lead/title bonus, bounded.

the reference system adds an additive bonus for query terms that appear in a document's
lead window (~first 12 analysed tokens). Rather than a new persisted
index structure, this probe reranks a *cached* candidate's top-100 by
RRF-fusing it with a lead-match ranking:

  T(d) = sum_{t in q & lead(d)} idf(t)          (lead = first W analysed tokens)
  final = RRF( candidate @ 1.0 , sort_by_T @ w_title )   c=60, depth=100

If a small w_title closes the Cranfield/CACM gap without hurting
TREC/Touche, it is worth a real first-pass implementation; the index-byte
cost of the structure it would need is reported below.

  python -m scripts.quality.lead_titlebonus --tag <cache-tag> --cand <name> [--w 0.1,0.2,0.35] [--W 12]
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
from harness.metrics import evaluate_run
from harness.trec_io import read_qrels, read_queries
from scripts.quality.lead_forensics import CACHE, PW, SPARSE5, _files
from scripts.quality.noprf2 import DATA, INDEX_DIR, INDEX_ROOT, SHORT
from submission import retrieve as F

DS = ["trec-covid-local", "touche-v2", "scifact", "fiqa", "nfcorpus", "arguana", "scidocs", "cranfield", "cacm"]


def lead_sets(cpp, corpus_path, W):
    """doc_id -> frozenset(lead term strings), from the first W analysed tokens."""
    out = {}
    with open(corpus_path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            toks = cpp.analyze(r["text"][:400])[:W]
            out[str(r["doc_id"])] = frozenset(toks)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--cand", required=True, help="candidate name in the cache")
    ap.add_argument("--w", default="0.1,0.2,0.35")
    ap.add_argument("--W", type=int, default=12)
    ap.add_argument("--datasets", default=",".join(DS))
    a = ap.parse_args()
    ws = [float(x) for x in a.w.split(",")]
    names = [x for x in a.datasets.split(",") if x]
    cand = a.cand

    base = {w: {} for w in ["_base"] + ws}
    for n in names:
        c = json.loads((CACHE / a.tag / f"{n}.json").read_text())
        qr = read_qrels(str(_files(n)[1]))
        qp = _files(n)[0]
        qtext = {qid: t for qid, t in read_queries(str(qp))}
        F.load_index(str(INDEX_ROOT / INDEX_DIR[n]))
        cpp = F._INDEX._cpp
        N = cpp.num_docs()
        corpus = DATA / n / "corpus.jsonl"
        m = json.loads((DATA / n / "meta.json").read_text()).get("file_locations", {})
        corpus = DATA / n / m.get("corpus.jsonl", "corpus.jsonl")
        lead = lead_sets(cpp, corpus, a.W)
        idf_cache = {}

        def idf(term):
            if term not in idf_cache:
                df = cpp.document_frequency(term)
                idf_cache[term] = math.log((N - df + 0.5) / (df + 0.5) + 1.0) if df else 0.0
            return idf_cache[term]

        qids = [q for q in c if q in qr and q in qtext]
        runs = {w: {} for w in ["_base"] + ws}
        for q in qids:
            ranked = c[q][cand][:100]
            qterms = set(cpp.analyze(qtext[q]))
            T = {d: sum(idf(t) for t in (qterms & lead.get(d, frozenset()))) for d in ranked}
            torder = sorted(ranked, key=lambda d: (-T[d], d))
            runs["_base"][q] = [(d, 1.0 / i) for i, d in enumerate(ranked[:10], 1)]
            for w in ws:
                agg = {}
                for i, d in enumerate(ranked, 1):
                    agg[d] = agg.get(d, 0.0) + 1.0 / (60 + i)
                for i, d in enumerate(torder, 1):
                    agg[d] = agg.get(d, 0.0) + w / (60 + i)
                runs[w][q] = sorted(agg.items(), key=lambda x: (-x[1], x[0]))[:10]
        for w in ["_base"] + ws:
            base[w][n] = evaluate_run(runs[w], qr, k=10)["aggregate"]["ndcg@10"]

    print(f"\ntitle-bonus on '{cand}' (cache {a.tag}), lead window W={a.W}")
    print(f"{'w_title':>8s} " + " ".join(f"{SHORT.get(n, n)[:7]:>7s}" for n in names)
          + f" {'sparse5':>8s} {'eqdom':>7s}")
    for w in ["_base"] + ws:
        sp = statistics.mean(base[w][n] for n in SPARSE5 if n in names)
        eq = statistics.mean(base[w][n] for n in names if n in PW)
        tag = "base" if w == "_base" else f"{w:.2f}"
        print(f"{tag:>8s} " + " ".join(f"{base[w][n]:7.4f}" for n in names)
              + f" {sp:8.4f} {eq:7.4f}")


if __name__ == "__main__":
    main()
