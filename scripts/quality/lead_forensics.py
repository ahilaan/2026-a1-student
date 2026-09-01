#!/usr/bin/env python
"""B0_TO_TOP-ENTRY_RM3_FORENSICS -- Phases 0 / A / B / C / D.

Starts from B0 (student-competition). No PRF2 is ever reintroduced. The
research vehicle is custom_scorer.cpp::rm3_lab (off the production path;
B0's ranking hash is unchanged by its presence). Candidates:

  {"name","kind":"B0"}                 3-arm fusion, the frozen baseline
  {"name","kind":"H1", ...}            the discarded shallow-RM3 point
  {"name","kind":"armR"}               B0's RM3 arm ALONE (fusion's r return,
                                       no PRF2, no outer RRF) -- Phase A "true"
  {"name","kind":"lab", <rm3_lab knobs>}   rm3_lab candidate

rm3_lab knob keys (defaults = B0's RM3 regime):
  k1f 1.8 bf 0.6 k1n 1.8 bn 0.6 F 50 M 15 lam 0.5 mu 1000
  post 0 (0 softmax / 1 rank / 2 uniform / 3 raw-score-proportional)
  temp 1.0 rank_c 60 idf 0.5 minsup 0.15 adapt 15 qmass 1
  min_df 0 max_df 0 wcap 0 fp_depth 0 pool 500

  --stage cache --cfg f.json --tag T [--datasets ...]
  --stage eval  --cfg f.json --tag T
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from harness.metrics import evaluate_run
from harness.trec_io import read_qrels, read_queries
from scripts.quality.noprf2 import DATA, INDEX_DIR, INDEX_ROOT, SHORT
from submission import retrieve as F

CACHE = Path("runs/quality/leadfx")
BEIR8 = ["trec-covid-local", "touche-v2", "scifact", "fiqa", "nfcorpus", "arguana", "scidocs", "quora"]
CLASSIC = ["cranfield", "cacm"]
ALL10 = BEIR8 + CLASSIC
SPARSE5 = ["scifact", "fiqa", "nfcorpus", "arguana", "scidocs"]
PW = {"trec-covid-local": .15, "touche-v2": .20, "fiqa": .20, "scifact": .15,
      "scidocs": .12, "nfcorpus": .10, "arguana": .04, "quora": .04}

LAB = dict(k1f=1.8, bf=0.6, k1n=1.8, bn=0.6, F=50, M=15, lam=0.5, mu=1000.0,
           post=0, temp=1.0, rank_c=60.0, idf=0.5, minsup=0.15, adapt=15,
           qmass=1, min_df=0, max_df=0.0, wcap=0.0, fp_depth=0, pool=500, fbtpd=0, bmp=0.0)


def _files(n):
    d = DATA / n
    m = json.loads((d / "meta.json").read_text(encoding="utf-8")).get("file_locations", {})
    return d / m.get("queries.tsv", "queries.tsv"), d / m.get("qrels.txt", "qrels.txt")


def _lab(cpp, text, cfg):
    p = {**LAB, **{k: cfg[k] for k in LAB if k in cfg}}
    return [d for d, _ in cpp.rm3_lab(
        text, 200, p["k1f"], p["bf"], p["k1n"], p["bn"], p["F"], p["M"], p["lam"], p["mu"],
        p["post"], p["temp"], p["rank_c"], p["idf"], p["minsup"], p["adapt"], bool(p["qmass"]),
        p["min_df"], p["max_df"], p["wcap"], p["fp_depth"], p["pool"], p["fbtpd"], p["bmp"])]


def _armR(cpp, text):
    _p, r = cpp.prf2_rm3_fusion_score(
        text, 200, F._BM25_K1, F._BM25_B, F._PRF2_FEEDBACK_DOCS, F._PRF2_EXPANSION_TERMS,
        F._PRF2_EXPANSION_WEIGHT, F._PRF2_SUPPORT_FRAC, True, F._PRF2_RANK_C, True, 0,
        F._RM3_FEEDBACK_DOCS, F._RM3_FEEDBACK_TERMS, F._RM3_LAMBDA_ORIG, F._RM3_MU, 1.0,
        False, 60.0, F._RM3_IDF_WEIGHT, F._RM3_MIN_SUPPORT, F._PRF2_RESCORE_POOL,
        F._RM3_ADAPT_TARGET, 1.0, 0.0, 0.0, 0.0, 0.25)
    return [d for d, _ in r]


def _rrf(arms, c=60.0, depth=100, k=200):
    agg = {}
    for ids, w in arms:
        if not w:
            continue
        for i, d in enumerate(ids[:depth], 1):
            agg[d] = agg.get(d, 0.0) + w / (c + i)
    return [d for d, _ in sorted(agg.items(), key=lambda x: (-x[1], x[0]))[:k]]


def _br(cpp, text, cfg):
    """Phase A': B0 minus the PRF2 arm -- RRF(original-query BM25(+) arm, RM3
    arm), keeping the BM25 anchor. RM3 arm = B0's regime (== _armR) unless
    lab knobs are given. BM25+ delta `bmp` applied to both arms."""
    wb, wr = cfg.get("wb", 0.30), cfg.get("wr", 0.65)
    dlt = cfg.get("bmp", 0.0)
    bm = [d for d, _ in cpp.bm25_score(text, 200, F._BM25_K1, F._BM25_B)] if dlt <= 0 else \
         [d for d, _ in cpp.bm25plus_score(text, 200, F._BM25_K1, F._BM25_B, dlt)]
    rm = _armR(cpp, text) if not any(kk in cfg for kk in
                                     ("F", "M", "lam", "mu", "post", "pool", "bn", "fbtpd", "bmp")) \
        else _lab(cpp, text, cfg)
    return _rrf([(bm, wb), (rm, wr)], cfg.get("c", 60.0), cfg.get("depth", 100))


def _B0(cpp, text):
    p, r = cpp.prf2_rm3_fusion_score(
        text, 200, F._BM25_K1, F._BM25_B, F._PRF2_FEEDBACK_DOCS, F._PRF2_EXPANSION_TERMS,
        F._PRF2_EXPANSION_WEIGHT, F._PRF2_SUPPORT_FRAC, True, F._PRF2_RANK_C, True, 0,
        F._RM3_FEEDBACK_DOCS, F._RM3_FEEDBACK_TERMS, F._RM3_LAMBDA_ORIG, F._RM3_MU, 1.0,
        False, 60.0, F._RM3_IDF_WEIGHT, F._RM3_MIN_SUPPORT, F._PRF2_RESCORE_POOL,
        F._RM3_ADAPT_TARGET, 1.0, 0.0, 0.0, 0.0, 0.25)
    bm = [d for d, _ in cpp.bm25_score(text, 200, F._BM25_K1, F._BM25_B)]
    agg = {}
    for ids, w in ((bm, 0.30), ([d for d, _ in p], 1.00), ([d for d, _ in r], 0.65)):
        for i, d in enumerate(ids[:100], 1):
            agg[d] = agg.get(d, 0.0) + w / (60 + i)
    return [d for d, _ in sorted(agg.items(), key=lambda x: (-x[1], x[0]))[:200]]


def build_cache(names, cfgs, tag):
    outdir = CACHE / tag
    outdir.mkdir(parents=True, exist_ok=True)
    for n in names:
        qp, qr = _files(n)
        F.load_index(str(INDEX_ROOT / INDEX_DIR[n]))
        cpp = F._INDEX._cpp
        qrels = read_qrels(str(qr))
        out = {}
        t0 = time.perf_counter()
        for qid, text in read_queries(str(qp)):
            if qid not in qrels:
                continue
            row = {"_qlen": len(cpp.analyze(text))}
            for c in cfgs:
                k = c["kind"]
                row[c["name"]] = (_B0(cpp, text) if k == "B0" else
                                  _armR(cpp, text) if k == "armR" else
                                  _br(cpp, text, c) if k == "br" else
                                  _lab(cpp, text, c))
            out[qid] = row
        (outdir / f"{n}.json").write_text(json.dumps(out), encoding="utf-8")
        print(f"[{n}] {len(out)}q {time.perf_counter()-t0:.1f}s", flush=True)


def run_eval(names, cfgs, tag):
    outdir = CACHE / tag
    caches = {n: json.loads((outdir / f"{n}.json").read_text()) for n in names}
    qr = {n: read_qrels(str(_files(n)[1])) for n in names}
    nm = [c["name"] for c in cfgs]
    ND, MP, PQ = {}, {}, {}
    for n in names:
        c = caches[n]
        qids = [q for q in c if q in qr[n]]
        for name in nm:
            run = {q: [(d, 1.0 / i) for i, d in enumerate(c[q][name][:10], 1)] for q in qids}
            ev = evaluate_run(run, qr[n], k=10)
            ND[(name, n)] = ev["aggregate"]["ndcg@10"]
            MP[(name, n)] = ev["aggregate"]["map@10"]
            PQ[(name, n)] = {q: ev["per_query"][q]["ndcg@10"] for q in qids}

    def ov(name, n):
        c = caches[n]
        qids = [q for q in c if q in qr[n] and "B0" in c[q]]
        if not qids:
            return float("nan")
        return statistics.mean(len(set(c[q][name][:10]) & set(c[q]["B0"][:10])) / 10.0 for q in qids)

    hdr = f"{'candidate':22s} " + " ".join(f"{SHORT.get(n, n)[:7]:>7s}" for n in names)
    print("\n=== nDCG@10 ===\n" + hdr)
    for name in nm:
        print(f"{name:22s} " + " ".join(f"{ND[(name, n)]:7.4f}" for n in names))
    print("\n=== MAP@10 ===\n" + hdr)
    for name in nm:
        print(f"{name:22s} " + " ".join(f"{MP[(name, n)]:7.4f}" for n in names))

    b8 = [n for n in names if n in PW]
    print(f"\n=== aggregates ({'incl' if 'B0' in nm else ''}) ===")
    print(f"{'candidate':22s} {'proxy8':>7s} {'eqdom8':>7s} {'noTREC':>7s} {'sparse5':>8s} "
          f"{'MAP8':>7s} {'Cranf':>7s} {'CACM':>7s} {'ov10B0':>7s} {'cat20':>6s}")
    for name in nm:
        pw = sum(PW[n] for n in b8)
        proxy = sum(PW[n] * ND[(name, n)] for n in b8) / pw if pw else float("nan")
        eq = statistics.mean(ND[(name, n)] for n in b8) if b8 else float("nan")
        notrec = statistics.mean(ND[(name, n)] for n in b8 if n != "trec-covid-local")
        sp = statistics.mean(ND[(name, n)] for n in SPARSE5 if n in names)
        m8 = statistics.mean(MP[(name, n)] for n in b8) if b8 else float("nan")
        cr = ND.get((name, "cranfield"), float("nan"))
        cm = ND.get((name, "cacm"), float("nan"))
        cat = (sum(PQ[(name, n)][q] - PQ[("B0", n)][q] <= -0.20
                   for n in names for q in PQ[(name, n)] if (("B0", n) in PQ))
               if "B0" in nm else -1)
        o = statistics.mean(ov(name, n) for n in names) if "B0" in nm else float("nan")
        print(f"{name:22s} {proxy:7.4f} {eq:7.4f} {notrec:7.4f} {sp:8.4f} {m8:7.4f} "
              f"{cr:7.4f} {cm:7.4f} {o:7.4f} {cat:6d}")

    Path("runs/quality").mkdir(parents=True, exist_ok=True)
    Path(f"runs/quality/leadfx_{tag}.json").write_text(json.dumps(
        {name: {n: {"ndcg": round(ND[(name, n)], 5), "map": round(MP[(name, n)], 5)} for n in names}
         for name in nm}, indent=1) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["cache", "eval"])
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--datasets", default=",".join(ALL10))
    a = ap.parse_args()
    names = [x for x in a.datasets.split(",") if x]
    cfgs = json.loads(Path(a.cfg).read_text())
    (build_cache if a.stage == "cache" else run_eval)(names, cfgs, a.tag)


if __name__ == "__main__":
    main()
