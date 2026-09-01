#!/usr/bin/env python
"""NO_PRF2_BM25_RM3_OPTIMIZATION campaign harness.

Config-driven: a JSON list of named candidates. Each is one of:
  {"name":"B1", "kind":"bm25", "k1":1.8, "b":0.6}
  {"name":"B0", "kind":"comp"}                       # 3-arm competition fusion
  {"name":"H1", "kind":"rm3", <rm3_lab params>,
     "arch":"A"|"B", "wb":0.3, "c":60, "depth":100}  # arch B -> RRF(bm25, rm3)

rm3_lab param keys + defaults: k1f 1.8, bf 0.6, k1n 1.8, bn 0.6,
feedback_docs 5, feedback_terms 10, lambda_orig 0.7, mu 1000, posterior_mode 0
(0=softmax,1=rank,2=uniform), temp 1.0, rank_c 60, idf_weight 0, min_support 0,
adapt_target 0, qmass_rescale true, min_df 0, max_df_frac 0, weight_cap 0,
first_pass_depth 0, rescore_pool 0 (0 = full-corpus 2nd pass).

  --stage cache --cfg f.json    retrieve + cache top-200 per candidate
  --stage eval  --cfg f.json    nDCG/MAP/proxy/short-query/worst/catastrophic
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

INDEX_ROOT = Path("runs/generalization")
DATA = Path("data/generalization")
CACHE = Path("runs/quality/noprf2")
INDEX_DIR = {
    "trec-covid-local": "trec_covid_index", "touche-v2": "touche_v2_index",
    "scifact": "scifact_index", "fiqa": "fiqa_index", "nfcorpus": "nfcorpus_index",
    "arguana": "arguana_index", "scidocs": "scidocs_index", "quora": "quora_index",
    "cranfield": "cranfield_index", "cacm": "cacm_index",
}
SHORT = {"trec-covid-local": "TREC", "touche-v2": "Touche", "fiqa": "FiQA", "scifact": "SciFact",
         "scidocs": "SCIDOCS", "nfcorpus": "NFCorpus", "arguana": "ArguAna", "quora": "Quora",
         "cranfield": "Cranfld", "cacm": "CACM"}
# cranfield / cacm carry weight 0 -- classic ad-hoc held-out signal only,
# never part of the (BEIR-derived) proxy.
PW = {"trec-covid-local": .15, "touche-v2": .20, "fiqa": .20, "scifact": .15,
      "scidocs": .12, "nfcorpus": .10, "arguana": .04, "quora": .04,
      "cranfield": 0.0, "cacm": 0.0}

RD = dict(k1f=1.8, bf=0.6, k1n=1.8, bn=0.6, feedback_docs=5, feedback_terms=10,
          lambda_orig=0.7, mu=1000.0, posterior_mode=0, temp=1.0, rank_c=60.0,
          idf_weight=0.0, min_support=0.0, adapt_target=0, qmass_rescale=True,
          min_df=0, max_df_frac=0.0, weight_cap=0.0, first_pass_depth=0, rescore_pool=0)


def _files(n):
    d = DATA / n
    m = json.loads((d / "meta.json").read_text(encoding="utf-8")).get("file_locations", {})
    return d / m.get("queries.tsv", "queries.tsv"), d / m.get("qrels.txt", "qrels.txt")


def _rm3(cpp, text, cfg):
    p = {**RD, **{k: cfg[k] for k in RD if k in cfg}}
    return [d for d, _ in cpp.rm3_lab(
        text, 200, p["k1f"], p["bf"], p["k1n"], p["bn"], p["feedback_docs"], p["feedback_terms"],
        p["lambda_orig"], p["mu"], p["posterior_mode"], p["temp"], p["rank_c"], p["idf_weight"],
        p["min_support"], p["adapt_target"], p["qmass_rescale"], p["min_df"], p["max_df_frac"],
        p["weight_cap"], p["first_pass_depth"], p["rescore_pool"])]


def _comp(cpp, text):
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
    for name in names:
        qp, qr = _files(name)
        F.load_index(str(INDEX_ROOT / INDEX_DIR[name]))
        cpp = F._INDEX._cpp
        qrels = read_qrels(str(qr))
        out = {}
        t0 = time.perf_counter()
        for qid, text in read_queries(str(qp)):
            if qid not in qrels:
                continue
            row = {"_qlen": len(cpp.analyze(text))}
            for c in cfgs:
                nm, kind = c["name"], c["kind"]
                if kind == "bm25":
                    row[nm] = [d for d, _ in cpp.bm25_score(text, 200, c.get("k1", 1.8), c.get("b", 0.6))]
                elif kind == "comp":
                    row[nm] = _comp(cpp, text)
                else:
                    row[nm] = _rm3(cpp, text, c)
                    if c.get("arch") == "B" or "wb" in c:
                        row[nm + "__bm"] = [d for d, _ in cpp.bm25_score(
                            text, 200, c.get("k1f", 1.8), c.get("bf", 0.6))]
            out[qid] = row
        (outdir / f"{name}.json").write_text(json.dumps(out), encoding="utf-8")
        print(f"[{name}] {len(out)} q  {time.perf_counter()-t0:.1f}s  "
              f"{(outdir/f'{name}.json').stat().st_size/1e6:.1f}MB", flush=True)


def rrf(rk, c=60.0, depth=100, k=10):
    agg = {}
    for ids, w in rk:
        if not w:
            continue
        for i, d in enumerate(ids[:depth], 1):
            agg[d] = agg.get(d, 0.0) + w / (c + i)
    return sorted(agg.items(), key=lambda x: (-x[1], x[0]))[:k]


def run_eval(names, cfgs, tag):
    outdir = CACHE / tag
    caches = {n: json.loads((outdir / f"{n}.json").read_text()) for n in names}
    qr = {n: read_qrels(str(_files(n)[1])) for n in names}
    ref = next((c["name"] for c in cfgs if c["kind"] == "comp"), None)

    per = {n: {} for n in names}
    for n in names:
        c = caches[n]
        qids = [q for q in c if q in qr[n]]
        short = set(q for q in qids if c[q]["_qlen"] <= 4)
        for cf in cfgs:
            nm = cf["name"]
            run = {}
            for q in qids:
                if cf["kind"] == "rm3" and (cf.get("arch") == "B" or "wb" in cf):
                    run[q] = rrf([(c[q][nm], 1.0), (c[q][nm + "__bm"], cf.get("wb", 0.3))],
                                 cf.get("c", 60.0), cf.get("depth", 100))
                else:
                    run[q] = [(d, 1.0 / i) for i, d in enumerate(c[q][nm][:10], 1)]
            ev = evaluate_run(run, qr[n], k=10)
            evs = evaluate_run({q: run[q] for q in short}, qr[n], k=10)["aggregate"] if short else None
            per[n][nm] = {"ndcg": round(ev["aggregate"]["ndcg@10"], 5), "map": round(ev["aggregate"]["map@10"], 5),
                          "short_ndcg": round(evs["ndcg@10"], 5) if evs else None, "pq": ev["per_query"]}

    wsum = sum(PW[n] for n in names)
    print(f"\n=== {tag} ===" + (f"  (ref = {ref})" if ref else ""))
    print(f"{'candidate':22s} " + " ".join(f"{SHORT[n][:6]:>7s}" for n in names)
          + f" {'proxy':>7s} {'eqavg':>7s} {'MAP':>7s}"
          + (f" {'medΔ':>8s} {'wrstΔ':>8s} {'shrt':>7s} {'cat20':>5s}" if ref else ""))
    for cf in cfgs:
        nm = cf["name"]
        nd = {n: per[n][nm]["ndcg"] for n in names}
        proxy = sum(PW[n] * nd[n] for n in names) / wsum
        eq = statistics.mean(nd.values())
        mp = statistics.mean(per[n][nm]["map"] for n in names)
        sh = statistics.mean(per[n][nm]["short_ndcg"] for n in names
                             if per[n][nm]["short_ndcg"] is not None)
        cells = " ".join(f"{nd[n]:7.4f}" for n in names)
        extra = ""
        if ref:
            dd = [nd[n] - per[n][ref]["ndcg"] for n in names]
            cat = sum(per[n][nm]["pq"][q]["ndcg@10"] - per[n][ref]["pq"][q]["ndcg@10"] <= -0.20
                      for n in names for q in per[n][nm]["pq"])
            extra = f" {statistics.median(dd):+8.4f} {min(dd):+8.4f} {sh:7.4f} {cat:5d}"
        print(f"{nm:22s} {cells} {proxy:7.4f} {eq:7.4f} {mp:7.4f}{extra}")

    Path("runs/quality").mkdir(parents=True, exist_ok=True)
    (Path("runs/quality") / f"noprf2_{tag}.json").write_text(json.dumps(
        {n: {nm: {k: v for k, v in per[n][nm].items() if k != "pq"} for nm in per[n]} for n in names},
        indent=1) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["cache", "eval"])
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--datasets", default="trec-covid-local,touche-v2,scifact,fiqa,nfcorpus,arguana,scidocs")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()
    names = [x for x in args.datasets.split(",") if x]
    cfgs = json.loads(Path(args.cfg).read_text())
    tag = args.tag or Path(args.cfg).stem
    (build_cache if args.stage == "cache" else run_eval)(names, cfgs, tag)


if __name__ == "__main__":
    main()
