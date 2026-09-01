#!/usr/bin/env python
"""lead-architecture campaign_FINAL_CAMPAIGN harness.

Drives the real production retrieve() with (upstream lead weight, final
lead bonus) configs, reloading the index per config (set_lead_terms fires
at load based on _LEAD_UPSTREAM_W). Full cross-dataset table + catastrophic
count vs a reference config.

  python -m scripts.quality.lead_recon --configs p1
  python -m scripts.quality.lead_recon --bm25-dist            # first-pass score magnitudes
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
DS_ALL = ["trec-covid-local", "touche-v2", "scifact", "fiqa", "nfcorpus", "arguana", "scidocs",
          "cranfield", "cacm", "quora"]
# quora has no LEADI3 lead.bin -> every lead config == B0 there (inert);
# skip it in sweeps, run it only on finalists.
DS = [d for d in DS_ALL if d != "quora"]
CLASSIC = {"cranfield", "cacm"}
TOP-ENTRY = {"trec-covid-local": .7438, "touche-v2": .4533, "cranfield": .3322, "cacm": .4942,
          "arguana": .3425, "scidocs": .1555}

import math

# g(min(tf,3)) functions for Phase 2; all satisfy g(1) == 1.
GFUN = {
    None: None,
    "x": lambda x: float(x),
    "1+lnx": lambda x: 1.0 + math.log(x),
    "sqrt": lambda x: math.sqrt(x),
    "1+0.5(x-1)": lambda x: 1.0 + 0.5 * (x - 1),
    "x^.4": lambda x: x ** 0.4,
    "x^.6": lambda x: x ** 0.6,
    "1+.5lnx": lambda x: 1.0 + 0.5 * math.log(x),
    "min2^.5": lambda x: min(x, 2) ** 0.5,
}

# config: (name, _LEAD_UPSTREAM_W, _LEAD_BONUS, g-key)
CONFIGS = {
    "p1b": [
        ("B0",            0.0,  0.0,   None),
        ("P1-A_leadi3",   0.0,  0.003, None),
        ("P1-B_u0.5",     0.5,  0.0,   None),
        ("P1-B_u1.0",     1.0,  0.0,   None),
        ("P1-B_u2.0",     2.0,  0.0,   None),
        ("P1-B_u4.0",     4.0,  0.0,   None),
        ("P1-B_u8.0",     8.0,  0.0,   None),
    ],
    "p1c": [
        ("B0",             0.0,  0.0,   None),
        ("P1-A_leadi3",    0.0,  0.003, None),
        ("P1-C_u0.5+f",    0.5,  0.003, None),
        ("P1-C_u1.0+f",    1.0,  0.003, None),
        ("P1-C_u2.0+f",    2.0,  0.003, None),
    ],
    "p2": [
        ("B0",              0.0, 0.0,   None),
        ("P1-A_membership", 0.0, 0.003, None),
        ("P2_tf_x",         0.0, 0.003, "x"),
        ("P2_tf_1+lnx",     0.0, 0.003, "1+lnx"),
        ("P2_tf_sqrt",      0.0, 0.003, "sqrt"),
        ("P2_tf_lin.5",     0.0, 0.003, "1+0.5(x-1)"),
        ("P2_tf_x_b.004",   0.0, 0.004, "x"),
        ("P2_tf_x_b.002",   0.0, 0.002, "x"),
    ],
    # (name, _LEAD_UPSTREAM_W, _LEAD_BONUS, g-key, _BMP_DELTA, _RM3_RAW_POSTERIOR)
    "p4": [
        ("B0",              0.0, 0.0,   None,      0.0,  False),
        ("P2_rsqrt2",       0.0, 0.003, "min2^.5", 0.0,  False),
        ("P4_raw",          0.0, 0.003, "min2^.5", 0.0,  True),
        ("P4_raw_u1",       1.0, 0.003, "min2^.5", 0.0,  True),
        ("P4_raw_u2",       2.0, 0.003, "min2^.5", 0.0,  True),
        ("P4_raw_d.5",      0.0, 0.003, "min2^.5", 0.5,  True),
        ("P4_raw_d.5_u1",   1.0, 0.003, "min2^.5", 0.5,  True),
        ("P4_raw_d.5_u2",   2.0, 0.003, "min2^.5", 0.5,  True),
    ],
    # (name, _LEAD_UPSTREAM_W, _LEAD_BONUS, g-key, _BMP_DELTA)
    "p3": [
        ("B0",            0.0, 0.0,   None, 0.0),
        ("P2_rsqrt2",     0.0, 0.003, "min2^.5", 0.0),
        ("P3_d.25",       0.0, 0.003, "min2^.5", 0.25),
        ("P3_d.5",        0.0, 0.003, "min2^.5", 0.5),
        ("P3_d1.0",       0.0, 0.003, "min2^.5", 1.0),
        ("P3_d.5_noTF",   0.0, 0.003, None,      0.5),
        ("P3_d.5_u1",     1.0, 0.003, "min2^.5", 0.5),
        ("P3_d.5_u2",     2.0, 0.003, "min2^.5", 0.5),
        ("P3_d1_u1",      1.0, 0.003, "min2^.5", 1.0),
    ],
    "p2persist": [
        ("B0",               0.0, 0.0,    None),
        ("P1-A_membership",  0.0, 0.003,  None),
        ("P2_inj_min2^.5",   0.0, 0.003,  "min2^.5"),
        ("P2_persist_rsqrt2", 0.0, 0.003, "mode:repeat_sqrt2"),
    ],
    "p2b": [
        ("B0",              0.0, 0.0,    None),
        ("P1-A_membership", 0.0, 0.003,  None),
        ("P2_sqrt",         0.0, 0.003,  "sqrt"),
        ("P2_x^.4",         0.0, 0.003,  "x^.4"),
        ("P2_x^.6",         0.0, 0.003,  "x^.6"),
        ("P2_1+.5lnx",      0.0, 0.003,  "1+.5lnx"),
        ("P2_min2^.5",      0.0, 0.003,  "min2^.5"),
        ("P2_sqrt_b.0025",  0.0, 0.0025, "sqrt"),
        ("P2_sqrt_b.0035",  0.0, 0.0035, "sqrt"),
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


def _corpus(n):
    d = DATA / n
    m = json.loads((d / "meta.json").read_text(encoding="utf-8")).get("file_locations", {})
    return str((d / m.get("corpus.jsonl", "corpus.jsonl")).resolve())


def _lead_tf_map(cpp, corpus_path, window=12, cap=3):
    """{ext_id -> {term_id -> min(tf_in_first_`window`_tokens, cap)}}, restricted
    to terms with tf>=2 (tf==1 is the g(1)==1 default in _lead_bonus)."""
    from collections import Counter
    toks = cpp.capture_lead_tokens(corpus_path, window)
    out = {}
    for d, tl in enumerate(toks):
        c = Counter(tl)
        rep = {}
        for tok, tf in c.items():
            if tf < 2:
                continue
            i = cpp.term_id_for(tok)
            if i >= 0:
                rep[i] = min(tf, cap)
        if rep:
            out[cpp.external_id(d)] = rep
    return out


def run_configs(configs, tag):
    configs = [(c + (None, 0.0, False))[:6] for c in configs]  # (name, uw, fb, g, bmp, raw)
    need_tf = any(g is not None and not str(g).startswith("mode:") for _, _, _, g, _, _ in configs)
    qrels_c = {n: read_qrels(str(_files(n)[1])) for n in DS}
    queries_c = {n: [(qid, t) for qid, t in read_queries(str(_files(n)[0])) if qid in qrels_c[n]]
                 for n in DS}
    ndcg = {nm: {} for nm, *_ in configs}
    mp = {nm: {} for nm, *_ in configs}
    pq = {nm: {} for nm, *_ in configs}
    for n in DS:
        tf_map = None
        for nm, uw, fb, g, bmp, raw in configs:
            # g of form "mode:<key>" -> exercise the PERSISTED LEADI4 path
            # (_LEAD_TF_MODE set before load_index); else inject a tf map.
            persist = isinstance(g, str) and g.startswith("mode:")
            R._LEAD_UPSTREAM_W = uw
            R._LEAD_BONUS = fb
            R._BMP_DELTA = bmp
            R._RM3_RAW_POSTERIOR = raw
            R._LEAD_TF_MODE = g[5:] if persist else None
            R.load_index(str(INDEX_ROOT / INDEX_DIR[n]))
            R._LEAD_TF_MODE = None
            if persist:
                pass  # load_index already filled _LEAD_TF / _LEAD_TF_G
            else:
                if need_tf and tf_map is None:
                    tf_map = _lead_tf_map(R._INDEX._cpp, _corpus(n))
                    nrep = sum(len(v) for v in tf_map.values())
                    print(f"    [{n}] lead-tf: {len(tf_map)} docs have a repeated lead term "
                          f"({nrep} term-slots)", flush=True)
                R._LEAD_TF = tf_map if g is not None else {}
                R._LEAD_TF_G = GFUN.get(g)
            run = {qid: R.retrieve(t, 10) for qid, t in queries_c[n]}
            ev = evaluate_run(run, qrels_c[n], k=10)
            ndcg[nm][n] = ev["aggregate"]["ndcg@10"]
            mp[nm][n] = ev["aggregate"]["map@10"]
            pq[nm][n] = {q: ev["per_query"][q]["ndcg@10"] for q in ev["per_query"]}
        print(f"  {n} done", flush=True)
    R._LEAD_TF = {}
    R._LEAD_TF_G = None
    R._BMP_DELTA = 0.0
    R._LEAD_UPSTREAM_W = 0.0
    R._RM3_RAW_POSTERIOR = False

    ref = configs[0][0]
    beir = [n for n in DS if n not in CLASSIC]
    wsum = sum(PW[n] for n in beir)
    print(f"\n=== {tag}  (ref = {ref}) ===")
    hdr = f"{'config':16s} " + " ".join(f"{SHORT[n][:7]:>7s}" for n in DS)
    print(hdr + f" {'proxy':>7s} {'eqavg':>7s} {'MAP_eq':>7s} {'medΔ':>8s} {'wrstΔ':>8s} {'cat20':>5s}")
    for nm, *_ in configs:
        nd = ndcg[nm]
        proxy = sum(PW[n] * nd[n] for n in beir) / wsum
        eq = statistics.mean(nd[n] for n in beir)
        mapeq = statistics.mean(mp[nm][n] for n in beir)
        dd = [nd[n] - ndcg[ref][n] for n in DS]
        cat = sum(pq[nm][n][q] - pq[ref][n].get(q, 0.0) <= -0.20 for n in DS for q in pq[nm][n])
        print(f"{nm:16s} " + " ".join(f"{nd[n]:7.4f}" for n in DS)
              + f" {proxy:7.4f} {eq:7.4f} {mapeq:7.4f} {statistics.median(dd):+8.4f} {min(dd):+8.4f} {cat:5d}")
    print(f"\n{'Δ vs '+ref:16s} " + " ".join(f"{SHORT[n][:7]:>7s}" for n in DS))
    for nm, *_ in configs[1:]:
        print(f"{nm:16s} " + " ".join(f"{ndcg[nm][n]-ndcg[ref][n]:+7.4f}" for n in DS))
    print(f"\n{'dist to the top public entry':16s} " + " ".join(f"{SHORT[n][:7]:>7s}" for n in TOP-ENTRY))
    for nm, *_ in configs:
        s = sum(abs(ndcg[nm][n] - TOP-ENTRY[n]) for n in TOP-ENTRY)
        print(f"{nm:16s} " + " ".join(f"{abs(ndcg[nm][n]-TOP-ENTRY[n]):7.4f}" for n in TOP-ENTRY) + f"   sum {s:.4f}")

    Path("runs/quality").mkdir(parents=True, exist_ok=True)
    Path(f"runs/quality/recon_{tag}.json").write_text(json.dumps(
        {nm: {n: round(ndcg[nm][n], 5) for n in DS} for nm, *_ in configs}, indent=1) + "\n")


def build_tf():
    """Rewrite every generalization lead.bin as LEADI4 (2-bit title tf)."""
    from submission import lead_index
    R._LEAD_BONUS = 1.0
    for n in DS:
        idir = INDEX_ROOT / INDEX_DIR[n]
        R.load_index(str(idir))
        cpp = R._INDEX._cpp
        cpp.ensure_term_ids(); cpp.ensure_forward_index()
        toks = cpp.capture_lead_tokens(_corpus(n), 12)
        rows = lead_index.lead_sets(toks, cpp, 12, 8)
        blob = lead_index.encode(rows, cpp, tf_bits=1)  # LEADI5 (1-bit repeat)
        lead_index.save(blob, str(idir / lead_index.NAME))
        ndoc = sum(1 for r in rows if any(tf >= 2 for _, tf in r))
        print(f"  [{n:18s}] LEADI5  {len(rows)} docs  {ndoc} with a repeated lead term  "
              f"{len(blob)} B", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", default="")
    ap.add_argument("--bm25-dist", action="store_true")
    ap.add_argument("--build-tf", action="store_true")
    ap.add_argument("--extra", default="", help="ad-hoc configs: name:uw:fb[:g]")
    a = ap.parse_args()
    if a.bm25_dist:
        bm25_dist()
    if a.build_tf:
        build_tf()
    if a.configs or a.extra:
        cfgs = list(CONFIGS.get(a.configs, []))
        for spec in [s for s in a.extra.split(";") if s]:
            p = spec.split(",")
            nm, uw, fb = p[0], float(p[1]), float(p[2])
            g = p[3] if len(p) > 3 and p[3] else None
            bmp = float(p[4]) if len(p) > 4 and p[4] else 0.0
            raw = len(p) > 5 and p[5] in ("1", "raw", "True")
            cfgs.append((nm, uw, fb, g, bmp, raw))
        run_configs(cfgs, a.configs or "adhoc")


if __name__ == "__main__":
    main()
