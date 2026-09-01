#!/usr/bin/env python
"""LEAD SELECTIVE-GATING campaign -- Phase A: oracle headroom + promotion forensics.

For every query on every generalization collection (quora skipped -- no
lead.bin, LEADI5 == B0 there), computes:
  * per-query nDCG@10 for B0 (lead off) and LEADI5 (lead on, repeat_sqrt2),
    from ONE production fusion pass (the lead bonus is purely additive at
    the final RRF step, so both rankings come from the same arms).
  * oracle(q) = max(nDCG_B0, nDCG_LEADI5)  ->  headroom = oracle - LEADI5.
  * every top-10 change: for each doc that ENTERED or LEFT the top-10 --
    its B0 final-fusion rank, its raw IDF lead-coverage, whether a matched
    lead term repeats, and its qrel grade.

Gate (user's spec): headroom ~<=0.0005 eqavg  -> stop, no recoverable quality.
                     headroom  0.003-0.006+   -> selective policy worth pursuing.

  python -m scripts.quality.lead_oracle              # full run
  python -m scripts.quality.lead_oracle --datasets trec-covid-local,scifact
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
import submission.custom_scorer as CS

DATA = Path("data/generalization")
DS = ["trec-covid-local", "touche-v2", "scifact", "fiqa", "nfcorpus", "arguana", "scidocs",
      "cranfield", "cacm"]
BEIR7 = ["trec-covid-local", "touche-v2", "scifact", "fiqa", "nfcorpus", "arguana", "scidocs"]
G_REP = 1.4142135623730951  # repeat_sqrt2 g(tf>=2)


def _files(n):
    d = DATA / n
    m = json.loads((d / "meta.json").read_text(encoding="utf-8")).get("file_locations", {})
    return d / m.get("queries.tsv", "queries.tsv"), d / m.get("qrels.txt", "qrels.txt")


def _fuse_full(prf, rm3, bm25, lb):
    """Copy of retrieve._rrf_fuse WITHOUT the [:k] truncation -> full order."""
    c = R._FUSION_C
    fused = {}
    if bm25 and R._FUSION_W_BM25:
        for rank, (d, _s) in enumerate(bm25, start=1):
            fused[d] = fused.get(d, 0.0) + R._FUSION_W_BM25 / (c + rank)
    for rank, (d, _s) in enumerate(prf, start=1):
        fused[d] = fused.get(d, 0.0) + R._FUSION_W_PRF2 / (c + rank)
    for rank, (d, _s) in enumerate(rm3, start=1):
        fused[d] = fused.get(d, 0.0) + R._FUSION_W_RM3 / (c + rank)
    if lb:
        for d, bonus in lb.items():
            if d in fused:
                fused[d] += bonus
    return sorted(fused.items(), key=lambda ds: (-ds[1], ds[0]))


def _prod_fusion(query, depth=100):
    return CS.prf2_rm3_fusion_score(
        query, depth, k1=R._BM25_K1, b=R._BM25_B,
        p_feedback_docs=R._PRF2_FEEDBACK_DOCS, p_expansion_terms=R._PRF2_EXPANSION_TERMS,
        p_expansion_weight=R._PRF2_EXPANSION_WEIGHT, p_support_frac=R._PRF2_SUPPORT_FRAC,
        p_rank_weight=True, p_rank_c=R._PRF2_RANK_C, p_tf_in_doc=True, p_weight_mode=0,
        r_feedback_docs=R._RM3_FEEDBACK_DOCS, r_feedback_terms=R._RM3_FEEDBACK_TERMS,
        r_lambda_orig=R._RM3_LAMBDA_ORIG, r_mu=R._RM3_MU, r_idf_weight=R._RM3_IDF_WEIGHT,
        r_min_support=R._RM3_MIN_SUPPORT, rescore_pool=R._PRF2_RESCORE_POOL,
        r_adapt_target=R._RM3_ADAPT_TARGET, p_stab_demote=R._PRF2_STAB_DEMOTE,
        p_anchor_eta=R._PRF2_ANCHOR_ETA, p_exp_cap_rho=R._PRF2_EXP_CAP_RHO,
        p_bm25_reg_beta=R._PRF2_BM25_REG_BETA, p_cov_gamma=R._PRF2_COV_GAMMA,
        p_emit_bm25=True, lead_upstream_w=0.0, lead_q_ids=[], lead_q_idf=[],
        lead_q_mass=0.0, bmp_delta=0.0, r_raw_posterior=False)


def _pctl(xs, p):
    if not xs:
        return None
    xs = sorted(xs)
    i = min(len(xs) - 1, int(round(p / 100.0 * (len(xs) - 1))))
    return xs[i]


def run(datasets):
    R._LEAD_BONUS = 0.003
    R._LEAD_TF_MODE = "repeat_sqrt2"
    R._LEAD_UPSTREAM_W = 0.0

    summary = {}
    events = []          # per entered/left doc
    perq_all = []        # per query
    sanity_fail = 0
    for n in datasets:
        qp, qr = _files(n)
        qrels = read_qrels(str(qr))
        queries = [(qid, t) for qid, t in read_queries(str(qp)) if qid in qrels]
        R.load_index(str(INDEX_ROOT / INDEX_DIR[n]))
        assert R._LEAD_CPP_READY, f"{n}: lead cpp not ready"
        cpp = R._INDEX._cpp

        b0_run, l5_run = {}, {}
        nchg = nimp = nwor = 0
        for i, (qid, text) in enumerate(queries):
            prf, rm3, bm25 = _prod_fusion(text)
            if not prf and not rm3:
                top = [d for d, _ in bm25[:10]]
                b0_run[qid] = [(d, 1.0 / (r + 1)) for r, d in enumerate(top)]
                l5_run[qid] = list(b0_run[qid])
                continue
            qid_idf, qmass = R._lead_query_ctx(text)
            q_ids = list(qid_idf.keys())
            q_idf = [qid_idf[j] for j in q_ids]

            b0_full = _fuse_full(prf, rm3, bm25, None)
            lb = {}          # production bonus (repeat_sqrt2)
            braw = {}        # bonus with rep_mult=1.0
            raw_cov = {}      # IDF-weighted coverage fraction in [0,1]
            if R._LEAD_BONUS and qmass > 0.0 and q_ids:
                cand = {d for d, _ in prf} | {d for d, _ in rm3} | {d for d, _ in bm25}
                cl = list(cand)
                bprod = cpp.lead_bonuses(cl, q_ids, q_idf, R._LEAD_BONUS / qmass, G_REP)
                braw_l = cpp.lead_bonuses(cl, q_ids, q_idf, R._LEAD_BONUS / qmass, 1.0)
                lb = {d: b for d, b in zip(cl, bprod) if b}
                braw = {d: b for d, b in zip(cl, braw_l) if b}
                raw_cov = {d: b / R._LEAD_BONUS for d, b in braw.items()}  # = hit_raw / qmass
            l5_full = _fuse_full(prf, rm3, bm25, lb)

            b0_top = [d for d, _ in b0_full[:10]]
            l5_top = [d for d, _ in l5_full[:10]]
            b0_run[qid] = [(d, s) for d, s in b0_full[:10]]
            l5_run[qid] = [(d, s) for d, s in l5_full[:10]]

            # sanity: our replicated LEADI5 top-10 == production retrieve()
            if i < 6:
                prod = [d for d, _ in R.retrieve(text, 10)]
                if prod != l5_top:
                    globals()["_SANITY"] = globals().get("_SANITY", 0) + 1
                    print(f"  !! sanity mismatch {n}/{qid}: prod {prod[:5]} vs repl {l5_top[:5]}", flush=True)

            if b0_top == l5_top:
                continue
            nchg += 1
            b0_rank = {d: r + 1 for r, (d, _) in enumerate(b0_full)}
            entered = [d for d in l5_top if d not in b0_top]
            left = [d for d in b0_top if d not in l5_top]
            for d in entered:
                events.append(dict(ds=n, qid=qid, kind="enter",
                                   b0_rank=b0_rank.get(d, 9999),
                                   cov=round(raw_cov.get(d, 0.0), 4),
                                   repeat=bool(lb.get(d, 0.0) > braw.get(d, 0.0) + 1e-15),
                                   rel=int(qrels[qid].get(d, 0))))
            for d in left:
                events.append(dict(ds=n, qid=qid, kind="left",
                                   b0_rank=b0_rank.get(d, 9999),
                                   cov=round(raw_cov.get(d, 0.0), 4), repeat=False,
                                   rel=int(qrels[qid].get(d, 0))))

        ev_b0 = evaluate_run(b0_run, qrels, k=10)["per_query"]
        ev_l5 = evaluate_run(l5_run, qrels, k=10)["per_query"]
        rows = []
        for qid in b0_run:
            a = ev_b0[qid]["ndcg@10"]
            b = ev_l5[qid]["ndcg@10"]
            rows.append((qid, a, b))
            perq_all.append(dict(ds=n, qid=qid, b0=round(a, 5), l5=round(b, 5), d=round(b - a, 5)))
            if abs(b - a) > 1e-9:
                if b > a:
                    nimp += 1
                else:
                    nwor += 1
        mb0 = statistics.mean(a for _, a, _ in rows)
        ml5 = statistics.mean(b for _, _, b in rows)
        mor = statistics.mean(max(a, b) for _, a, b in rows)
        posd = sum(b - a for _, a, b in rows if b > a)
        negd = sum(b - a for _, a, b in rows if b < a)
        summary[n] = dict(nq=len(rows), b0=round(mb0, 5), l5=round(ml5, 5),
                          oracle=round(mor, 5), headroom=round(mor - ml5, 5),
                          l5_minus_b0=round(ml5 - mb0, 5),
                          changed=nchg, improved=nimp, worsened=nwor,
                          pos_sum=round(posd, 4), neg_sum=round(negd, 4))
        s = summary[n]
        print(f"[{n:18s}] nq={s['nq']:4d}  B0={s['b0']:.4f}  LEADI5={s['l5']:.4f} "
              f"(Δ{s['l5_minus_b0']:+.4f})  oracle={s['oracle']:.4f}  "
              f"HEADROOM={s['headroom']:+.4f}   chg={s['changed']} imp={s['improved']} wor={s['worsened']}",
              flush=True)

    # ---- aggregates ----
    def agg(keys):
        return {
            "b0": round(statistics.mean(summary[n]["b0"] for n in keys), 5),
            "l5": round(statistics.mean(summary[n]["l5"] for n in keys), 5),
            "oracle": round(statistics.mean(summary[n]["oracle"] for n in keys), 5),
            "headroom": round(statistics.mean(summary[n]["headroom"] for n in keys), 5),
        }
    beir = agg([n for n in BEIR7 if n in datasets])
    all9 = agg(list(datasets))
    wk = [n for n in datasets if PW.get(n, 0) > 0]
    wsum = sum(PW[n] for n in wk)
    proxy = {
        "b0": round(sum(PW[n] * summary[n]["b0"] for n in wk) / wsum, 5),
        "l5": round(sum(PW[n] * summary[n]["l5"] for n in wk) / wsum, 5),
        "oracle": round(sum(PW[n] * summary[n]["oracle"] for n in wk) / wsum, 5),
        "headroom": round(sum(PW[n] * summary[n]["headroom"] for n in wk) / wsum, 5),
    }
    print("\n=== AGGREGATE ===")
    for tag, a in (("BEIR-7 eqavg", beir), ("all-9 eqavg", all9), ("BEIR proxy (PW)", proxy)):
        print(f"  {tag:16s}  B0 {a['b0']:.4f}   LEADI5 {a['l5']:.4f}   oracle {a['oracle']:.4f}"
              f"   HEADROOM {a['headroom']:+.4f}")

    # ---- promotion forensics ----
    ent = [e for e in events if e["kind"] == "enter"]
    lft = [e for e in events if e["kind"] == "left"]
    # per-query improvement sign, keyed (ds,qid)
    qsign = {(r["ds"], r["qid"]): r["d"] for r in perq_all}
    ent_good_q = [e for e in ent if qsign.get((e["ds"], e["qid"]), 0.0) > 1e-9]
    ent_bad_q = [e for e in ent if qsign.get((e["ds"], e["qid"]), 0.0) < -1e-9]
    ent_rel = [e for e in ent if e["rel"] > 0]
    ent_non = [e for e in ent if e["rel"] == 0]

    def dist(name, arr):
        rk = [e["b0_rank"] for e in arr]
        cv = [e["cov"] for e in arr]
        rp = sum(1 for e in arr if e["repeat"])
        rl = sum(1 for e in arr if e["rel"] > 0)
        print(f"  {name:28s} n={len(arr):5d}  b0_rank[min/p25/med/p75/p90/max]="
              f"{_pctl(rk,0)}/{_pctl(rk,25)}/{_pctl(rk,50)}/{_pctl(rk,75)}/{_pctl(rk,90)}/{_pctl(rk,100)}"
              f"  cov_med={_pctl(cv,50)}  repeat={rp}/{len(arr)}  rel={rl}/{len(arr)}")

    print("\n=== ENTERED-DOC forensics (B0 final-fusion rank of docs the lead bonus pushed into top-10) ===")
    dist("all entered", ent)
    dist("entered & query IMPROVED", ent_good_q)
    dist("entered & query WORSENED", ent_bad_q)
    dist("entered & doc RELEVANT", ent_rel)
    dist("entered & doc NON-relevant", ent_non)
    print("\n=== LEFT-DOC forensics (docs knocked OUT of top-10) ===")
    dist("all left", lft)
    dist("left & doc RELEVANT (harm)", [e for e in lft if e["rel"] > 0])
    dist("left & doc NON-relevant", [e for e in lft if e["rel"] == 0])

    Path("runs/quality").mkdir(parents=True, exist_ok=True)
    Path("runs/quality/lead_oracle.json").write_text(json.dumps(
        dict(summary=summary, aggregate=dict(beir7=beir, all9=all9, proxy=proxy),
             events=events, perq=perq_all), indent=1) + "\n", encoding="utf-8")
    print(f"\nwrote runs/quality/lead_oracle.json  ({len(events)} swap events, {len(perq_all)} queries)")
    print(f"sanity mismatches: {globals().get('_SANITY', 0)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default=",".join(DS))
    a = ap.parse_args()
    run([x for x in a.datasets.split(",") if x])


if __name__ == "__main__":
    main()
