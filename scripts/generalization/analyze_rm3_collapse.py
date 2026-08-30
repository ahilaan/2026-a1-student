#!/usr/bin/env python
"""Step 2: deep diagnosis of why corrected RM3 collapses on a dataset.

Runs Index.rm3_diagnostics() (which mirrors the production RM3 math exactly)
for every query, joins it with per-query nDCG@10 from the frozen zero-shot
report, and reports:

  * correlation of RM3 nDCG delta vs BM25 with every diagnostic feature
  * the worst-N RM3 queries with full internal state
  * aggregate answers to the Step-2 questions

Research-only. qrels are used only to score; the RM3 rankings themselves
use no qrel information.

    python -m scripts.generalization.analyze_rm3_collapse \
        --dataset-dir data/generalization/quora \
        --index-dir runs/generalization/quora_index \
        --zero-shot runs/generalization/quora.zero_shot.json \
        --output runs/generalization/quora.rm3_collapse.json --worst 50
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from harness.trec_io import read_queries
from submission import retrieve as frozen

# The RM3 arm exactly as the shipped fusion invokes it.
RM3 = dict(k1=frozen._BM25_K1, b=frozen._BM25_B, feedback_docs=frozen._RM3_FEEDBACK_DOCS,
           feedback_terms=frozen._RM3_FEEDBACK_TERMS, lambda_orig=frozen._RM3_LAMBDA_ORIG,
           mu=frozen._RM3_MU, temp=1.0, rank_weight=False, rank_c=60.0,
           idf_weight=frozen._RM3_IDF_WEIGHT, min_support=frozen._RM3_MIN_SUPPORT,
           rescore_pool=frozen._RM3_RESCORE_POOL)


def _pearson(xs, ys):
    n = len(xs)
    if n < 3:
        return None
    mx, my = statistics.mean(xs), statistics.mean(ys)
    sx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    sy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if sx == 0 or sy == 0:
        return None
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (sx * sy)


def _spearman(xs, ys):
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r
    return _pearson(ranks(xs), ranks(ys))


def features(diag) -> dict:
    fb_pdq = list(diag.fb_pdq)
    fb_cov = list(diag.fb_qcoverage)
    exp_fw = list(diag.exp_final_weight)
    exp_sup = list(diag.exp_doc_support)
    n_q = len(diag.query_terms)
    per_query_mass = diag.orig_mass_final / n_q if n_q else 0.0
    bm25_10 = set(diag.bm25_top10)
    rm3_10 = set(diag.rm3_top10)
    exp_prm = list(diag.exp_prm)
    entropy = 0.0
    for p in exp_prm:
        if p > 0:
            entropy -= p * math.log(p)
    return {
        "n_query_terms": n_q,
        "mean_query_idf": statistics.mean(diag.query_idf) if diag.query_idf else 0.0,
        "min_query_idf": min(diag.query_idf) if diag.query_idf else 0.0,
        "feedback_docs_used": diag.feedback_docs_used,
        "expansion_terms_scanned": diag.expansion_terms_scanned,
        "candidate_pool_size": diag.candidate_pool_size,
        "num_expansion_terms": len(diag.exp_terms),
        "max_pdq": max(fb_pdq) if fb_pdq else 0.0,
        "top2_pdq_mass": sum(sorted(fb_pdq, reverse=True)[:2]) if fb_pdq else 0.0,
        "pdq_effective_docs": (1.0 / sum(p * p for p in fb_pdq)) if fb_pdq and sum(p * p for p in fb_pdq) else 0.0,
        "mean_fb_qcoverage": statistics.mean(fb_cov) if fb_cov else 0.0,
        "min_fb_qcoverage": min(fb_cov) if fb_cov else 0.0,
        "top_fb_qcoverage": fb_cov[0] if fb_cov else 0.0,
        "background_mass": diag.background_mass,
        "expansion_mass_ratio": (diag.exp_mass_final / diag.orig_mass_final) if diag.orig_mass_final else 0.0,
        "max_exp_weight": max(exp_fw) if exp_fw else 0.0,
        "max_exp_weight_vs_query_term": (max(exp_fw) / per_query_mass) if exp_fw and per_query_mass else 0.0,
        "top_exp_prm": max(exp_prm) if exp_prm else 0.0,
        "exp_prm_entropy": entropy,
        "mean_exp_doc_support": statistics.mean(exp_sup) if exp_sup else 0.0,
        "min_exp_doc_support": min(exp_sup) if exp_sup else 0.0,
        "rm3_bm25_top10_overlap": len(bm25_10 & rm3_10) / 10.0,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset-dir", required=True, type=Path)
    ap.add_argument("--index-dir", required=True, type=Path)
    ap.add_argument("--zero-shot", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--worst", type=int, default=50)
    args = ap.parse_args()

    meta = json.loads((args.dataset_dir / "meta.json").read_text(encoding="utf-8"))
    loc = meta.get("file_locations", {})
    queries = read_queries(str((args.dataset_dir / loc.get("queries.tsv", "queries.tsv")).resolve()))
    report = json.loads(args.zero_shot.read_text(encoding="utf-8"))
    bm25_pq = report["systems"]["bm25"]["per_query"]
    rm3_pq = report["systems"]["rm3"]["per_query"]
    prf2_pq = report["systems"]["prf2"]["per_query"]

    frozen.load_index(str(args.index_dir))
    cpp = frozen._INDEX._cpp

    rows = []
    feat_names = None
    for qid, text in queries:
        if qid not in bm25_pq:
            continue
        d = cpp.rm3_diagnostics(text, RM3["k1"], RM3["b"], RM3["feedback_docs"], RM3["feedback_terms"],
                                RM3["lambda_orig"], RM3["mu"], RM3["temp"], RM3["rank_weight"], RM3["rank_c"],
                                RM3["idf_weight"], RM3["min_support"], RM3["rescore_pool"])
        f = features(d)
        feat_names = list(f)
        rows.append({
            "query_id": qid, "query": text,
            "bm25_ndcg": bm25_pq[qid]["ndcg@10"],
            "rm3_ndcg": rm3_pq[qid]["ndcg@10"],
            "prf2_ndcg": prf2_pq[qid]["ndcg@10"],
            "rm3_delta": rm3_pq[qid]["ndcg@10"] - bm25_pq[qid]["ndcg@10"],
            "prf2_delta": prf2_pq[qid]["ndcg@10"] - bm25_pq[qid]["ndcg@10"],
            "features": f,
            "expansion_terms": [
                {"term": t, "sel": s, "pwr": p, "pwc": c, "idf": i, "df": df, "ctf": ctf,
                 "doc_support": ds, "prm": prm, "final_weight": fw}
                for t, s, p, c, i, df, ctf, ds, prm, fw in zip(
                    d.exp_terms, d.exp_sel, d.exp_pwr, d.exp_pwc, d.exp_idf, d.exp_df, d.exp_ctf,
                    d.exp_doc_support, d.exp_prm, d.exp_final_weight)
            ],
            "query_terms": list(zip(d.query_terms, [round(x, 3) for x in d.query_idf])),
            "fb_pdq": [round(x, 4) for x in d.fb_pdq],
            "fb_qcoverage": [round(x, 3) for x in d.fb_qcoverage],
            "fb_ext_ids": list(d.fb_ext_ids[:10]),
            "bm25_top10": list(d.bm25_top10),
            "rm3_top10": list(d.rm3_top10),
            "orig_mass_final": d.orig_mass_final,
            "exp_mass_final": d.exp_mass_final,
        })

    deltas = [r["rm3_delta"] for r in rows]
    correlations = {}
    for name in feat_names:
        xs = [r["features"][name] for r in rows]
        correlations[name] = {"pearson": _pearson(xs, deltas), "spearman": _spearman(xs, deltas)}

    hurt = [r for r in rows if r["rm3_delta"] < -1e-9]
    helped = [r for r in rows if r["rm3_delta"] > 1e-9]
    rows_by_delta = sorted(rows, key=lambda r: r["rm3_delta"])

    def agg(rs, key):
        vals = [r["features"][key] for r in rs]
        return round(statistics.mean(vals), 4) if vals else None

    summary = {
        "dataset": meta["ir_datasets_id"],
        "num_queries": len(rows),
        "rm3_helped": len(helped),
        "rm3_hurt": len(hurt),
        "rm3_catastrophic_le_020": sum(r["rm3_delta"] <= -0.20 for r in rows),
        "mean_rm3_delta": round(statistics.mean(deltas), 5),
        "correlation_rm3_delta_vs_feature": dict(
            sorted(correlations.items(),
                   key=lambda kv: -(abs(kv[1]["spearman"]) if kv[1]["spearman"] is not None else 0))),
        "feature_means_hurt_vs_helped": {
            name: {"hurt": agg(hurt, name), "helped": agg(helped, name), "all": agg(rows, name)}
            for name in feat_names
        },
        "worst_queries": rows_by_delta[: args.worst],
        "best_queries": list(reversed(rows_by_delta[-min(args.worst, len(rows)):])),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"{meta['ir_datasets_id']}: {len(rows)} queries, RM3 hurt {len(hurt)}, "
          f"catastrophic(<=-0.20) {summary['rm3_catastrophic_le_020']}, mean delta {summary['mean_rm3_delta']}")
    print("\ntop |spearman| features vs RM3 delta:")
    for name, c in list(summary["correlation_rm3_delta_vs_feature"].items())[:12]:
        fm = summary["feature_means_hurt_vs_helped"][name]
        print(f"  {name:32s} r={c['pearson']!s:>8.8}  rho={c['spearman']!s:>8.8}  "
              f"hurt={fm['hurt']}  helped={fm['helped']}")


if __name__ == "__main__":
    main()
