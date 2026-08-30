#!/usr/bin/env python
"""Cross-dataset RM3 robustification experiments (plan Steps 3-8).

One global parameter set across every dataset, no dataset-name branching.
For each candidate, reports the plan's acceptance protocol: per-dataset
BM25 / PRF2 / RM3 / current-fusion / candidate nDCG@10 + MAP@10, plus
domain-level mean/median/worst gain and catastrophic-query counts.

Experiments:
  lambda_grid   RM3 lambda_original in {frozen, 0.6, 0.7, 0.8, 0.9}
  depth_grid    RM3 feedback_docs F in {5,10,20,40,60}
  anchor        original-query-anchored feedback-doc weighting (eta grid)  [not yet]

Usage:
  python -m scripts.generalization.robust_rm3_experiments \
      --experiment lambda_grid \
      --datasets trec-covid-local,touche-v2,quora,scifact,fiqa,nfcorpus,arguana,scidocs \
      --output runs/generalization/rm3_lambda_grid.json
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
from submission import retrieve as frozen

DATA = Path("data/generalization")
INDEX_ROOT = Path("runs/generalization")

# dataset dir -> index dir
INDEX_DIR = {
    "trec-covid-local": "trec_covid_index",
    "touche-v2": "touche_v2_index",
    "quora": "quora_index",
    "scifact": "scifact_index",
    "fiqa": "fiqa_index",
    "nfcorpus": "nfcorpus_index",
    "arguana": "arguana_index",
    "scidocs": "scidocs_index",
}
DEPTH = frozen._FUSION_DEPTH


def _files(dataset_dir: Path):
    meta = json.loads((dataset_dir / "meta.json").read_text(encoding="utf-8"))
    loc = meta.get("file_locations", {})
    return (
        (dataset_dir / loc.get("queries.tsv", "queries.tsv")).resolve(),
        (dataset_dir / loc.get("qrels.txt", "qrels.txt")).resolve(),
        (dataset_dir / loc.get("corpus.jsonl", "corpus.jsonl")).resolve(),
        meta,
    )


def _rrf(prf2, rm3, bm25, w_rm3, w_bm25, c=frozen._FUSION_C, k=10):
    agg = {}
    for r, (d, _s) in enumerate(prf2, 1):
        agg[d] = agg.get(d, 0.0) + 1.0 / (c + r)
    for r, (d, _s) in enumerate(rm3, 1):
        agg[d] = agg.get(d, 0.0) + w_rm3 / (c + r)
    if w_bm25:
        for r, (d, _s) in enumerate(bm25, 1):
            agg[d] = agg.get(d, 0.0) + w_bm25 / (c + r)
    return sorted(agg.items(), key=lambda x: (-x[1], x[0]))[:k]


def _mean_ndcg(evaluation, qids):
    return statistics.mean(evaluation["per_query"][q]["ndcg@10"] for q in qids)


def _cat(cand_pq, base_pq, qids):
    deltas = [cand_pq[q]["ndcg@10"] - base_pq[q]["ndcg@10"] for q in qids]
    ordered = sorted(deltas)
    p10 = ordered[max(0, int(0.10 * (len(ordered) - 1)))] if ordered else 0.0
    return {
        "helped": sum(x > 1e-9 for x in deltas),
        "hurt": sum(x < -1e-9 for x in deltas),
        "mean": round(statistics.mean(deltas), 5) if deltas else 0.0,
        "median": round(statistics.median(deltas), 5) if deltas else 0.0,
        "p10": round(p10, 4),
        "worst": round(min(deltas), 4) if deltas else 0.0,
        "le_005": sum(x <= -0.05 for x in deltas),
        "le_010": sum(x <= -0.10 for x in deltas),
        "le_020": sum(x <= -0.20 for x in deltas),
    }


def run_dataset(name: str, candidates: list[dict]) -> dict:
    dataset_dir = DATA / name
    qpath, qrpath, _corpus, meta = _files(dataset_dir)
    index_dir = INDEX_ROOT / INDEX_DIR[name]
    frozen.load_index(str(index_dir))
    cpp = frozen._INDEX._cpp
    queries = read_queries(str(qpath))
    qrels = read_qrels(str(qrpath))
    qids = [q for q, _ in queries if q in qrels]

    runs: dict[str, dict] = {"bm25": {}, "prf2": {}}
    rm3_runs: dict[tuple, dict] = {}
    cand_runs: dict[str, dict] = {c["label"]: {} for c in candidates}

    # a fusion config is (F, lambda, adapt_target, stab_demote, anchor_eta,
    # exp_cap_rho, bm25_reg_beta, cov_gamma); "frozen" RM3 (adapt 0, all
    # regularizers off) is always present so per_query_summary vs BM25 and
    # the frozen 2-arm fusion "current" both resolve.
    def _key(c):
        return (c.get("feedback_docs", frozen._RM3_FEEDBACK_DOCS),
                c.get("lambda_orig", frozen._RM3_LAMBDA_ORIG),
                c.get("adapt_target", 0), c.get("stab_demote", 1.0), c.get("anchor_eta", 0.0),
                c.get("exp_cap_rho", 0.0), c.get("bm25_reg_beta", 0.0), c.get("cov_gamma", 0.0))
    frozen_key = (frozen._RM3_FEEDBACK_DOCS, frozen._RM3_LAMBDA_ORIG, 0, 1.0, 0.0, 0.0, 0.0, 0.0)
    fusion_configs = {frozen_key: "frozen"}
    for c in candidates:
        fusion_configs.setdefault(_key(c), c["label"])

    t0 = time.perf_counter()
    for qid, text in queries:
        runs["bm25"][qid] = cpp.bm25_score(text, DEPTH, frozen._BM25_K1, frozen._BM25_B)
        prf2_by_key, rm3_by_key = {}, {}
        for key in fusion_configs:
            F, lam, adapt, stab, anch, cap_rho, reg_beta, cov_g = key
            p, r = cpp.prf2_rm3_fusion_score(
                text, DEPTH, frozen._BM25_K1, frozen._BM25_B,
                frozen._PRF2_FEEDBACK_DOCS, frozen._PRF2_EXPANSION_TERMS, frozen._PRF2_EXPANSION_WEIGHT,
                frozen._PRF2_SUPPORT_FRAC, True, frozen._PRF2_RANK_C, True, 0,
                F, frozen._RM3_FEEDBACK_TERMS, lam, frozen._RM3_MU, 1.0, False, 60.0,
                frozen._RM3_IDF_WEIGHT, frozen._RM3_MIN_SUPPORT, frozen._PRF2_RESCORE_POOL, adapt, stab, anch,
                cap_rho, reg_beta, cov_g,
            )
            prf2_by_key[key], rm3_by_key[key] = p, r
            rm3_runs.setdefault(key, {})[qid] = r[:10]
        runs["prf2"][qid] = prf2_by_key[frozen_key][:10]
        for c in candidates:
            k = _key(c)
            cand_runs[c["label"]][qid] = _rrf(
                prf2_by_key[k], rm3_by_key[k], runs["bm25"][qid],
                c.get("w_rm3", frozen._FUSION_W), c.get("w_bm25", 0.0))
    elapsed = time.perf_counter() - t0

    ev = {
        "bm25": evaluate_run(runs["bm25"], qrels, k=10),
        "prf2": evaluate_run({q: v[:10] for q, v in runs["prf2"].items()}, qrels, k=10),
    }
    for key, r in rm3_runs.items():
        ev[f"rm3::{key}"] = evaluate_run(r, qrels, k=10)
    for c in candidates:
        ev[c["label"]] = evaluate_run(cand_runs[c["label"]], qrels, k=10)
    # frozen current 2-arm fusion == candidate with label "current" must be supplied by caller

    bm25_pq = ev["bm25"]["per_query"]
    result = {
        "dataset": meta["ir_datasets_id"],
        "num_queries": len(qids),
        "mean_relevant_per_query": meta.get("mean_relevant_per_query"),
        "seconds": round(elapsed, 1),
        "aggregate": {},
        "vs_bm25": {},
        "vs_current": {},
    }
    for label in ["bm25", "prf2"] + [f"rm3::{k}" for k in rm3_runs] + [c["label"] for c in candidates]:
        a = ev[label]["aggregate"]
        result["aggregate"][label] = {"ndcg@10": a["ndcg@10"], "map@10": a["map@10"], "p@10": a["p@10"]}
        result["vs_bm25"][label] = _cat(ev[label]["per_query"], bm25_pq, qids)
    current_pq = ev["current"]["per_query"] if "current" in ev else None
    if current_pq:
        for c in candidates:
            result["vs_current"][c["label"]] = _cat(ev[c["label"]]["per_query"], current_pq, qids)
    return result


def build_candidates(experiment: str) -> list[dict]:
    frz = frozen._RM3_LAMBDA_ORIG
    cands = [{"label": "current"}]  # frozen 2-arm fusion
    if experiment == "lambda_grid":
        for lam in (frz, 0.6, 0.7, 0.8, 0.9):
            cands.append({"label": f"rm3_lambda_{lam}", "lambda_orig": lam})
    elif experiment == "depth_grid":
        for F in (5, 10, 20, 40, 60):
            cands.append({"label": f"rm3_F_{F}", "feedback_docs": F})
    elif experiment == "adapt_lambda":
        for T in (8, 10, 12, 15, 20):
            cands.append({"label": f"adapt_T{T}", "adapt_target": T})
        for wb in (0.05, 0.1):
            cands.append({"label": f"adapt_T15_bm25_{wb}", "adapt_target": 15, "w_bm25": wb})
    elif experiment == "prf2_stab":
        # PRF2 depth-stability demotion, always on top of the SHIPPED adaptive RM3 (T=15).
        cands.append({"label": "adapt_only", "adapt_target": 15})
        for sd in (0.5, 0.4, 0.3, 0.2, 0.0):
            cands.append({"label": f"adapt_stab{sd}", "adapt_target": 15, "stab_demote": sd})
        for sd in (0.5, 0.3):
            cands.append({"label": f"adapt_stab{sd}_bm25.1", "adapt_target": 15, "stab_demote": sd, "w_bm25": 0.1})
    elif experiment == "prf2_anchor":
        cands.append({"label": "adapt_only", "adapt_target": 15})
        for e in (0.5, 1.0, 1.5, 2.0, 3.0):
            cands.append({"label": f"adapt_anchor{e}", "adapt_target": 15, "anchor_eta": e})
        for e in (1.0, 2.0):
            cands.append({"label": f"adapt_anch{e}_bm25.1", "adapt_target": 15, "anchor_eta": e, "w_bm25": 0.1})
        cands.append({"label": "adapt_anch2_stab0.5", "adapt_target": 15, "anchor_eta": 2.0, "stab_demote": 0.5})
    elif experiment == "p1_cap":
        # FINAL_PRF2_ROBUSTNESS_PASS P1: per-document expansion-contribution
        # cap on the PRF2 arm, always on top of the SHIPPED adaptive RM3.
        cands.append({"label": "adapt_only", "adapt_target": 15})
        for rho in (0.5, 1.0, 2.0, 4.0):
            cands.append({"label": f"p1_rho{rho}", "adapt_target": 15, "exp_cap_rho": rho})
    elif experiment == "p2_bm25reg":
        # P2: BM25-rank prior on the PRF2 arm only, before RM3 fusion.
        cands.append({"label": "adapt_only", "adapt_target": 15})
        for beta in (0.05, 0.10, 0.20):
            cands.append({"label": f"p2_beta{beta}", "adapt_target": 15, "bm25_reg_beta": beta})
    elif experiment == "p3_coverage":
        # P3: result-side original-query coverage modulation of S_exp.
        cands.append({"label": "adapt_only", "adapt_target": 15})
        for g in (0.15, 0.25, 0.35, 0.5):
            cands.append({"label": f"p3_gamma{g}", "adapt_target": 15, "cov_gamma": g})
    elif experiment == "p_stack":
        # P5: at most two mechanisms, only tested after P1/P2/P3 alone.
        cands.append({"label": "adapt_only", "adapt_target": 15})
        for rho in (1.0, 2.0):
            for beta in (0.05, 0.10):
                cands.append({"label": f"p1_{rho}_p2_{beta}", "adapt_target": 15,
                              "exp_cap_rho": rho, "bm25_reg_beta": beta})
            for g in (0.25, 0.5):
                cands.append({"label": f"p1_{rho}_p3_{g}", "adapt_target": 15,
                              "exp_cap_rho": rho, "cov_gamma": g})
    else:
        raise SystemExit(f"unknown experiment {experiment!r}")
    return cands


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--datasets", required=True)
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args()

    candidates = build_candidates(args.experiment)
    names = args.datasets.split(",")
    per_dataset = {}
    for name in names:
        print(f"[{name}] ...", flush=True)
        per_dataset[name] = run_dataset(name, candidates)
        r = per_dataset[name]
        row = {lbl: round(r["aggregate"][lbl]["ndcg@10"], 5) for lbl in r["aggregate"]}
        print(f"  {json.dumps(row)}", flush=True)

    # cross-domain aggregation vs BM25 (exclude bm25/prf2/rm3 labels: candidates only)
    cand_labels = [c["label"] for c in candidates]
    domain_summary = {}
    for lbl in cand_labels:
        gains = [per_dataset[n]["aggregate"][lbl]["ndcg@10"] - per_dataset[n]["aggregate"]["bm25"]["ndcg@10"]
                 for n in names]
        maps = [per_dataset[n]["aggregate"][lbl]["map@10"] - per_dataset[n]["aggregate"]["bm25"]["map@10"]
                for n in names]
        cur = [per_dataset[n]["aggregate"][lbl]["ndcg@10"] - per_dataset[n]["aggregate"]["current"]["ndcg@10"]
               for n in names]
        cat_total = {k: sum(per_dataset[n]["vs_bm25"][lbl][k] for n in names)
                     for k in ("le_005", "le_010", "le_020")}
        domain_summary[lbl] = {
            "mean_gain_vs_bm25": round(statistics.mean(gains), 5),
            "median_gain_vs_bm25": round(statistics.median(gains), 5),
            "worst_gain_vs_bm25": round(min(gains), 5),
            "positive_domains": sum(g > 1e-9 for g in gains),
            "negative_domains": sum(g < -1e-9 for g in gains),
            "mean_map_gain_vs_bm25": round(statistics.mean(maps), 6),
            "mean_delta_vs_current": round(statistics.mean(cur), 5),
            "worst_delta_vs_current": round(min(cur), 5),
            "trec_gain_vs_bm25": round(gains[names.index("trec-covid-local")], 5) if "trec-covid-local" in names else None,
            "quora_gain_vs_bm25": round(gains[names.index("quora")], 5) if "quora" in names else None,
            "catastrophic_query_totals_vs_bm25": cat_total,
            "per_domain_gain_vs_bm25": {n: round(g, 5) for n, g in zip(names, gains)},
        }

    out = {"experiment": args.experiment, "git_commit": "f544589-work",
           "frozen_lambda": frozen._RM3_LAMBDA_ORIG, "frozen_F": frozen._RM3_FEEDBACK_DOCS,
           "per_dataset": per_dataset, "domain_summary": domain_summary}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    print("\n=== domain summary (candidate vs BM25 / vs current) ===")
    print(f"{'candidate':22s} {'meanG':>8s} {'medG':>8s} {'worstG':>8s} {'+dom':>5s} {'TREC':>8s} {'Quora':>8s} "
          f"{'vcur':>8s} {'cat20':>6s}")
    for lbl, s in domain_summary.items():
        print(f"{lbl:22s} {s['mean_gain_vs_bm25']:+8.4f} {s['median_gain_vs_bm25']:+8.4f} "
              f"{s['worst_gain_vs_bm25']:+8.4f} {s['positive_domains']:5d} "
              f"{(s['trec_gain_vs_bm25'] or 0):+8.4f} {(s['quora_gain_vs_bm25'] or 0):+8.4f} "
              f"{s['mean_delta_vs_current']:+8.4f} {s['catastrophic_query_totals_vs_bm25']['le_020']:6d}")


if __name__ == "__main__":
    main()
