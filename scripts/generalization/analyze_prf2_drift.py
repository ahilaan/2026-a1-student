#!/usr/bin/env python
"""Diagnose and robustify PRF2 negative transfer (SciFact / FiQA).

Uses Index.prf2_diagnostics() (mirrors the shipped PRF2 math + records the
hard-negative region and multi-depth support) and Index.rescore_query()
to prototype four candidate PRF2 robustifications entirely in Python:

  anchor   select/weight expansion by original-query-anchored support
           A(d,q)-weighted, eta grid
  hardneg  discount terms common in both the top-F feedback set AND the
           near-tail (ranks F..F+hard_neg) via a smoothed local log-odds
           trust multiplier
  masscap  shrink the flat expansion weight when few strong candidates
           survive (weak-support limiting)
  stable   keep only terms present at >= 2 feedback-depth checkpoints

Every candidate uses ONE global parameter set across all datasets and is
scored with harness.metrics. Research-only; no qrel information enters
the rankings.

    python -m scripts.generalization.analyze_prf2_drift --mode diagnose
    python -m scripts.generalization.analyze_prf2_drift --mode experiment \
        --output runs/generalization/prf2_drift.json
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

from harness.metrics import evaluate_run
from harness.trec_io import read_qrels, read_queries
from submission import retrieve as frozen

DATA = Path("data/generalization")
INDEX_ROOT = Path("runs/generalization")
INDEX_DIR = {
    "trec-covid-local": "trec_covid_index", "touche-v2": "touche_v2_index", "quora": "quora_index",
    "scifact": "scifact_index", "fiqa": "fiqa_index", "nfcorpus": "nfcorpus_index",
    "arguana": "arguana_index", "scidocs": "scidocs_index",
}
ZERO_SHOT = {
    "trec-covid-local": "trec_covid", "touche-v2": "touche_v2", "quora": "quora", "scifact": "scifact",
    "fiqa": "fiqa", "nfcorpus": "nfcorpus", "arguana": "arguana", "scidocs": "scidocs",
}
PP = dict(k1=2.4, b=0.6, fd=frozen._PRF2_FEEDBACK_DOCS, et=frozen._PRF2_EXPANSION_TERMS,
          ew=frozen._PRF2_EXPANSION_WEIGHT, sf=frozen._PRF2_SUPPORT_FRAC, rw=True, rc=frozen._PRF2_RANK_C,
          tid=True, wm=0, rp=frozen._PRF2_RESCORE_POOL, hn=120)
ALL_DS = ["trec-covid-local", "touche-v2", "quora", "scifact", "fiqa", "nfcorpus", "arguana", "scidocs"]


def _files(name):
    meta = json.loads((DATA / name / "meta.json").read_text(encoding="utf-8"))
    loc = meta.get("file_locations", {})
    return ((DATA / name / loc.get("queries.tsv", "queries.tsv")).resolve(),
            (DATA / name / loc.get("qrels.txt", "qrels.txt")).resolve())


def _diag(cpp, text):
    return cpp.prf2_diagnostics(text, PP["k1"], PP["b"], PP["fd"], PP["et"], PP["ew"], PP["sf"],
                                PP["rw"], PP["rc"], PP["tid"], PP["wm"], PP["rp"], PP["hn"])


def _sigmoid(x):
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, x))))


def _cands(d):
    """list of per-candidate dicts from a Prf2Diag."""
    out = []
    F = max(1, d.feedback_docs_used)
    H = max(1, d.hard_neg_docs_used)
    for i in range(len(d.cand_terms)):
        out.append({
            "term": d.cand_terms[i], "support": d.cand_support[i], "dc": d.cand_doc_count[i],
            "idf": d.cand_idf[i], "df": d.cand_df[i], "sel": d.cand_sel[i], "selected": d.cand_selected[i],
            "anchored": d.cand_anchored_support[i], "hn_support": d.cand_hardneg_support[i],
            "hn_dc": d.cand_hardneg_doc_count[i], "F": F, "H": H,
            "dc_ck": (d.cand_dc_d10[i], d.cand_dc_d20[i], d.cand_dc_d40[i], d.cand_dc_d60[i]),
            "sup_ck": (d.cand_support_d10[i], d.cand_support_d20[i], d.cand_support_d40[i], d.cand_support_d60[i]),
        })
    return out


def _base_weights(cpp, text):
    qtf = {}
    for t in cpp.analyze(text):
        qtf[t] = qtf.get(t, 0) + 1
    return {k: float(v) for k, v in qtf.items()}


# ---- expansion-set builders (one global param set) ----
def exp_shipped(cands, ew):
    picks = sorted((c for c in cands), key=lambda c: -c["sel"])[:30]
    return {c["term"]: ew for c in picks}


def exp_anchor(cands, ew, eta, eps=0.15):
    scored = [(c, c["sel"] * (eps + (c["anchored"] / c["support"] if c["support"] else 0.0)) ** eta) for c in cands]
    picks = sorted(scored, key=lambda x: -x[1])[:30]
    return {c["term"]: ew for c, _ in picks}


def exp_hardneg(cands, ew, alpha, soft=True, floor=0.0):
    """C(t) = local log-odds of top-F support vs near-tail support.
    trust = floor + (1-floor)*sigmoid(C).  hn_dc/hn_support cover the
    near-tail window recorded by prf2_diagnostics (ranks F..F+hard_neg)."""
    out = {}
    scored = []
    for c in cands:
        r, R = c["dc"], c["F"]
        h, H = c["hn_dc"], c["H"]
        C = (math.log((r + alpha) / (R - r + alpha)) - math.log((h + alpha) / (H - h + alpha)))
        trust = (floor + (1.0 - floor) * _sigmoid(C)) if soft else (1.0 if C > 0 else 0.0)
        scored.append((c, c["sel"], trust))
    scored.sort(key=lambda x: -x[1])
    for c, _s, trust in scored[:30]:
        if not soft and trust == 0.0:
            continue
        out[c["term"]] = ew * trust if soft else ew
    return out


def exp_stable(cands, ew, min_ck, soft=False, demote=0.5):
    """keep / demote expansion terms by how many depth checkpoints
    (F=10/20/40/60) they are present in with doc_count>=2."""
    picks = sorted((c for c in cands), key=lambda c: -c["sel"])[:30]
    out = {}
    for c in picks:
        present = sum(1 for x in c["dc_ck"] if x >= 2)
        if present >= min_ck:
            out[c["term"]] = ew
        elif soft:
            out[c["term"]] = ew * demote
    return out


def exp_stable_scaled(cands, ew, gamma):
    """weight = ew * (present/4)^gamma -- smooth, no threshold."""
    picks = sorted((c for c in cands), key=lambda c: -c["sel"])[:30]
    out = {}
    for c in picks:
        present = sum(1 for x in c["dc_ck"] if x >= 2)
        out[c["term"]] = ew * (max(present, 1) / 4.0) ** gamma
    return out


def exp_stable_anchor(cands, ew, min_ck, demote, eta, eps=0.15):
    """stability soft-demotion + anchored selection order."""
    scored = [(c, c["sel"] * (eps + (c["anchored"] / c["support"] if c["support"] else 0.0)) ** eta) for c in cands]
    picks = [c for c, _ in sorted(scored, key=lambda x: -x[1])[:30]]
    out = {}
    for c in picks:
        present = sum(1 for x in c["dc_ck"] if x >= 2)
        out[c["term"]] = ew if present >= min_ck else ew * demote
    return out


CANDIDATES = {
    "shipped": [("shipped", dict())],
    "stable": [("stable_ck4_soft", dict(min_ck=4, soft=True, demote=0.5)),
               ("stable_ck4_d0.3", dict(min_ck=4, soft=True, demote=0.3)),
               ("stable_ck4_d0.0", dict(min_ck=4, soft=True, demote=0.0)),
               ("stable_ck34", dict(min_ck=4, soft=True, demote=0.5))],  # dup control
    "stable_anchor": [("sta_ck4_d0.5_e1", dict(min_ck=4, demote=0.5, eta=1.0)),
                      ("sta_ck4_d0.5_e2", dict(min_ck=4, demote=0.5, eta=2.0)),
                      ("sta_ck4_d0.3_e1", dict(min_ck=4, demote=0.3, eta=1.0))],
}
BUILDERS = {"shipped": exp_shipped, "stable": exp_stable, "stable_anchor": exp_stable_anchor}


def run(mode, datasets, output):
    zs = {n: json.loads((INDEX_ROOT / f"{ZERO_SHOT[n]}.zero_shot.json").read_text()) for n in datasets}
    per_dataset = {}
    labels = ["shipped"] + [lab for fam in CANDIDATES for lab, _ in CANDIDATES[fam] if fam != "shipped"]
    for name in datasets:
        qpath, qrpath = _files(name)
        frozen.load_index(str(INDEX_ROOT / INDEX_DIR[name]))
        cpp = frozen._INDEX._cpp
        queries = read_queries(str(qpath))
        qrels = read_qrels(str(qrpath))
        bm25_pq = zs[name]["systems"]["bm25"]["per_query"]
        prf2_pq = zs[name]["systems"]["prf2"]["per_query"]
        runs = {lab: {} for lab in labels}
        feats = []
        for qid, text in queries:
            if qid not in qrels:
                continue
            d = _diag(cpp, text)
            cs = _cands(d)
            base = _base_weights(cpp, text)
            for fam, variants in CANDIDATES.items():
                for lab, kw in variants:
                    ext = BUILDERS[fam](cs, PP["ew"], **kw)
                    w = list(base.items()) + [(t, v) for t, v in ext.items() if t not in base]
                    runs[lab][qid] = cpp.rescore_query(text, w, 10, PP["k1"], PP["b"], PP["rp"])[:10]
            if mode == "diagnose" and qid in prf2_pq:
                sel = [c for c in cs if c["selected"]]
                junk = sum(1 for c in sel if (c["hn_dc"] / c["H"]) >= (c["dc"] / c["F"]))
                feats.append({
                    "qid": qid, "prf2_delta": prf2_pq[qid]["ndcg@10"] - bm25_pq[qid]["ndcg@10"],
                    "mean_fb_qcov": statistics.mean(d.fb_qcoverage) if d.fb_qcoverage else 0.0,
                    "top_fb_qcov": d.fb_qcoverage[0] if d.fb_qcoverage else 0.0,
                    "shipped_M": d.shipped_M, "cand_pool": len(cs),
                    "sel_mean_idf": statistics.mean(c["idf"] for c in sel) if sel else 0.0,
                    "junk_frac": junk / max(1, len(sel)),
                    "exp_over_query_mass": d.exp_mass_final / d.orig_mass_final if d.orig_mass_final else 0.0,
                    "prf2_bm25_overlap": len(set(d.prf2_top10) & set(d.bm25_top10)) / 10.0,
                    "sum_sel_top30": sum(sorted((c["sel"] for c in cs), reverse=True)[:30]),
                })
        ev = {lab: evaluate_run(runs[lab], qrels, k=10) for lab in labels}
        base_pq = zs[name]["systems"]["bm25"]["per_query"]
        cur_pq = ev["shipped"]["per_query"]
        row = {"dataset": zs[name]["dataset"]["ir_datasets_id"], "aggregate": {}, "vs_bm25": {}, "vs_shipped": {}}
        for lab in labels:
            a = ev[lab]["aggregate"]
            row["aggregate"][lab] = {"ndcg@10": a["ndcg@10"], "map@10": a["map@10"]}
            dv = [ev[lab]["per_query"][q]["ndcg@10"] - base_pq[q]["ndcg@10"] for q in cur_pq]
            row["vs_bm25"][lab] = {"mean": round(statistics.mean(dv), 5), "worst": round(min(dv), 4),
                                   "le_020": sum(x <= -0.2 for x in dv)}
            sv = [ev[lab]["per_query"][q]["ndcg@10"] - cur_pq[q]["ndcg@10"] for q in cur_pq]
            row["vs_shipped"][lab] = {"mean": round(statistics.mean(sv), 5),
                                      "helped": sum(x > 1e-9 for x in sv), "hurt": sum(x < -1e-9 for x in sv)}
        if feats:
            row["diagnose"] = feats
        per_dataset[name] = row
        print(f"[{name}] " + "  ".join(
            f"{lab}={row['aggregate'][lab]['ndcg@10']:.4f}" for lab in ("shipped",) + tuple(l for l in labels if l != "shipped")))

    out = {"mode": mode, "param_set": PP, "per_dataset": per_dataset}
    if output:
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        Path(output).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    # cross-domain summary
    print("\n=== candidate vs shipped (mean ndcg@10 delta per dataset) ===")
    hdr = f"{'candidate':16s}" + "".join(f"{n[:9]:>10s}" for n in datasets) + f"{'meanD':>9s}{'worstD':>9s}"
    print(hdr)
    for lab in labels:
        deltas = [per_dataset[n]["aggregate"][lab]["ndcg@10"] - per_dataset[n]["aggregate"]["shipped"]["ndcg@10"]
                  for n in datasets]
        print(f"{lab:16s}" + "".join(f"{x:+10.4f}" for x in deltas)
              + f"{statistics.mean(deltas):+9.4f}{min(deltas):+9.4f}")

    if mode == "diagnose":
        print("\n=== diagnose: feature means, PRF2-hurt vs PRF2-helped (SciFact+FiQA pooled) ===")
        pooled = [f for n in datasets if n in ("scifact", "fiqa") for f in per_dataset[n].get("diagnose", [])]
        hurt = [f for f in pooled if f["prf2_delta"] < -1e-9]
        helped = [f for f in pooled if f["prf2_delta"] > 1e-9]
        keys = [k for k in pooled[0] if k not in ("qid", "prf2_delta")] if pooled else []
        for k in keys:
            h = statistics.mean(f[k] for f in hurt) if hurt else 0
            g = statistics.mean(f[k] for f in helped) if helped else 0
            print(f"  {k:24s} hurt={h:8.4f}  helped={g:8.4f}  (n_hurt={len(hurt)} n_helped={len(helped)})")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["diagnose", "experiment"], default="experiment")
    ap.add_argument("--datasets", default=",".join(ALL_DS))
    ap.add_argument("--output", default=None)
    args = ap.parse_args()
    run(args.mode, args.datasets.split(","), args.output)


if __name__ == "__main__":
    main()
