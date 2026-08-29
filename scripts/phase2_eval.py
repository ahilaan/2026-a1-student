#!/usr/bin/env python
"""
scripts/phase2_eval.py — the common Phase 2 experiment harness.

Every Phase 2 optimization plugs into this module. It provides:

  * build_or_load_index()  — a scratchpad-cached persistent index keyed by
    analyzer config + a hash of the compiled _core extension, so repeated
    experiments that share an analyzer don't pay the ~20s build each time.
  * run_scorer()           — run any registered scorer over the dev topics.
  * per_topic_metrics()    — nDCG@10 / MAP@10 per topic (harness-identical).
  * repeated_nested_cv()   — repeated topic-level nested 5-fold CV across
    several deterministic seeds, paired against the frozen shipped
    baseline (PLAN §4.3).
  * paired_bootstrap()     — how often a paired per-topic delta is > 0.
  * classify_evidence()    — STRONG / MEDIUM / WEAK / REJECT (PLAN §4.3).
  * write_result()         — one JSON per experiment under runs/phase2/,
    in the schema PLAN §4.2 specifies.

The frozen baseline is the currently-shipped scorer (PRF, the constants in
submission/retrieve.py) evaluated in-process on data/full — cached to
runs/phase2/_baseline_per_topic.json on first use.

CLI (single-config evaluation + full JSON record):

    python scripts/phase2_eval.py --name rm3_probe \\
        --scorer rm3 --params '{"feedback_docs":20,"feedback_terms":50,"lambda_orig":0.6}' \\
        --analyzer stopwords+stem

Sweep scripts (scripts/phase2_*.py) import this module directly.
"""
import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from harness.metrics import average_precision, ndcg_at_k
from harness.trec_io import read_qrels, read_queries
from submission.indexer import InvertedIndex

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SCRATCH = os.environ.get(
    "PHASE2_SCRATCH",
    r"C:/Users/HP/AppData/Local/Temp/claude/c--Users-HP-Downloads-col764-a1-2026-a1-student"
    r"/c41d021d-49b5-445d-a668-4d6ecc5fd951/scratchpad/phase2_idx",
)
# When run under WSL the Windows scratch path above is invalid; fall back.
if not os.path.isdir(os.path.dirname(SCRATCH)) and os.path.isdir("/tmp"):
    SCRATCH = "/tmp/phase2_idx"

PHASE2_DIR = os.path.join(REPO, "runs", "phase2")

FULL_CORPUS = os.path.join(REPO, "data", "full", "corpus.jsonl")
FULL_QUERIES = os.path.join(REPO, "data", "full", "queries_dev.tsv")
FULL_QRELS = os.path.join(REPO, "data", "full", "qrels_dev.txt")
TOY_CORPUS = os.path.join(REPO, "data", "toy", "corpus.jsonl")
TOY_QUERIES = os.path.join(REPO, "data", "toy", "queries_dev.tsv")
TOY_QRELS = os.path.join(REPO, "data", "toy", "qrels_dev.txt")

ANALYZERS = {
    "none": {"remove_stopwords": False, "stem": False},
    "stopwords": {"remove_stopwords": True, "stem": False},
    "stem": {"remove_stopwords": False, "stem": True},
    "stopwords+stem": {"remove_stopwords": True, "stem": True},
    "compound": {"remove_stopwords": True, "stem": True, "emit_compounds": True},
    "compound+dropdigit": {"remove_stopwords": True, "stem": True, "emit_compounds": True,
                           "drop_compound_digits": True},
    "alias": {"remove_stopwords": True, "stem": True, "extract_aliases": True, "alias_min_support": 5},
}

# Frozen shipped baseline (submission/retrieve.py constants as of the
# phase2-baseline-0.7314 tag).
SHIP = dict(k1=2.4, b=0.6, feedback_docs=60, expansion_terms=20, expansion_weight=0.25)
CV_SEEDS = [13, 42, 73, 101, 2026]


# --------------------------------------------------------------------------
# Index build / cache
# --------------------------------------------------------------------------

def _core_hash() -> str:
    so = None
    for name in os.listdir(os.path.join(REPO, "submission")):
        if name.startswith("_core") and name.endswith(".so"):
            so = os.path.join(REPO, "submission", name)
    if so is None:
        return "nocore"
    h = hashlib.sha1()
    h.update(str(os.path.getmtime(so)).encode())
    h.update(str(os.path.getsize(so)).encode())
    return h.hexdigest()[:12]


def build_or_load_index(analyzer: str = "stopwords+stem", capture_positions: bool = False,
                        corpus: str = FULL_CORPUS, force: bool = False):
    """Return (cpp_index, meta). meta has build_seconds (None if loaded
    from cache), index_size_bytes, index_dir. Cached per (analyzer,
    positions, corpus, _core hash)."""
    cfg = ANALYZERS[analyzer]
    sig = hashlib.sha1(
        f"{analyzer}|{capture_positions}|{os.path.abspath(corpus)}|{_core_hash()}".encode()
    ).hexdigest()[:16]
    index_dir = os.path.join(SCRATCH, sig)
    meta_path = os.path.join(index_dir, "_phase2meta.json")

    if force or not os.path.exists(meta_path):
        os.makedirs(index_dir, exist_ok=True)
        for f in os.listdir(index_dir):
            os.remove(os.path.join(index_dir, f))
        idx = InvertedIndex()
        t0 = time.perf_counter()
        idx.build_from_path(corpus, remove_stopwords=cfg["remove_stopwords"], stem=cfg["stem"],
                            capture_positions=capture_positions,
                            emit_compounds=cfg.get("emit_compounds", False),
                            drop_compound_digits=cfg.get("drop_compound_digits", False),
                            extract_aliases=cfg.get("extract_aliases", False),
                            alias_min_support=cfg.get("alias_min_support", 5))
        build_s = time.perf_counter() - t0
        idx.save(index_dir, with_positions=capture_positions)
        size = _dir_size(index_dir)
        with open(meta_path, "w") as fh:
            json.dump({"analyzer": analyzer, "capture_positions": capture_positions,
                       "build_seconds": build_s, "index_size_bytes": size}, fh)

    with open(meta_path) as fh:
        m = json.load(fh)
    idx = InvertedIndex.load(index_dir)
    idx._cpp.ensure_forward_index()
    m["index_dir"] = index_dir
    return idx._cpp, m


def _dir_size(path: str) -> int:
    total = 0
    for dp, _dn, fns in os.walk(path):
        for fn in fns:
            if fn == "_phase2meta.json":
                continue
            fp = os.path.join(dp, fn)
            if not os.path.islink(fp):
                total += os.path.getsize(fp)
    return total


# --------------------------------------------------------------------------
# Scorer registry — maps a name + params dict to a callable (query, k) -> list
# --------------------------------------------------------------------------

def make_scorer(cpp, name: str, params: dict) -> Callable[[str, int], List[Tuple[str, float]]]:
    p = dict(params)
    if name == "bm25":
        k1 = p.get("k1", SHIP["k1"]); b = p.get("b", SHIP["b"])
        return lambda q, k: cpp.bm25_score(q, k, k1, b)
    if name == "prf":  # the shipped heuristic PRF
        k1 = p.get("k1", SHIP["k1"]); b = p.get("b", SHIP["b"])
        fd = p.get("feedback_docs", SHIP["feedback_docs"])
        et = p.get("expansion_terms", SHIP["expansion_terms"])
        ew = p.get("expansion_weight", SHIP["expansion_weight"])
        dh = int(p.get("dedup_hamming", 0))
        fdh = int(p.get("final_dedup_hamming", 0))
        fdp = float(p.get("final_dedup_penalty", 0.0))
        aw = float(p.get("alias_weight", 0.0))
        eng = int(p.get("engine", 0))
        return lambda q, k: cpp.prf_score(q, k, k1, b, fd, et, ew, dh, fdh, fdp, aw, eng)
    if name == "rm3":
        return _rm3_scorer(cpp, p)
    if name == "bo1":
        return _bo1_scorer(cpp, p)
    if name == "prf2":
        return _prf2_scorer(cpp, p)
    if name == "qld":
        k1 = p.get("k1", SHIP["k1"]); b = p.get("b", SHIP["b"])
        mu = float(p.get("mu", 1500.0)); pool = int(p.get("pool", 300))
        return lambda q, k: cpp.qld_score(q, k, k1, b, mu, pool)
    if name == "dph":
        k1 = p.get("k1", SHIP["k1"]); b = p.get("b", SHIP["b"])
        pool = int(p.get("pool", 300))
        return lambda q, k: cpp.dph_score(q, k, k1, b, pool)
    if name == "sdm":
        k1 = p.get("k1", SHIP["k1"]); b = p.get("b", SHIP["b"])
        lo = float(p.get("lambda_ordered", 0.1)); lu = float(p.get("lambda_unordered", 0.05))
        ow = int(p.get("ordered_window", 1)); uw = int(p.get("unordered_window", 8))
        pool = int(p.get("pool", 100)); base_prf = bool(p.get("base_prf", True))
        fF = int(p.get("prf_feedback_docs", SHIP["feedback_docs"]))
        fM = int(p.get("prf_expansion_terms", SHIP["expansion_terms"]))
        fw = float(p.get("prf_expansion_weight", SHIP["expansion_weight"]))
        return lambda q, k: cpp.sdm_score(q, k, k1, b, lo, lu, ow, uw, pool, base_prf, fF, fM, fw)
    raise ValueError(f"unknown scorer {name!r}")


def _prf2_scorer(cpp, p):
    k1 = p.get("k1", SHIP["k1"]); b = p.get("b", SHIP["b"])
    fd = int(p.get("feedback_docs", 60))
    et = int(p.get("expansion_terms", 20))
    ew = float(p.get("expansion_weight", 0.25))
    sf = float(p.get("support_frac", 0.3))
    rw = bool(p.get("rank_weight", False))
    rc = float(p.get("rank_c", 10.0))
    tfd = bool(p.get("tf_in_doc", False))
    wm = int(p.get("weight_mode", 0))
    return lambda q, k: cpp.prf2_score(q, k, k1, b, fd, et, ew, sf, rw, rc, tfd, wm)


def _rm3_scorer(cpp, p):
    k1 = p.get("k1", SHIP["k1"]); b = p.get("b", SHIP["b"])
    fd = int(p.get("feedback_docs", 20))
    ft = int(p.get("feedback_terms", 50))
    lo = float(p.get("lambda_orig", 0.6))
    mu = float(p.get("mu", 1000.0))
    temp = float(p.get("temp", 1.0))
    rank_weight = bool(p.get("rank_weight", False))
    rank_c = float(p.get("rank_c", 60.0))
    idfw = float(p.get("idf_weight", 0.0))
    msup = float(p.get("min_support", 0.0))
    rpool = int(p.get("rescore_pool", 0))
    return lambda q, k: cpp.rm3_score(q, k, k1, b, fd, ft, lo, mu, temp, rank_weight, rank_c, idfw, msup, rpool)


def _bo1_scorer(cpp, p):
    k1 = p.get("k1", SHIP["k1"]); b = p.get("b", SHIP["b"])
    fd = int(p.get("feedback_docs", 10))
    ft = int(p.get("feedback_terms", 20))
    ew = float(p.get("expansion_weight", 0.4))
    return lambda q, k: cpp.bo1_score(q, k, k1, b, fd, ft, ew)


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------

def run_scorer(scorer: Callable[[str, int], List[Tuple[str, float]]],
               queries: Sequence[Tuple[str, str]], k: int = 10) -> Dict[str, list]:
    return {qid: scorer(text, k) for qid, text in queries}


def per_topic_metrics(run: Dict[str, list], qrels: dict) -> Dict[str, Dict[str, float]]:
    out = {}
    for qid, ranked in run.items():
        if qid not in qrels:
            continue
        ids = [d for d, _s in ranked]
        out[qid] = {"ndcg10": ndcg_at_k(ids, qrels[qid], k=10),
                    "map10": average_precision(ids[:10], qrels[qid])}
    return out


def mean_metric(per_topic: Dict[str, Dict[str, float]], qids: Sequence[str], key: str = "ndcg10") -> float:
    vals = [per_topic[q][key] for q in qids if q in per_topic]
    return statistics.mean(vals) if vals else 0.0


# --------------------------------------------------------------------------
# Repeated nested CV
# --------------------------------------------------------------------------

def _folds(qids: List[str], seed: int, n: int = 5) -> List[List[str]]:
    import random
    qids = sorted(qids)
    random.Random(seed).shuffle(qids)
    out: List[List[str]] = [[] for _ in range(n)]
    for i, q in enumerate(qids):
        out[i % n].append(q)
    return out


def repeated_nested_cv(per_topic_by_key: Dict[tuple, Dict[str, Dict[str, float]]],
                       baseline_per_topic: Dict[str, Dict[str, float]],
                       qids: List[str], seeds: Sequence[int] = CV_SEEDS,
                       n_folds: int = 5, metric: str = "ndcg10") -> dict:
    """For each seed, split topics into n_folds; on each outer fold select
    the key that maximizes mean metric on the OTHER folds, evaluate on the
    held-out fold, and record the paired delta vs the frozen baseline on
    those same held-out topics."""
    keys = list(per_topic_by_key.keys())
    fold_deltas: List[float] = []
    selections: List[tuple] = []
    per_seed = []
    for seed in seeds:
        folds = _folds(qids, seed, n_folds)
        seed_deltas = []
        for held in folds:
            train = [q for f in folds if f is not held for q in f]
            best = max(keys, key=lambda kk: mean_metric(per_topic_by_key[kk], train, metric))
            sel = mean_metric(per_topic_by_key[best], held, metric)
            base = mean_metric(baseline_per_topic, held, metric)
            fold_deltas.append(sel - base)
            seed_deltas.append(sel - base)
            selections.append(best)
        per_seed.append({"seed": seed, "mean_delta": statistics.mean(seed_deltas)})
    from collections import Counter
    sel_counts = Counter(selections)
    return {
        "seeds": list(seeds),
        "fold_deltas": fold_deltas,
        "mean_delta_ndcg10": statistics.mean(fold_deltas),
        "median_delta_ndcg10": statistics.median(fold_deltas),
        "min_fold_delta": min(fold_deltas),
        "positive_fold_fraction": sum(1 for d in fold_deltas if d > 1e-9) / len(fold_deltas),
        "per_seed": per_seed,
        "selection_counts": [{"key": list(kk), "count": c} for kk, c in sel_counts.most_common()],
    }


def paired_bootstrap(best_per_topic: Dict[str, Dict[str, float]],
                     baseline_per_topic: Dict[str, Dict[str, float]],
                     qids: List[str], n: int = 10000, seed: int = 0,
                     metric: str = "ndcg10") -> dict:
    import random
    rng = random.Random(seed)
    common = [q for q in qids if q in best_per_topic and q in baseline_per_topic]
    diffs = [best_per_topic[q][metric] - baseline_per_topic[q][metric] for q in common]
    m = len(diffs)
    pos = 0
    means = []
    for _ in range(n):
        s = sum(diffs[rng.randrange(m)] for _ in range(m)) / m
        means.append(s)
        if s > 0:
            pos += 1
    means.sort()
    return {
        "observed_mean_delta": statistics.mean(diffs),
        "prob_delta_positive": pos / n,
        "ci95": [means[int(0.025 * n)], means[int(0.975 * n)]],
    }


def classify_evidence(full_dev_delta: float, cv: dict, systems_cost_note: str = "") -> str:
    pos = cv["positive_fold_fraction"]
    mean_d = cv["mean_delta_ndcg10"]
    if full_dev_delta <= -0.003 or mean_d < -0.003:
        return "REJECT"
    if full_dev_delta >= 0.010 and pos >= 0.85 and mean_d > 0:
        return "STRONG"
    if full_dev_delta > 0 and pos >= 0.6 and mean_d > 0:
        return "MEDIUM"
    return "WEAK"


# --------------------------------------------------------------------------
# Baseline cache
# --------------------------------------------------------------------------

def frozen_baseline_per_topic(cpp=None) -> Dict[str, Dict[str, float]]:
    path = os.path.join(PHASE2_DIR, "_baseline_per_topic.json")
    if os.path.exists(path):
        with open(path) as fh:
            return json.load(fh)
    if cpp is None:
        cpp, _ = build_or_load_index("stopwords+stem")
    queries = read_queries(FULL_QUERIES)
    qrels = read_qrels(FULL_QRELS)
    scorer = make_scorer(cpp, "prf", SHIP)
    pt = per_topic_metrics(run_scorer(scorer, queries), qrels)
    os.makedirs(PHASE2_DIR, exist_ok=True)
    with open(path, "w") as fh:
        json.dump(pt, fh, indent=1)
    return pt


# --------------------------------------------------------------------------
# Full experiment record
# --------------------------------------------------------------------------

def evaluate_config(name: str, scorer_name: str, params: dict, analyzer: str = "stopwords+stem",
                    grid: Optional[List[dict]] = None, capture_positions: bool = False,
                    notes: str = "", ship: bool = False, measure_latency: bool = True) -> dict:
    """Evaluate one scorer config (and an optional grid of sibling configs
    for the nested-CV selection step) and write runs/phase2/<name>.json."""
    cpp, idxmeta = build_or_load_index(analyzer, capture_positions)
    queries = read_queries(FULL_QUERIES)
    qrels = read_qrels(FULL_QRELS)
    qids = [q for q, _ in queries]
    toy_queries = read_queries(TOY_QUERIES)
    toy_qrels = read_qrels(TOY_QRELS)

    baseline_pt = frozen_baseline_per_topic(cpp)

    scorer = make_scorer(cpp, scorer_name, params)
    t0 = time.perf_counter()
    run = run_scorer(scorer, queries)
    elapsed = time.perf_counter() - t0
    pt = per_topic_metrics(run, qrels)
    full_ndcg = mean_metric(pt, qids, "ndcg10")
    full_map = mean_metric(pt, qids, "map10")

    base_ndcg = mean_metric(baseline_pt, qids, "ndcg10")
    base_map = mean_metric(baseline_pt, qids, "map10")

    # toy
    toy_cpp, _ = build_or_load_index(analyzer, capture_positions, corpus=TOY_CORPUS)
    toy_scorer = make_scorer(toy_cpp, scorer_name, params)
    toy_pt = per_topic_metrics(run_scorer(toy_scorer, toy_queries), toy_qrels)
    toy_qids = [q for q, _ in toy_queries]

    # grid for nested CV
    grid = grid or [params]
    per_topic_by_key = {}
    for gp in grid:
        gk = tuple(sorted(gp.items()))
        gs = make_scorer(cpp, scorer_name, gp)
        per_topic_by_key[gk] = per_topic_metrics(run_scorer(gs, queries), qrels)
    cv = repeated_nested_cv(per_topic_by_key, baseline_pt, qids)
    boot = paired_bootstrap(pt, baseline_pt, qids)

    ranking_identical = _ranking_identical(run, _baseline_run(cpp, queries))

    per_topic_deltas = {q: pt[q]["ndcg10"] - baseline_pt[q]["ndcg10"] for q in qids if q in pt}

    result = {
        "name": name,
        "git_commit": _git_commit(),
        "scorer": scorer_name,
        "parameters": params,
        "analyzer": analyzer,
        "full_dev": {"ndcg10": full_ndcg, "map10": full_map},
        "baseline_full_dev": {"ndcg10": base_ndcg, "map10": base_map},
        "delta_full_dev": {"ndcg10": full_ndcg - base_ndcg, "map10": full_map - base_map},
        "toy": {"ndcg10": mean_metric(toy_pt, toy_qids, "ndcg10"),
                "map10": mean_metric(toy_pt, toy_qids, "map10")},
        "repeated_cv": cv,
        "paired_bootstrap": boot,
        "per_topic_deltas": per_topic_deltas,
        "worst_topics": sorted(per_topic_deltas.items(), key=lambda kv: kv[1])[:5],
        "best_topics": sorted(per_topic_deltas.items(), key=lambda kv: -kv[1])[:5],
        "index_size_bytes": idxmeta["index_size_bytes"],
        "build_seconds": idxmeta.get("build_seconds"),
        "mean_query_ms": elapsed / len(queries) * 1000,
        "ranking_identical_to_baseline": ranking_identical,
        "evidence": classify_evidence(full_ndcg - base_ndcg, cv),
        "ship": ship,
        "notes": notes,
    }
    os.makedirs(PHASE2_DIR, exist_ok=True)
    with open(os.path.join(PHASE2_DIR, f"{name}.json"), "w") as fh:
        json.dump(result, fh, indent=2)
    return result


def _baseline_run(cpp, queries):
    scorer = make_scorer(cpp, "prf", SHIP)
    return run_scorer(scorer, queries)


def _ranking_identical(run_a, run_b) -> bool:
    if set(run_a) != set(run_b):
        return False
    for qid in run_a:
        a = [d for d, _ in run_a[qid]]
        b = [d for d, _ in run_b[qid]]
        if a != b:
            return False
    return True


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO).decode().strip()
    except Exception:
        return "unknown"


def print_summary(r: dict) -> None:
    d = r["delta_full_dev"]
    cv = r["repeated_cv"]
    print("=" * 68)
    print(f"{r['name']}  [{r['scorer']}]  {r['parameters']}")
    print("-" * 68)
    print(f"full-dev nDCG@10 : {r['full_dev']['ndcg10']:.4f}   (baseline {r['baseline_full_dev']['ndcg10']:.4f}"
          f"  delta {d['ndcg10']:+.4f})")
    print(f"full-dev MAP@10  : {r['full_dev']['map10']:.4f}   (baseline {r['baseline_full_dev']['map10']:.4f}"
          f"  delta {d['map10']:+.4f})")
    print(f"toy nDCG@10      : {r['toy']['ndcg10']:.4f}")
    print(f"repeated CV      : mean dNDCG {cv['mean_delta_ndcg10']:+.4f}  median {cv['median_delta_ndcg10']:+.4f}"
          f"  min-fold {cv['min_fold_delta']:+.4f}  pos-frac {cv['positive_fold_fraction']:.2f}")
    print(f"bootstrap        : P(delta>0)={r['paired_bootstrap']['prob_delta_positive']:.3f}"
          f"  CI95 {[round(x,4) for x in r['paired_bootstrap']['ci95']]}")
    print(f"mean query ms    : {r['mean_query_ms']:.2f}   index bytes {r['index_size_bytes']:,}")
    print(f"ranking==baseline: {r['ranking_identical_to_baseline']}")
    print(f"EVIDENCE         : {r['evidence']}")
    print(f"worst topics     : {[(q, round(v,3)) for q, v in r['worst_topics']]}")
    print(f"best topics      : {[(q, round(v,3)) for q, v in r['best_topics']]}")
    print("=" * 68)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--scorer", required=True)
    ap.add_argument("--params", default="{}")
    ap.add_argument("--analyzer", default="stopwords+stem")
    ap.add_argument("--grid", default=None, help="JSON list of param dicts for the nested-CV selection step")
    ap.add_argument("--positions", action="store_true")
    ap.add_argument("--notes", default="")
    ap.add_argument("--ship", action="store_true")
    args = ap.parse_args()
    grid = json.loads(args.grid) if args.grid else None
    r = evaluate_config(args.name, args.scorer, json.loads(args.params), args.analyzer,
                        grid=grid, capture_positions=args.positions, notes=args.notes, ship=args.ship)
    print_summary(r)


if __name__ == "__main__":
    main()
