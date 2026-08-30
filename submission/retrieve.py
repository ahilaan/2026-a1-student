"""
submission/retrieve.py — THE REQUIRED COMPETITION ENTRYPOINT.

The grading harness only ever imports and calls the three functions below.
Their names and signatures are fixed by the assignment (Section 5,
"Submission Interface & Conformance Checking") — do not rename them,
change their signatures, or move them out of this file.

Architecture: all real indexing/scoring work happens in the C++ core
under submission/cpp/ (analyzer, inverted index, persistence, Boolean/
VSM/BM25), reached through the compiled submission._core extension built
by setup.py (see docs/SUBMISSION_INTERFACE.md, "Compiled extensions").
This file and the other submission/*.py
modules are thin Python adapters: build_index() hands the parsed corpus
to InvertedIndex.build()+save(); load_index() reconstructs it and wires
bm25.py/boolean_vsm.py's module-level state; retrieve() calls the wired
scorer.

    build_index(corpus_path: str, index_dir: str) -> None
        Runs once, in its own process, before load_index() ever runs.
    load_index(index_dir: str) -> None
        Runs once, in a fresh process, before any retrieve() calls.
    retrieve(query: str, k: int = 10) -> List[Tuple[str, float]]
        Runs once per query, after load_index() in the same process.
"""
import os
from typing import List, Optional, Tuple

from submission import bm25, boolean_vsm, custom_scorer
from submission.indexer import InvertedIndex

# Analyzer + BM25 config, chosen by scripts/tune_bm25.py's 5-fold
# held-out parameter validation over the released dev topics (data/full/),
# not a single dev-set grid search -- see the script's module docstring
# and the run this was selected from (runs/tuning_results.json) for the
# full methodology and results. All 5 folds independently selected
# this same analyzer config and b, with k1 clustered at 2.0-2.4; a wider
# k1 sweep (up to 10.0) confirmed nDCG@10 peaks smoothly at k1=2.4 rather
# than being cut off at a grid edge. Full-dev-set nDCG@10 with this
# config alone (no PRF yet): 0.6685 (vs. 0.5607 for the untuned
# k1=1.2/b=0.75, no-stopword, no-stem starting point).
_ANALYZER_REMOVE_STOPWORDS = True
_ANALYZER_STEM = True
_BM25_K1 = 2.4
_BM25_B = 0.6

# Pseudo-relevance feedback (submission/cpp/custom_scorer.cpp's
# prf_score), chosen by scripts/tune_prf.py's 5-fold held-out validation
# (same fold split as the BM25 tuning above) over the tuned-BM25 base --
# see scripts/error_analysis.py for why: the worst dev topics showed
# genuine, recurring vocabulary
# mismatch (e.g. "COVID-19"/"SARS-CoV-2"/"coronavirus" tokenizing to
# disjoint terms), which is exactly the failure mode PRF targets. Unlike
# every other idea tried (query-term coverage, BM25+VSM fusion, BM25+/L,
# positional proximity -- all rejected, see runs/*_ablation.json), this
# one clears a real significance bar: all 5 outer CV folds show a
# POSITIVE paired delta over the plain-BM25 baseline on the SAME
# held-out topics (range +0.030 to +0.101, mean +0.063, std 0.028 --
# a paired t-stat of ~5 on 4 df), not just a better full-dev-set number.
# Full-dev-set nDCG@10 with PRF on top of the tuned BM25 base: 0.7314
# (+0.0629 / +9.4% over the 0.6685 base). See runs/prf_ablation.json.
_PRF_FEEDBACK_DOCS = 60
_PRF_EXPANSION_TERMS = 20
_PRF_EXPANSION_WEIGHT = 0.25

# --- Arm 1: the heuristic PRF with weighted feedback evidence (prf2_score).
# Each feedback doc's vote for an expansion term is weighted by
# 1/(rank_c + rank) instead of a flat count and damped by 1 + ln tf(w,d)
# (the two deficiencies the plan's PRF section calls out). Stronger
# first arm than plain prf_score for the fusion below, though noisier on
# its own. Params from the coarse PRF2 sweep; the fusion result is
# insensitive to the exact PRF2 config.
_PRF2_FEEDBACK_DOCS = 60
_PRF2_EXPANSION_TERMS = 30
_PRF2_EXPANSION_WEIGHT = 0.20
_PRF2_SUPPORT_FRAC = 0.20
_PRF2_RANK_C = 10.0
_PRF2_RESCORE_POOL = 500  # same pooled final re-score as the RM3 arm

# PRF2 arm robustification: NOT SHIPPED. The SciFact / FiQA negative
# transfer (fusion −0.023 nDCG@10 vs BM25 each) is PRF2 topic drift, but
# no low-capacity PRF2-internal mechanism fixes it through the RRF fusion
# without violating the TREC-COVID guardrail — depth-stability demotion
# (_PRF2_STAB_DEMOTE) helps SciFact/FiQA fusion +0.0016 but costs TREC
# −0.0044; hard-negative contrast fixes SciFact/FiQA (+0.015/+0.017) but
# destroys TREC (−0.021); IDF-anchored feedback docs (_PRF2_ANCHOR_ETA)
# help TREC/Touché but not SciFact. The knobs stay in custom_scorer.cpp
# (opt-in, default off = byte-identical) for the report ablation. See
# ROBUST_PRF_GENERALIZATION_LOG.md §M.
_PRF2_STAB_DEMOTE = 1.0
_PRF2_ANCHOR_ETA = 0.0

# --- Arm 2: an RM3-style weighted relevance model (rm3_score) with the
# Codex background-smoothing fix. The heuristic arm above and this
# probabilistic model make different mistakes; RM3 recovers topics where
# flat count*IDF term selection drifts, and vice versa. RM3 uses an
# IDF-lifted candidate selection (idf_weight=0.5) + a 15% feedback-doc
# support gate; its final weighted-BM25 pass scores only the first-pass
# top-500 (rescore_pool) -- exact for those docs, ~2x faster, top-10
# identical on every dev query.
_RM3_FEEDBACK_DOCS = 50
_RM3_FEEDBACK_TERMS = 15
_RM3_LAMBDA_ORIG = 0.5
_RM3_MU = 1000.0
_RM3_IDF_WEIGHT = 0.5
_RM3_MIN_SUPPORT = 0.15
# The combined fusion pass (prf2_rm3_fusion_score) pools the SAME first-pass
# top-N for both arms, so the two RESCORE_POOL constants must agree.
_RM3_RESCORE_POOL = _PRF2_RESCORE_POOL

# Cross-dataset robustification (GENERALIZATION_AUDIT_LOG.md §H,
# ROBUST_PRF_GENERALIZATION_LOG.md §C/D/F). On terse / sparse-relevance
# workloads (reproduced decisively on Quora: 523k docs, corrected RM3
# -0.293 nDCG@10 vs BM25) the min_support gate leaves RM3 with only 1-2
# surviving expansion candidates, and the interpolation's |Q|-rescale then
# hands those 1-2 generic terms the full weight of the original query.
# When fewer than _RM3_ADAPT_TARGET candidates survive, RM3 shrinks the
# expansion mass (1-lambda) toward 0 in proportion to M/target, falling
# back to the original query. Every one of the 8 audited collections
# except Quora keeps all 15 candidates on 100% of queries, so this is
# BYTE-IDENTICAL there (TREC-COVID/Touché/SciFact/FiQA/NFCorpus/ArguAna/
# SCIDOCS: 0 queries changed) while Quora recovers to -0.003 vs BM25.
# target == _RM3_FEEDBACK_TERMS, so "full expansion" is the frozen model.
_RM3_ADAPT_TARGET = _RM3_FEEDBACK_TERMS

# --- Reciprocal-rank fusion (Cormack et al. 2009):
#   score(d) = 1/(c + rank_prf2(d)) + w / (c + rank_rm3(d)).
# c is the standard stabiliser (60); w=0.4 on the RM3 arm was CV-selected
# (picked on all 25 held-out folds). PRF2 ⊕ RM3 lifts full-dev nDCG@10
# 0.7314 -> 0.7493 (+0.0179) and MAP@10 0.0181 -> 0.0195, and -- unlike
# every other Phase-2 quality idea -- holds up under repeated nested topic
# CV: mean dNDCG@10 +0.0179, median +0.0174, positive on 84% of held-out
# folds (5 seeds x 5 folds), paired-bootstrap P(mean delta > 0) = 0.94.
# See scripts/codex_fusion*.py, CODEX_AUDIT_LOG.md D.3/D.7,
# runs/codex_audit/fusion*.json.
_FUSION_W = 0.4
_FUSION_C = 60.0
_FUSION_DEPTH = 100

_INDEX: Optional[InvertedIndex] = None


def build_index(corpus_path: str, index_dir: str) -> None:
    """Build the C++ inverted index and persist it to `index_dir`. Runs
    once, in its own process, before load_index() ever runs — nothing
    held only in memory here survives into load_index(). The corpus
    itself is streamed directly from disk in C++ (InvertedIndex.
    build_from_path) rather than parsed into Python objects first and
    then copied across the pybind11 boundary — at the scale of the real
    assignment corpus (500K+ documents), that would double memory for no
    benefit.
    """
    os.makedirs(index_dir, exist_ok=True)

    index = InvertedIndex()
    index.build_from_path(corpus_path, remove_stopwords=_ANALYZER_REMOVE_STOPWORDS, stem=_ANALYZER_STEM)
    index.save(index_dir)


def load_index(index_dir: str) -> None:
    """Reconstruct the index purely from `index_dir` (fresh process, no
    memory of build_index()) and wire it into the bm25/boolean_vsm/
    custom_scorer adapters that retrieve() uses."""
    global _INDEX
    _INDEX = InvertedIndex.load(index_dir)
    bm25.build(_INDEX)
    boolean_vsm.build(_INDEX)
    custom_scorer.build(_INDEX)
    # Both feedback scorers need the forward index (doc -> terms, to
    # inspect feedback documents); rm3_score also needs the term-id / CTF
    # arrays. Both are normally built lazily on first use — force them here
    # so the one-time O(total postings) cost is paid during load_index()
    # (not timed against the leaderboard) rather than landing on whichever
    # query happens to run first (which IS timed).
    _INDEX._cpp.ensure_forward_index()
    _INDEX._cpp.ensure_term_ids()


def _rrf_fuse(prf_ranked, rm3_ranked, k):
    """score(d) = 1/(c + rank_prf) + w/(c + rank_rm3); higher = better.
    Docs missing from one arm just don't get that arm's term. Ties broken
    by doc_id ascending for determinism."""
    c, w = _FUSION_C, _FUSION_W
    fused = {}
    for rank, (doc_id, _s) in enumerate(prf_ranked, start=1):
        fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (c + rank)
    for rank, (doc_id, _s) in enumerate(rm3_ranked, start=1):
        fused[doc_id] = fused.get(doc_id, 0.0) + w / (c + rank)
    ordered = sorted(fused.items(), key=lambda ds: (-ds[1], ds[0]))
    return ordered[:k]


def retrieve(query: str, k: int = 10) -> List[Tuple[str, float]]:
    """Return up to k (doc_id, score) pairs for `query`, best first.

    Reciprocal-rank fusion of two pseudo-relevance-feedback rankings: the
    heuristic count*IDF PRF and an RM3-style weighted relevance model.
    See the module-level comments for the fusion rationale and validation.
    """
    if _INDEX is None:
        raise RuntimeError(
            "retrieve() called before load_index(); the harness always "
            "calls build_index(corpus_path, index_dir) and then "
            "load_index(index_dir) — in that order, in two separate "
            "processes — before any retrieve() calls. If you're testing "
            "manually, do the same."
        )
    depth = max(k, _FUSION_DEPTH)
    # One combined pass: the analyze, first-pass BM25 feedback set, the
    # feedback-doc forward scan and the re-score-pool traversal are shared
    # between the two arms instead of computed twice. The two rankings
    # returned are byte-identical to the separate prf2_score()/rm3_score()
    # calls this replaces (tests/test_retrieve_fusion.py,
    # scripts/codex_benchmark.py --repetitions 30).
    prf_ranked, rm3_ranked = custom_scorer.prf2_rm3_fusion_score(
        query, depth, k1=_BM25_K1, b=_BM25_B,
        p_feedback_docs=_PRF2_FEEDBACK_DOCS, p_expansion_terms=_PRF2_EXPANSION_TERMS,
        p_expansion_weight=_PRF2_EXPANSION_WEIGHT, p_support_frac=_PRF2_SUPPORT_FRAC,
        p_rank_weight=True, p_rank_c=_PRF2_RANK_C, p_tf_in_doc=True, p_weight_mode=0,
        r_feedback_docs=_RM3_FEEDBACK_DOCS, r_feedback_terms=_RM3_FEEDBACK_TERMS,
        r_lambda_orig=_RM3_LAMBDA_ORIG, r_mu=_RM3_MU, r_idf_weight=_RM3_IDF_WEIGHT,
        r_min_support=_RM3_MIN_SUPPORT, rescore_pool=_PRF2_RESCORE_POOL,
        r_adapt_target=_RM3_ADAPT_TARGET, p_stab_demote=_PRF2_STAB_DEMOTE,
        p_anchor_eta=_PRF2_ANCHOR_ETA,
    )
    if not rm3_ranked:
        return prf_ranked[:k]
    if not prf_ranked:
        return rm3_ranked[:k]
    return _rrf_fuse(prf_ranked, rm3_ranked, k)
