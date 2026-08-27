"""
submission/retrieve.py — THE REQUIRED COMPETITION ENTRYPOINT.

The grading harness only ever imports and calls the three functions below.
Their names and signatures are fixed by the assignment (Section 5,
"Submission Interface & Conformance Checking") — do not rename them,
change their signatures, or move them out of this file.

Architecture: all real indexing/scoring work happens in the C++ core
under submission/cpp/ (analyzer, inverted index, persistence, Boolean/
VSM/BM25), reached through the compiled submission._core extension built
by setup.py (see docs/SUBMISSION_INTERFACE.md, "Compiled extensions", and
IR_A1_PLAN_README.md for why). This file and the other submission/*.py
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

# Analyzer + BM25 config, chosen by scripts/tune_bm25.py's nested 5-fold
# cross-validation over the released dev topics (data/full/), not a
# single dev-set grid search -- see the script's module docstring and the
# run this was selected from (runs/tuning_results.json) for the full
# methodology and results. All 5 outer CV folds independently selected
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
# prf_score), chosen by scripts/tune_prf.py's nested 5-fold CV (same
# fold split as the BM25 tuning above) over the tuned-BM25 base -- see
# NEXT_RETRIEVAL_OPTIMIZATIONS.md idea 9 and scripts/error_analysis.py
# for why: the worst dev topics showed genuine, recurring vocabulary
# mismatch (e.g. "COVID-19"/"SARS-CoV-2"/"coronavirus" tokenizing to
# disjoint terms), which is exactly the failure mode PRF targets. Unlike
# every other idea tried (query-term coverage, BM25+VSM fusion, BM25+/L,
# positional proximity -- all rejected, see runs/*_ablation.json), this
# one clears a real significance bar: all 5 outer CV folds show a
# POSITIVE paired delta over the plain-BM25 baseline on the SAME
# held-out topics (range +0.030 to +0.101, mean +0.063, std 0.028 --
# a paired t-stat of ~5 on 4 df), not just a better full-dev-set number.
# Full-dev-set nDCG@10 with PRF on top of the tuned BM25 base: 0.7314
# (+0.0629 / +9.4% over the 0.6685 base). Query latency ~6ms (vs ~1ms for
# plain BM25) -- still far from a bottleneck. See runs/prf_ablation.json.
_PRF_FEEDBACK_DOCS = 60
_PRF_EXPANSION_TERMS = 20
_PRF_EXPANSION_WEIGHT = 0.25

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
    # prf_score()'s forward index (doc -> terms, needed to inspect
    # feedback documents) is normally built lazily on first use; force it
    # here instead, since retrieve() always calls prf_score() now, so the
    # one-time O(total postings) cost is paid during load_index() (not
    # timed against the leaderboard) rather than landing on whichever
    # query happens to run first (which IS timed, as part of mean/max
    # query latency).
    _INDEX._cpp.ensure_forward_index()


def retrieve(query: str, k: int = 10) -> List[Tuple[str, float]]:
    """Return up to k (doc_id, score) pairs for `query`, best first."""
    if _INDEX is None:
        raise RuntimeError(
            "retrieve() called before load_index(); the harness always "
            "calls build_index(corpus_path, index_dir) and then "
            "load_index(index_dir) — in that order, in two separate "
            "processes — before any retrieve() calls. If you're testing "
            "manually, do the same."
        )
    return custom_scorer.prf_score(
        query, k, k1=_BM25_K1, b=_BM25_B,
        feedback_docs=_PRF_FEEDBACK_DOCS, expansion_terms=_PRF_EXPANSION_TERMS,
        expansion_weight=_PRF_EXPANSION_WEIGHT,
    )
