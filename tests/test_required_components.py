"""
tests/test_required_components.py — independent correctness tests for
each required component (Boolean AND/OR, TF-IDF cosine VSM, plain BM25)
plus the shipped custom PRF scorer, under both control-flow paths
(direct build()-then-score, and the real build()->save()->load()->score
path) and a battery of edge cases. These exist so correctness doesn't
depend on the specific combination the harness happens to exercise, or
on the custom PRF scorer's own tests hiding a bug in a required
component underneath it -- see SUBMISSION_READINESS_FIX_PLAN.md,
Sections 7 and 8.

The direct-build VSM tests in particular are a regression test for a
real bug: InvertedIndex's document norms used to only be computed in
load(), so build()-then-vsm_score() silently returned all-zero
similarities. test_vsm_direct_build_matches_hand_computed_value fails on
that old code and passes now that doc_norm() computes lazily on first
use (submission/cpp/index.{h,cpp}, ensure_doc_norms()).
"""
import math
import os

from submission import bm25, boolean_vsm, custom_scorer
from submission.indexer import InvertedIndex

# A small, fully hand-computable corpus: each content word outside "the"
# appears in exactly one document, so every term's IDF is identical
# (ln(N/df) = ln(3)), making cosine similarities easy to verify by hand.
TINY_CORPUS = [
    ("d1", "the cat sat on the mat"),
    ("d2", "dogs and cats are pets"),
    ("d3", "python is a great programming language"),
]


def build_index(corpus=TINY_CORPUS, remove_stopwords=False, stem=False):
    idx = InvertedIndex()
    idx.build(list(corpus), remove_stopwords=remove_stopwords, stem=stem)
    return idx


def assert_well_formed(results, k, valid_doc_ids=None):
    """The same invariants the harness enforces on retrieve() (see
    harness/run_harness.py's _validate_and_sort_results), applied here
    to each individual scorer directly."""
    assert isinstance(results, list)
    assert len(results) <= k
    seen = set()
    scores = []
    for doc_id, score in results:
        assert doc_id not in seen, f"duplicate doc_id {doc_id!r}"
        seen.add(doc_id)
        assert isinstance(score, (int, float))
        assert math.isfinite(score), f"non-finite score {score!r} for {doc_id!r}"
        scores.append(score)
        if valid_doc_ids is not None:
            assert doc_id in valid_doc_ids, f"unknown doc_id {doc_id!r}"
    assert scores == sorted(scores, reverse=True), "results not sorted descending"


# ---------------------------------------------------------------------------
# Section 7: direct-build VSM (regression test for the lazy-norm fix)
# ---------------------------------------------------------------------------

def test_vsm_direct_build_matches_hand_computed_value():
    """build() only, no save()/load() -- used to return an all-zero
    similarity for every document regardless of the query."""
    idx = build_index()
    results = idx._cpp.vsm_score("cats", 10)
    assert len(results) == 1
    doc_id, score = results[0]
    assert doc_id == "d2"
    # Only "cats" overlaps between the query and any document; every term
    # in this corpus has idf = ln(3/1) (each appears in exactly one of 3
    # docs), so cosine(query, d2) = 1/sqrt(5) -- d2 has 5 equally-weighted
    # terms and only one of them matches the query.
    assert math.isclose(score, 1.0 / math.sqrt(5), rel_tol=1e-9)


def test_vsm_direct_build_matches_save_load(tmp_path):
    """The direct-build path and the real build->save->load path must
    agree exactly, not just both be "non-zero"."""
    idx = build_index()
    direct = idx._cpp.vsm_score("cats pets", 10)

    idx.save(str(tmp_path))
    loaded = InvertedIndex.load(str(tmp_path))
    via_load = loaded._cpp.vsm_score("cats pets", 10)

    assert direct == via_load


def test_vsm_direct_build_no_matches_returns_empty_not_crash():
    idx = build_index()
    assert idx._cpp.vsm_score("nonexistentxyz", 10) == []


# ---------------------------------------------------------------------------
# Boolean AND / OR
# ---------------------------------------------------------------------------

def test_boolean_and_finds_intersection():
    idx = build_index()
    boolean_vsm.build(idx)
    # "cat" only in d1, "mat" only in d1 -> AND should return exactly d1.
    assert boolean_vsm.boolean_search("cat mat", "and") == ["d1"]


def test_boolean_and_empty_when_terms_dont_cooccur():
    idx = build_index()
    boolean_vsm.build(idx)
    assert boolean_vsm.boolean_search("cat python", "and") == []


def test_boolean_or_union():
    idx = build_index()
    boolean_vsm.build(idx)
    result = set(boolean_vsm.boolean_search("cat python", "or"))
    assert result == {"d1", "d3"}


def test_boolean_invalid_mode_raises():
    idx = build_index()
    boolean_vsm.build(idx)
    try:
        idx._cpp.boolean_search("cat", "xor")
        assert False, "expected an exception for an invalid Boolean mode"
    except ValueError:
        pass


# ---------------------------------------------------------------------------
# Plain BM25
# ---------------------------------------------------------------------------

def test_bm25_hand_computed_single_match():
    idx = build_index()
    bm25.build(idx)
    results = bm25.score("cats", 10, k1=1.2, b=0.75)
    assert len(results) == 1
    assert results[0][0] == "d2"


def test_bm25_repeated_query_term_scales_contribution():
    idx = build_index()
    bm25.build(idx)
    single = dict(bm25.score("cat", 10, k1=1.2, b=0.75))
    double = dict(bm25.score("cat cat", 10, k1=1.2, b=0.75))
    assert set(single) == set(double)
    for doc_id in single:
        assert math.isclose(double[doc_id], 2 * single[doc_id], rel_tol=1e-9)


def test_bm25_matches_after_save_load(tmp_path):
    idx = build_index()
    bm25.build(idx)
    direct = bm25.score("cat mat pets", 10, k1=1.2, b=0.75)

    idx.save(str(tmp_path))
    loaded = InvertedIndex.load(str(tmp_path))
    bm25.build(loaded)
    via_load = bm25.score("cat mat pets", 10, k1=1.2, b=0.75)

    assert direct == via_load


# ---------------------------------------------------------------------------
# Custom PRF final scorer (the shipped default) — must not hide a bug in
# the components underneath it, and must degrade gracefully on its own.
# ---------------------------------------------------------------------------

def test_prf_reduces_toward_bm25_shape_with_zero_expansion_weight():
    idx = build_index()
    bm25.build(idx)
    custom_scorer.build(idx)
    plain = dict(bm25.score("cat", 10, k1=1.2, b=0.75))
    prf = dict(custom_scorer.prf_score("cat", 10, k1=1.2, b=0.75, feedback_docs=3, expansion_terms=3,
                                        expansion_weight=0.0))
    assert set(plain) == set(prf)
    for doc_id in plain:
        assert math.isclose(plain[doc_id], prf[doc_id], rel_tol=1e-9)


def test_prf_well_formed_on_toy_corpus():
    idx = build_index()
    custom_scorer.build(idx)
    valid_ids = {doc_id for doc_id, _text in TINY_CORPUS}
    results = custom_scorer.prf_score("cats and pets", 10, k1=1.2, b=0.75, feedback_docs=5, expansion_terms=5,
                                       expansion_weight=0.5)
    assert_well_formed(results, 10, valid_ids)


# ---------------------------------------------------------------------------
# Edge cases, run across every scorer: empty query, all-OOV query,
# k<=0, k > matches, single-document corpus, a term in every document,
# stopwords/stemming enabled.
# ---------------------------------------------------------------------------

SCORERS = {
    "vsm": lambda idx, q, k: idx._cpp.vsm_score(q, k),
    "bm25": lambda idx, q, k: idx._cpp.bm25_score(q, k, 1.2, 0.75),
    "prf": lambda idx, q, k: idx._cpp.prf_score(q, k, 1.2, 0.75, 5, 5, 0.5),
}


def test_empty_query_returns_empty_for_every_scorer():
    idx = build_index()
    for name, fn in SCORERS.items():
        assert fn(idx, "", 10) == [], f"{name} did not return [] for an empty query"


def test_all_oov_query_returns_empty_for_every_scorer():
    idx = build_index()
    for name, fn in SCORERS.items():
        assert fn(idx, "zzxxqqyy wwuuvv", 10) == [], f"{name} did not return [] for an all-OOV query"


def test_k_zero_or_negative_returns_empty_for_every_scorer():
    idx = build_index()
    for name, fn in SCORERS.items():
        assert fn(idx, "cat", 0) == [], f"{name} k=0 should return []"
        assert fn(idx, "cat", -1) == [], f"{name} k<0 should return []"


def test_k_one_returns_at_most_one_result():
    idx = build_index()
    for name, fn in SCORERS.items():
        results = fn(idx, "cat mat", 1)
        assert len(results) <= 1, f"{name} k=1 returned more than 1 result"


def test_k_larger_than_matches_does_not_pad():
    idx = build_index()
    for name, fn in SCORERS.items():
        results = fn(idx, "cat", 1000)
        # only d1 contains "cat" in this corpus
        assert len(results) <= 1, f"{name} padded results beyond actual matches"


def test_single_document_corpus_does_not_crash():
    idx = build_index(corpus=[("only", "the quick brown fox jumps over the lazy dog")])
    for name, fn in SCORERS.items():
        results = fn(idx, "fox dog nonexistent", 10)
        assert_well_formed(results, 10, {"only"})


def test_term_in_every_document_does_not_crash():
    corpus = [("d1", "shared unique1"), ("d2", "shared unique2"), ("d3", "shared unique3")]
    idx = build_index(corpus=corpus)
    for name, fn in SCORERS.items():
        results = fn(idx, "shared", 10)
        assert_well_formed(results, 10, {"d1", "d2", "d3"})


def test_stopwords_and_stemming_enabled_does_not_crash():
    idx = build_index(remove_stopwords=True, stem=True)
    for name, fn in SCORERS.items():
        results = fn(idx, "the cats and running dogs", 10)
        assert_well_formed(results, 10, {"d1", "d2", "d3"})
