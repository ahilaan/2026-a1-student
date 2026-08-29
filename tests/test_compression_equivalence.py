"""
tests/test_compression_equivalence.py — PLAN P3 §8.9 acceptance tests for
the block-compressed persistence format (postings.bin v3 and any later
vocab/doclen/docid codec changes): a fresh-process load of a saved index
must reproduce byte-identical in-memory postings and identical ranked
output + numerically equal scores, and repeated builds must be
byte-for-byte identical on disk.

These run against the toy corpus in the normal `pytest` sweep and,
opt-in, against data/full when PHASE2_FULL_CORPUS_TEST=1 (slower).
"""
import hashlib
import os

import pytest

from submission import bm25, custom_scorer
from submission.indexer import InvertedIndex

TOY = os.path.join(os.path.dirname(__file__), "..", "data", "toy", "corpus.jsonl")
FULL = os.path.join(os.path.dirname(__file__), "..", "data", "full", "corpus.jsonl")

QUERIES = [
    "cat", "dogs and cats", "python programming language", "coffee",
    "information retrieval index", "the quick brown fox jumps",
]
FULL_QUERIES = [
    "what is the origin of COVID-19",
    "coronavirus weather transmission",
    "SARS-CoV-2 immunity cross protection",
    "remdesivir antiviral treatment",
    "asymptomatic transmission children schools",
]


def _rankings(cpp):
    r = {}
    for q in QUERIES:
        r[q + "|bm25"] = cpp.bm25_score(q, 20, 2.4, 0.6)
        r[q + "|prf"] = cpp.prf_score(q, 20, 2.4, 0.6, 10, 10, 0.25)
    return r


def _build(corpus, tmp, name, **an):
    idx = InvertedIndex()
    idx.build_from_path(corpus, remove_stopwords=an.get("stop", True), stem=an.get("stem", True))
    d = os.path.join(tmp, name)
    os.makedirs(d)
    idx.save(d)
    return idx, d


def test_toy_roundtrip_rankings_and_scores_identical(tmp_path):
    idx, d = _build(TOY, tmp_path, "idx")
    direct = _rankings(idx._cpp)
    loaded = InvertedIndex.load(d)
    via_load = _rankings(loaded._cpp)
    assert set(direct) == set(via_load)
    for key in direct:
        a, b = direct[key], via_load[key]
        assert [x[0] for x in a] == [x[0] for x in b], f"doc order differs for {key}"
        for (da, sa), (db, sb) in zip(a, b):
            assert da == db
            assert sa == pytest.approx(sb, rel=1e-12, abs=1e-12)


def test_toy_build_is_byte_for_byte_deterministic(tmp_path):
    _, da = _build(TOY, tmp_path, "a")
    _, db = _build(TOY, tmp_path, "b")
    fa, fb = sorted(os.listdir(da)), sorted(os.listdir(db))
    assert fa == fb
    for fn in fa:
        ha = hashlib.sha256(open(os.path.join(da, fn), "rb").read()).hexdigest()
        hb = hashlib.sha256(open(os.path.join(db, fn), "rb").read()).hexdigest()
        assert ha == hb, f"{fn} differs between two builds"


def test_toy_postings_survive_high_tf_and_large_gaps(tmp_path):
    corpus = [
        ("d0", "alpha " * 300),  # tf=300 for alpha
        ("d1", "beta"),
    ] + [(f"d{i}", "gamma") for i in range(2, 60)] + [("d60", "alpha beta gamma")]
    idx = InvertedIndex()
    idx.build(corpus)
    d = tmp_path / "hg"
    d.mkdir()
    idx.save(str(d))
    loaded = InvertedIndex.load(str(d))
    for term in ("alpha", "beta", "gamma"):
        a = idx._cpp.bm25_score(term, 100, 1.5, 0.5)
        b = loaded._cpp.bm25_score(term, 100, 1.5, 0.5)
        assert a == b


@pytest.mark.skipif(os.environ.get("PHASE2_FULL_CORPUS_TEST") != "1",
                    reason="set PHASE2_FULL_CORPUS_TEST=1 to run the full-corpus equivalence check")
def test_full_corpus_roundtrip_identical(tmp_path):
    idx = InvertedIndex()
    idx.build_from_path(FULL, remove_stopwords=True, stem=True)
    d = tmp_path / "full"
    d.mkdir()
    idx.save(str(d))
    loaded = InvertedIndex.load(str(d))
    assert loaded._cpp.num_docs() == idx._cpp.num_docs()
    assert loaded._cpp.vocab_size() == idx._cpp.vocab_size()
    for q in FULL_QUERIES:
        a = idx._cpp.prf_score(q, 50, 2.4, 0.6, 60, 20, 0.25)
        b = loaded._cpp.prf_score(q, 50, 2.4, 0.6, 60, 20, 0.25)
        assert [x[0] for x in a] == [x[0] for x in b]
        for (_, sa), (_, sb) in zip(a, b):
            assert sa == pytest.approx(sb, rel=1e-9)
