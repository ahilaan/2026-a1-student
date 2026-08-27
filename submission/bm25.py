"""
submission/bm25.py — Okapi BM25 ranking.

Required component (assignment Section 4.1): "a BM25 implementation with
tunable k1 and b." Implemented from scratch in C++
(submission/cpp/bm25.{h,cpp}); this module is the thin adapter score()
routes through, matching the module-level-state shape the starter repo's
original stub used.

BM25 score for a query Q = q1...qn against document D:

    score(D, Q) = sum_i  IDF(qi) * ( tf(qi, D) * (k1 + 1) )
                                   / ( tf(qi, D) + k1 * (1 - b + b * |D| / avgdl) )

    IDF(qi) = ln( (N - df(qi) + 0.5) / (df(qi) + 0.5) + 1 )

k1 (typically 1.2-2.0) controls term-frequency saturation; b (in [0, 1])
controls document-length normalisation strength. Both are exposed as
parameters here (not hard-coded in the C++ core either) so they can be
swept for the report (assignment Section 8).
"""
from typing import List, Tuple

from submission.indexer import InvertedIndex

_INDEX: InvertedIndex = None


def build(index: InvertedIndex) -> None:
    """Called from retrieve.load_index() with the just-loaded index."""
    global _INDEX
    _INDEX = index


def score(query: str, k: int, k1: float = 1.2, b: float = 0.75) -> List[Tuple[str, float]]:
    """Return up to k (doc_id, score) pairs for `query`, BM25-ranked,
    highest score first."""
    if _INDEX is None:
        raise RuntimeError("bm25.build(index) must be called before score().")
    return _INDEX._cpp.bm25_score(query, k, k1, b)
