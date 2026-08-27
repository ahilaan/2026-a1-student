"""
submission/boolean_vsm.py — Boolean retrieval + vector-space ranking.

Required component (assignment Section 4.1): "supports conjunctive/
disjunctive Boolean queries and a cosine-similarity vector-space ranking
with a TF-IDF weighting scheme of your choice." Both are implemented from
scratch in C++ (submission/cpp/boolean.{h,cpp}, submission/cpp/vsm.{h,cpp});
this module is the thin adapter build()/boolean_search()/vsm_score() calls
route through, matching the module-level-state shape the starter repo's
original stub used (build() populates module state that the other two
functions read).

TF-IDF weighting used (see vsm.h for the formula): w(t,x) =
(1 + log(tf(t,x))) * log(N / df(t)), applied identically to query and
document, ranked by cosine similarity.
"""
from typing import List, Tuple

from submission.indexer import InvertedIndex

_INDEX: InvertedIndex = None


def build(index: InvertedIndex) -> None:
    """Called from retrieve.load_index() with the just-loaded index. No
    extra caching needed here — document norms are precomputed inside the
    C++ Index itself at load time (see index.cpp's compute_doc_norms(),
    called from InvertedIndex::load)."""
    global _INDEX
    _INDEX = index


def boolean_search(query: str, mode: str = "and") -> List[str]:
    """Return the (unranked) list of doc_ids matching `query`, treating it
    as a conjunction (`mode="and"`) or disjunction (`mode="or"`) of its
    terms."""
    if _INDEX is None:
        raise RuntimeError("boolean_vsm.build(index) must be called before boolean_search().")
    return _INDEX._cpp.boolean_search(query, mode)


def vsm_score(query: str, k: int) -> List[Tuple[str, float]]:
    """Return up to k (doc_id, score) pairs for `query`, ranked by
    TF-IDF cosine similarity, highest score first."""
    if _INDEX is None:
        raise RuntimeError("boolean_vsm.build(index) must be called before vsm_score().")
    return _INDEX._cpp.vsm_score(query, k)
