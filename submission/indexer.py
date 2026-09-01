"""
submission/indexer.py — thin Python adapter over the compiled C++ index
(submission/_core.Index, built from submission/cpp/index.{h,cpp}).

The required component from assignment Section 4.1 — the inverted index
itself, its persistence, and document_frequency() — is implemented from
scratch in C++, not here. This file exists so the rest of the Python
codebase (retrieve.py, boolean_vsm.py, bm25.py) has a stable, documented
Python-side handle to that index, and so a plain-Python tokenize() is
available for quick inspection/tests without touching the compiled
extension.
"""
import re
from typing import List, Tuple

from submission import _core

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> List[str]:
    """Reference/debugging tokenizer: lowercase, alphanumeric-only. This
    matches the default (no stopwords, no stemming) behaviour of the real
    tokenizer used by the index, which lives in C++
    (submission/cpp/analyzer.cpp) for performance and is the one that
    actually determines what gets indexed — this Python copy is for quick
    inspection/tests outside the compiled extension, not the query path.
    """
    return _TOKEN_RE.findall(text.lower())


class InvertedIndex:
    """Thin Python wrapper around submission._core.Index. build()/save()/
    load()/document_frequency() all delegate straight to the compiled
    C++ implementation; see submission/cpp/index.h for the real logic,
    the on-disk format, and why raw document text is never persisted.
    """

    def __init__(self, cpp_index: "_core.Index" = None):
        self._cpp = cpp_index if cpp_index is not None else _core.Index()

    def build(self, corpus: List[Tuple[str, str]], remove_stopwords: bool = False, stem: bool = False,
              capture_positions: bool = False, emit_compounds: bool = False,
              drop_compound_digits: bool = False, extract_aliases: bool = False,
              alias_min_support: int = 5, capture_lead_window: int = 0) -> None:
        """Build from an already-in-memory corpus (small tests/tooling).
        For the real build_index() path, prefer build_from_path() below —
        it streams the corpus.jsonl file directly in C++ instead of
        materializing it as Python objects first. capture_positions=True
        additionally records each term occurrence's position, needed for
        custom_scorer.proximity_score() — off by default since it costs
        extra build-time memory/work the default BM25 path doesn't need."""
        doc_ids = [doc_id for doc_id, _text in corpus]
        texts = [text for _doc_id, text in corpus]
        self._cpp.build(doc_ids, texts, remove_stopwords, stem, capture_positions,
                        emit_compounds, drop_compound_digits, extract_aliases, alias_min_support,
                        capture_lead_window)

    def build_from_path(self, corpus_path: str, remove_stopwords: bool = False, stem: bool = False,
                         capture_positions: bool = False, emit_compounds: bool = False,
                         drop_compound_digits: bool = False, extract_aliases: bool = False,
                         alias_min_support: int = 5, capture_lead_window: int = 0) -> None:
        """Build directly from a corpus.jsonl file path — the corpus never
        crosses into Python at all, avoiding a full materialize-then-copy
        of potentially hundreds of thousands of documents just to hand
        them to the C++ index builder. See build()'s docstring for
        capture_positions. emit_compounds/drop_compound_digits: PLAN P7
        compound-aware analysis (COVID-19 -> covid, 19, #covid19)."""
        self._cpp.build_from_path(corpus_path, remove_stopwords, stem, capture_positions,
                                  emit_compounds, drop_compound_digits, extract_aliases,
                                  alias_min_support, capture_lead_window)

    def document_frequency(self, term: str) -> int:
        return self._cpp.document_frequency(term)

    def save(self, index_dir: str, with_positions: bool = False) -> None:
        """with_positions=True additionally persists positions.bin /
        position_offsets.bin (only meaningful if this index was built
        with capture_positions=True) -- this is its own opt-in so the
        index-size cost of positional data is directly A/B-measurable
        against the same index without it."""
        self._cpp.save(index_dir, with_positions)

    def has_positions(self) -> bool:
        return self._cpp.has_positions()

    @classmethod
    def load(cls, index_dir: str) -> "InvertedIndex":
        return cls(cpp_index=_core.Index.load(index_dir))
