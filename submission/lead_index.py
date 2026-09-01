"""Per-document lead/title term set (B0_TO_ADITYA_RM3_FORENSICS.md option 1,
COL7364_FINAL_CANONICAL_STATE §19 storage pass).

Aditya's first pass adds an additive bonus for query terms occurring near
the start of a document ("title tf using the first ~12 tokens"). Our
compact bag-of-words index keeps no token order, so build_index() records,
per document, the numeric ids of the (highest-IDF, capped at `_LEAD_TOPK`)
analysed terms in its first `window` tokens, and retrieve() adds an
IDF-weighted match bonus.

Two things changed vs the first cut (LEADI2):

  * Capture is done in C++ (`Index.capture_lead_tokens`) instead of a
    Python json.loads + re-tokenise pass over the whole corpus -- same
    tokens (`analyze(text[:512])[:window]`), ~5x less build time.

  * On-disk (LEADI3), each lead term is stored as its *rank within the
    document's own forward-term list* (ids ascending), not as a raw
    delta-varint term id. The forward index is rebuilt at load anyway
    (`ensure_forward_index`), every lead term is one of the document's
    terms, and a rank is a small int (mean ~35, max ~ the doc's distinct
    term count) -- so the structure compresses ~6x better than LEADI2
    (TREC-COVID: 4.38 MB -> ~0.74 MB, LZMA, in index.pack). Ranking is
    byte-identical: the decoded per-doc term-id set is exactly the LEADI2
    set. The rare doc whose lead token got truncated by the 512-char cap
    to something not in its forward list is escaped as `F + term_id`.

On-disk (LEADI3, raw -- index_pack.py LZMA-compresses it):
  magic b"LEADI3"
  varint N                               document count
  per document, internal-id (corpus) order:
    varint k
    k x varint(entry - prev_entry)       entries ascending, where entry is
      r                if the lead term is this doc's r-th forward term
      F + term_id      otherwise (F = doc's distinct-term count)
"""
from __future__ import annotations

import gzip
import io
import os
from typing import Callable, Dict, FrozenSet, List

NAME = "lead.bin"
_MAGIC = b"LEADI3"
_EMPTY: FrozenSet[int] = frozenset()


def _wv(buf: io.BytesIO, n: int) -> None:
    while True:
        b = n & 0x7F
        n >>= 7
        buf.write(bytes((b | 0x80,)) if n else bytes((b,)))
        if not n:
            return


def _rv(data: bytes, pos: int):
    shift = out = 0
    while True:
        b = data[pos]
        pos += 1
        out |= (b & 0x7F) << shift
        if not (b & 0x80):
            return out, pos
        shift += 7


def lead_sets(lead_tokens: List[List[str]], cpp, window: int, top_k: int) -> List[FrozenSet[int]]:
    """Per internal doc id -> frozenset(term_id): the top-`top_k` (by IDF)
    analysed term ids among the first `window` lead tokens. This is exactly
    the set retrieve()'s _lead_bonus() scores against; encode()/decode()
    are a lossless re-encoding of it."""
    cpp.ensure_term_ids()
    tid: Callable[[str], int] = cpp.term_id_for
    idf: Callable[[int], float] = cpp.term_idf
    out: List[FrozenSet[int]] = []
    for toks in lead_tokens:
        seen = list(dict.fromkeys(toks[:window]))
        ids = [i for i in (tid(t) for t in seen) if i >= 0]
        if top_k and len(ids) > top_k:
            ids = sorted(ids, key=idf, reverse=True)[:top_k]
        out.append(frozenset(ids))
    return out


def encode(sets: List[FrozenSet[int]], cpp) -> bytes:
    cpp.ensure_forward_index()
    buf = io.BytesIO()
    buf.write(_MAGIC)
    _wv(buf, len(sets))
    fwd_ids = cpp.forward_term_ids
    for d, s in enumerate(sets):
        if not s:
            _wv(buf, 0)
            continue
        fwd = fwd_ids(d)
        rank = {t: r for r, t in enumerate(fwd)}
        f = len(fwd)
        entries = sorted(rank[i] if i in rank else f + i for i in s)
        _wv(buf, len(entries))
        prev = 0
        for e in entries:
            _wv(buf, e - prev)
            prev = e
    return buf.getvalue()


def decode_rows(data: bytes, cpp) -> List[FrozenSet[int]]:
    """Per internal doc id (0..N-1), the lead term-id set. [] on bad magic."""
    if data[:len(_MAGIC)] != _MAGIC:
        return []
    cpp.ensure_forward_index()
    pos = len(_MAGIC)
    count, pos = _rv(data, pos)
    fwd_ids = cpp.forward_term_ids
    rows: List[FrozenSet[int]] = []
    for d in range(count):
        k, pos = _rv(data, pos)
        if not k:
            rows.append(_EMPTY)
            continue
        entries = []
        prev = 0
        for _ in range(k):
            delta, pos = _rv(data, pos)
            prev += delta
            entries.append(prev)
        fwd = fwd_ids(d)
        f = len(fwd)
        rows.append(frozenset(fwd[e] if e < f else e - f for e in entries))
    return rows


def decode(data: bytes, cpp) -> Dict[str, FrozenSet[int]]:
    ext = cpp.external_id
    return {ext(d): s for d, s in enumerate(decode_rows(data, cpp))}


def build(lead_tokens: List[List[str]], cpp, window: int, top_k: int) -> bytes:
    """Capture-side entrypoint: lead_tokens from Index.capture_lead_tokens()."""
    return encode(lead_sets(lead_tokens, cpp, window, top_k), cpp)


def save(blob: bytes, path: str) -> None:
    with open(path, "wb") as fh:
        fh.write(blob)


def _read(path: str) -> bytes:
    if not os.path.isfile(path):
        return b""
    with open(path, "rb") as fh:
        data = fh.read()
    if data[:2] == b"\x1f\x8b":
        try:
            return gzip.decompress(data)
        except OSError:
            return b""
    return data


def load(path: str, cpp) -> Dict[str, FrozenSet[int]]:
    """{doc_id -> frozenset(term_id)} from a LEADI3 file (raw, or a stray
    gzip wrapper from an old fixture). Unknown magic -> {} (bonus disabled),
    never an exception."""
    return decode(_read(path), cpp)


def load_rows(path: str, cpp) -> List[FrozenSet[int]]:
    """Internal-doc-id-ordered lead sets (for Index.set_lead_terms)."""
    return decode_rows(_read(path), cpp)
