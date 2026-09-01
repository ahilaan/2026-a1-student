"""Per-document lead/title term set (B0_LEAD_BONUS_FORENSICS.md option 1,
COL7364_FINAL_CANONICAL_STATE §19 storage pass).

A lead/title-position heuristic adds an additive bonus for query terms
occurring near the start of a document ("title tf using the first ~12
tokens"). Our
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

On-disk (raw -- index_pack.py LZMA-compresses it):
  magic b"LEADI3" (membership) or b"LEADI4" (+ 2-bit saturated title tf)
  varint N                               document count
  per document, internal-id (corpus) order:
    varint k
    k x varint(entry - prev_entry)       entries ascending, where entry is
      r                if the lead term is this doc's r-th forward term
      F + term_id      otherwise (F = doc's distinct-term count)
    [LEADI4 only] ceil(k/4) bytes         k little-endian 2-bit codes
      code = min(tf_in_first_12_tokens, 3) - 1  in {0,1,2}, in `entry` order

LEADI4 decodes to the exact same membership sets as LEADI3 (the tf bytes
are additive), so the ranking hash is unchanged unless retrieve() opts in
to the tf weighting (_LEAD_TF_MODE). lead-architecture campaign Phase 2.
"""
from __future__ import annotations

import gzip
import io
import os
from typing import Callable, Dict, FrozenSet, List, Optional

NAME = "lead.bin"
_MAGIC = b"LEADI3"     # membership only
_MAGIC5 = b"LEADI5"    # + 1 bit / lead term: "repeats in the window" (systems Phase 3)
_MAGIC4 = b"LEADI4"    # + 2 bits / lead term: min(tf, 3)  (legacy)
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


def lead_sets(lead_tokens: List[List[str]], cpp, window: int, top_k: int
              ) -> List[List]:
    """Per internal doc id: the top-`top_k` (by IDF) analysed term ids among
    the first `window` lead tokens, as a list of (term_id, tf) with tf =
    count of that token in the first `window` (>=1). frozenset(term_id) of
    this is exactly what retrieve()'s _lead_bonus() scores against."""
    cpp.ensure_term_ids()
    tid: Callable[[str], int] = cpp.term_id_for
    idf: Callable[[int], float] = cpp.term_idf
    out: List[List] = []
    for toks in lead_tokens:
        w = toks[:window]
        seen = list(dict.fromkeys(w))
        ids = [i for i in (tid(t) for t in seen) if i >= 0]
        if top_k and len(ids) > top_k:
            ids = sorted(ids, key=idf, reverse=True)[:top_k]
        idset = set(ids)
        tf = {}
        for t in w:
            i = tid(t)
            if i in idset:
                tf[i] = tf.get(i, 0) + 1
        out.append([(i, tf[i]) for i in ids])
    return out


def _membership(rows: List[List]) -> List[FrozenSet[int]]:
    return [frozenset(i for i, _tf in r) for r in rows]


def encode(rows: List[List], cpp, tf_bits: int = 0) -> bytes:
    """rows: per-doc [(term_id, tf)]. tf_bits 0 -> LEADI3 (membership),
    1 -> LEADI5 (1 bit = repeats), 2 -> LEADI4 (2 bits = min(tf,3), legacy).
    Byte-identical to Index.build_lead_blob() (parity oracle)."""
    cpp.ensure_forward_index()
    buf = io.BytesIO()
    buf.write(_MAGIC4 if tf_bits == 2 else _MAGIC5 if tf_bits == 1 else _MAGIC)
    _wv(buf, len(rows))
    fwd_ids = cpp.forward_term_ids
    for d, r in enumerate(rows):
        if not r:
            _wv(buf, 0)
            continue
        fwd = fwd_ids(d)
        rank = {t: rr for rr, t in enumerate(fwd)}
        f = len(fwd)
        pairs = sorted(((rank[i] if i in rank else f + i), min(tf, 3) - 1) for i, tf in r)
        _wv(buf, len(pairs))
        prev = 0
        for e, _c in pairs:
            _wv(buf, e - prev)
            prev = e
        if tf_bits == 2:
            packed = bytearray((len(pairs) + 3) // 4)
            for j, (_e, c) in enumerate(pairs):
                packed[j >> 2] |= (c & 3) << ((j & 3) * 2)
            buf.write(packed)
        elif tf_bits == 1:
            packed = bytearray((len(pairs) + 7) // 8)
            for j, (_e, c) in enumerate(pairs):
                if c >= 1:
                    packed[j >> 3] |= 1 << (j & 7)
            buf.write(packed)
    return buf.getvalue()


def _decode(data: bytes, cpp):
    """-> (rows: List[List[(term_id, tf)]], has_tf: bool). [] on bad magic.
    LEADI5 decodes tf as 2 (repeats) or 1 -- the repeat_sqrt2 scorer only
    needs >=2 vs 1, so tf=3 information is not recovered (nor needed)."""
    m = data[:6]
    bits = 2 if m == _MAGIC4 else 1 if m == _MAGIC5 else 0 if m == _MAGIC else -1
    if bits < 0:
        return [], False
    cpp.ensure_forward_index()
    pos = 6
    count, pos = _rv(data, pos)
    fwd_ids = cpp.forward_term_ids
    rows = []
    for d in range(count):
        k, pos = _rv(data, pos)
        if not k:
            rows.append([])
            continue
        entries = []
        prev = 0
        for _ in range(k):
            delta, pos = _rv(data, pos)
            prev += delta
            entries.append(prev)
        codes = [0] * k
        if bits == 2:
            nb = (k + 3) // 4
            blk = data[pos:pos + nb]
            pos += nb
            for j in range(k):
                codes[j] = (blk[j >> 2] >> ((j & 3) * 2)) & 3
        elif bits == 1:
            nb = (k + 7) // 8
            blk = data[pos:pos + nb]
            pos += nb
            for j in range(k):
                codes[j] = 1 if (blk[j >> 3] >> (j & 7)) & 1 else 0
        fwd = fwd_ids(d)
        f = len(fwd)
        rows.append([(fwd[e] if e < f else e - f, c + 1) for e, c in zip(entries, codes)])
    return rows, bits > 0


def decode_rows(data: bytes, cpp) -> List[FrozenSet[int]]:
    """Per internal doc id (0..N-1), the lead term-id set (membership)."""
    return _membership(_decode(data, cpp)[0])


def decode_tf_rows(data: bytes, cpp) -> List[Dict[int, int]]:
    """Per internal doc id, {term_id -> tf} for lead terms with tf>=2 (tf==1
    is the g(1)==1 default in retrieve._lead_bonus). Empty everywhere for a
    LEADI3 (membership-only) file."""
    rows, has_tf = _decode(data, cpp)
    if not has_tf:
        return [{} for _ in rows]
    return [{i: tf for i, tf in r if tf >= 2} for r in rows]


def decode(data: bytes, cpp) -> Dict[str, FrozenSet[int]]:
    ext = cpp.external_id
    return {ext(d): s for d, s in enumerate(decode_rows(data, cpp))}


def build(lead_tokens: List[List[str]], cpp, window: int, top_k: int,
          tf_bits: int = 0) -> bytes:
    """Capture-side entrypoint (parity oracle): lead_tokens from
    Index.capture_lead_tokens(). The shipped build path uses the pure-C++
    Index.build_lead_blob() instead."""
    return encode(lead_sets(lead_tokens, cpp, window, top_k), cpp, tf_bits)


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


def read_blob(*paths: str) -> bytes:
    """First readable lead.bin among `paths` (raw or stray-gzip), or b''."""
    for p in paths:
        b = _read(p)
        if b[:6] in (_MAGIC, _MAGIC5, _MAGIC4):
            return b
    return b""


def load_all(path: str, cpp):
    """(membership_rows, tf_rows) in internal-doc-id order, decoding the
    file once. tf_rows is all-empty for a LEADI3 (membership-only) file."""
    return load_all_bytes(_read(path), cpp)


def load_all_bytes(data: bytes, cpp):
    rows, has_tf = _decode(data, cpp)
    mem = _membership(rows)
    tf = [{i: t for i, t in r if t >= 2} for r in rows] if has_tf else [{} for _ in rows]
    return mem, tf
