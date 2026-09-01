"""Per-document lead/title term set (B0_TO_ADITYA_RM3_FORENSICS.md option 1).

Aditya's first pass adds an additive bonus for query terms occurring near
the start of a document ("title tf using the first ~12 tokens"). Our
compact bag-of-words index keeps no token order, so build_index() records,
per document, the numeric ids of the (highest-IDF, capped) analysed terms
in its first `window` tokens, and retrieve() adds an IDF-weighted match
bonus. Only the top `_LEAD_TOPK` ids per doc are kept -- a query matches
at most a couple of lead terms and the bonus is IDF-weighted, so the
low-IDF tail is inert. Folded into index.pack -- one artifact.

On-disk (gzip): magic `LEADI2`, varint doc count, then per document
`varint(len(doc_id)) doc_id_bytes varint(k) k×(delta-varint id)`,
ids ascending.
"""
from __future__ import annotations

import gzip
import io
import json
import os
from typing import Callable, Dict, FrozenSet, Optional

NAME = "lead.bin"
_MAGIC = b"LEADI2"
_PREFIX_CHARS = 512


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


def build(corpus_path: str, analyze: Callable[[str], list], window: int,
          term_id: Callable[[str], int], term_idf: Optional[Callable[[int], float]] = None,
          top_k: int = 4) -> Dict[str, FrozenSet[int]]:
    """{doc_id -> frozenset(term_id)} for the first `window` analysed tokens,
    keeping the `top_k` highest-IDF ids per doc."""
    out: Dict[str, FrozenSet[int]] = {}
    with open(corpus_path, "r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            seen = list(dict.fromkeys(analyze(str(rec.get("text", ""))[:_PREFIX_CHARS])[:window]))
            ids = [i for i in (term_id(t) for t in seen) if i >= 0]
            if top_k and term_idf and len(ids) > top_k:
                ids = sorted(ids, key=term_idf, reverse=True)[:top_k]
            out[str(rec["doc_id"])] = frozenset(ids)
    return out


def save(mapping: Dict[str, FrozenSet[int]], path: str) -> None:
    buf = io.BytesIO()
    buf.write(_MAGIC)
    _wv(buf, len(mapping))
    for doc_id, ids in mapping.items():
        d = doc_id.encode("utf-8")
        _wv(buf, len(d))
        buf.write(d)
        s = sorted(ids)
        _wv(buf, len(s))
        prev = 0
        for i in s:
            _wv(buf, i - prev)
            prev = i
    with gzip.open(path, "wb") as fh:
        fh.write(buf.getvalue())


def load(path: str) -> Dict[str, FrozenSet[int]]:
    if not os.path.isfile(path):
        return {}
    with gzip.open(path, "rb") as fh:
        data = fh.read()
    if data[:len(_MAGIC)] != _MAGIC:
        return {}
    pos = len(_MAGIC)
    count, pos = _rv(data, pos)
    out: Dict[str, FrozenSet[int]] = {}
    for _ in range(count):
        dl, pos = _rv(data, pos)
        doc_id = data[pos:pos + dl].decode("utf-8")
        pos += dl
        k, pos = _rv(data, pos)
        ids = []
        prev = 0
        for _j in range(k):
            delta, pos = _rv(data, pos)
            prev += delta
            ids.append(prev)
        out[doc_id] = frozenset(ids)
    return out
