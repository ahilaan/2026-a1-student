"""Per-document lead/title term set.

Aditya's first pass adds an additive bonus for query terms that appear near
the *start* of a document (his "title tf using the first ~12 tokens").
Our compact bag-of-words index keeps no token order, so this stores, per
document, the set of analysed term strings occurring in the first
``window`` analysed tokens of its text.

Format on disk: gzip-compressed UTF-8, one line per document,
``doc_id \\t t1 t2 ...`` (no terms -> ``doc_id`` alone). Written into the
build staging dir so it is folded into ``index.pack`` -- one artifact, and
the index-size metric still measures only ``index.pack``.
"""
from __future__ import annotations

import gzip
import json
import os
from typing import Callable, Dict, FrozenSet

NAME = "lead.bin"
# ~400 chars comfortably covers 12 analysed tokens for every corpus we use
# (mean doc prefix is far denser than 33 chars/token).
_PREFIX_CHARS = 512


def build(corpus_path: str, analyze: Callable[[str], list], window: int) -> Dict[str, FrozenSet[str]]:
    out: Dict[str, FrozenSet[str]] = {}
    with open(corpus_path, "r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            toks = analyze(str(rec.get("text", ""))[:_PREFIX_CHARS])[:window]
            out[str(rec["doc_id"])] = frozenset(toks)
    return out


def save(mapping: Dict[str, FrozenSet[str]], path: str) -> None:
    with gzip.open(path, "wt", encoding="utf-8", newline="\n") as fh:
        for doc_id, terms in mapping.items():
            if terms:
                fh.write(f"{doc_id}\t{' '.join(sorted(terms))}\n")
            else:
                fh.write(f"{doc_id}\n")


def load(path: str) -> Dict[str, FrozenSet[str]]:
    out: Dict[str, FrozenSet[str]] = {}
    if not os.path.isfile(path):
        return out
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if not line:
                continue
            doc_id, _, rest = line.partition("\t")
            out[doc_id] = frozenset(rest.split()) if rest else frozenset()
    return out
