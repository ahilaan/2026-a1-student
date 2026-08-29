"""
tests/test_build_parallel.py — build_from_path() splits the per-document
tokenize/accumulate work across a small std::thread pool over contiguous
doc-id ranges (submission/cpp/index.cpp). The build must stay
byte-for-byte deterministic regardless of how many workers ran it: each
shard's posting lists carry global doc ids and shards are concatenated in
range order, so no sort and no scheduling dependence.

SPIDX_BUILD_THREADS pins the worker count; corpora under 2000 docs are
forced single-threaded, so this uses a synthetic corpus above that.
"""
import hashlib
import json
import os

import pytest

from submission.indexer import InvertedIndex

_VOCAB = (
    "coronavirus sars cov pandemic transmission vaccine antiviral immunity "
    "respiratory infection clinical outbreak epidemiology incubation asymptomatic "
    "remdesivir hydroxychloroquine ventilator icu comorbidity mortality serology "
    "antibody spike protein receptor genome sequencing variant lineage mutation"
).split()


def _write_corpus(path, ndocs=2600):
    with open(path, "w", encoding="utf-8") as fh:
        for i in range(ndocs):
            # deterministic pseudo-random bag of words, length varying by doc
            words = [_VOCAB[(i * 7 + j * 13) % len(_VOCAB)] for j in range(3 + (i % 17))]
            fh.write(json.dumps({"doc_id": f"cord{i:06d}", "text": " ".join(words)}) + "\n")


def _build_hash(corpus_path, out_dir, threads):
    os.makedirs(out_dir, exist_ok=True)
    os.environ["SPIDX_BUILD_THREADS"] = str(threads)
    try:
        idx = InvertedIndex()
        idx.build_from_path(str(corpus_path), remove_stopwords=True, stem=True)
        idx.save(str(out_dir))
    finally:
        del os.environ["SPIDX_BUILD_THREADS"]
    digest = hashlib.sha256()
    for fn in sorted(os.listdir(out_dir)):
        digest.update(fn.encode())
        digest.update(hashlib.sha256((out_dir / fn).read_bytes()).digest())
    return digest.hexdigest()


@pytest.mark.parametrize("threads", [2, 3, 4, 7])
def test_parallel_build_is_byte_identical_to_single_threaded(tmp_path, threads):
    corpus = tmp_path / "corpus.jsonl"
    _write_corpus(str(corpus))
    ref = _build_hash(corpus, (tmp_path / "ref"), 1)
    got = _build_hash(corpus, (tmp_path / f"t{threads}"), threads)
    assert got == ref, f"{threads}-worker build differs from single-threaded"


def test_parallel_build_repeatable(tmp_path):
    corpus = tmp_path / "corpus.jsonl"
    _write_corpus(str(corpus))
    a = _build_hash(corpus, (tmp_path / "a"), 4)
    b = _build_hash(corpus, (tmp_path / "b"), 4)
    assert a == b


def test_mmap_and_heap_ingestion_are_byte_identical(tmp_path):
    """build_from_path() mmaps the corpus where it can and heap-reads it
    otherwise (SPIDX_NO_MMAP forces the fallback). Both must produce the
    identical index."""
    corpus = tmp_path / "corpus.jsonl"
    _write_corpus(str(corpus))
    ref = _build_hash(corpus, (tmp_path / "mmap"), 4)
    os.environ["SPIDX_NO_MMAP"] = "1"
    try:
        got = _build_hash(corpus, (tmp_path / "heap"), 4)
    finally:
        del os.environ["SPIDX_NO_MMAP"]
    assert got == ref
