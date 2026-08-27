"""
tests/test_persistence_robustness.py — SUBMISSION_READINESS_FIX_PLAN.md
Section 11: the compressed (delta+varint) persistence format must fail
cleanly on a truncated or corrupt index_dir, not silently decode garbage
or hang. Also covers Section 20 (determinism): building the same corpus
twice must produce identical persisted bytes and identical retrieval
output.
"""
import hashlib
import os

import pytest

from submission.indexer import InvertedIndex

CORPUS = [
    ("d1", "the cat sat on the mat"),
    ("d2", "dogs and cats are pets"),
    ("d3", "python is a great programming language for data science"),
]


def build_and_save(tmp_path, name="index"):
    idx = InvertedIndex()
    idx.build(CORPUS)
    out = tmp_path / name
    out.mkdir()
    idx.save(str(out))
    return out


def test_truncated_postings_file_raises_cleanly(tmp_path):
    index_dir = build_and_save(tmp_path)
    postings_path = index_dir / "postings.bin"
    original = postings_path.read_bytes()
    assert len(original) > 4, "test corpus too small to produce a truncatable postings.bin"
    postings_path.write_bytes(original[: len(original) // 2])

    with pytest.raises(RuntimeError):
        InvertedIndex.load(str(index_dir))


def test_truncated_meta_file_raises_cleanly(tmp_path):
    index_dir = build_and_save(tmp_path)
    meta_path = index_dir / "meta.bin"
    meta_path.write_bytes(meta_path.read_bytes()[:4])  # cut off mid-magic

    with pytest.raises(RuntimeError):
        InvertedIndex.load(str(index_dir))


def test_bad_magic_raises_cleanly(tmp_path):
    index_dir = build_and_save(tmp_path)
    meta_path = index_dir / "meta.bin"
    data = bytearray(meta_path.read_bytes())
    data[0:8] = b"NOTVALID"
    meta_path.write_bytes(bytes(data))

    with pytest.raises(RuntimeError):
        InvertedIndex.load(str(index_dir))


def test_empty_postings_file_raises_cleanly(tmp_path):
    index_dir = build_and_save(tmp_path)
    (index_dir / "postings.bin").write_bytes(b"")

    with pytest.raises(RuntimeError):
        InvertedIndex.load(str(index_dir))


def test_missing_file_raises_cleanly(tmp_path):
    index_dir = build_and_save(tmp_path)
    os.remove(index_dir / "terms.bin")

    with pytest.raises(RuntimeError):
        InvertedIndex.load(str(index_dir))


# ---------------------------------------------------------------------------
# Determinism (Section 20): building the same corpus twice must give
# identical persisted bytes and identical retrieval output.
# ---------------------------------------------------------------------------

def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_build_is_byte_for_byte_deterministic(tmp_path):
    dir_a = build_and_save(tmp_path, "a")
    dir_b = build_and_save(tmp_path, "b")

    files_a = sorted(os.listdir(dir_a))
    files_b = sorted(os.listdir(dir_b))
    assert files_a == files_b

    for fname in files_a:
        assert _sha256(dir_a / fname) == _sha256(dir_b / fname), f"{fname} differs between two builds of the same corpus"


def test_build_is_deterministic_in_retrieval_output(tmp_path):
    from submission import bm25

    idx_a = InvertedIndex.load(str(build_and_save(tmp_path, "a2")))
    idx_b = InvertedIndex.load(str(build_and_save(tmp_path, "b2")))

    bm25.build(idx_a)
    result_a = bm25.score("cats dogs python", 10, k1=1.2, b=0.75)
    bm25.build(idx_b)
    result_b = bm25.score("cats dogs python", 10, k1=1.2, b=0.75)

    assert result_a == result_b
