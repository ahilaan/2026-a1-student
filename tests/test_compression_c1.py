"""Focused acceptance tests for C1 cross-block first-document deltas."""

import hashlib

import pytest

from submission.indexer import InvertedIndex


BLOCK_SIZE = 128
FULL_DENSE_BLOCK_BYTES = 1 + 2 + (BLOCK_SIZE // 8)
SECOND_BLOCK_OFFSET = FULL_DENSE_BLOCK_BYTES


def _dense_index(tmp_path, name, count=260):
    """A nonzero first doc plus one dense term gives known boundaries."""
    idx = InvertedIndex()
    corpus = [(f"f{i}", "filler") for i in range(5)]
    corpus.extend((f"d{i}", "anchor") for i in range(count))
    idx.build(corpus)
    out = tmp_path / name
    out.mkdir()
    idx.save(str(out))
    return idx, out


def test_c1_dense_multiblock_roundtrip_and_exact_byte_saving(tmp_path):
    idx, out = _dense_index(tmp_path, "index")
    postings = (out / "postings.bin").read_bytes()

    # Three anchor blocks start at docs 5, 133 and 261. v3's absolute
    # first-doc varints cost 1+2+2 bytes; v4 stores 5,1,1 and costs 1+1+1.
    # The trailing five-posting "filler" list is the same in both formats.
    # All other
    # block bytes are identical, so this targeted corpus saves exactly 2 B.
    assert (out / "meta.bin").read_bytes()[:8] == b"SPIDX004"
    assert postings[0] == 5
    assert postings[SECOND_BLOCK_OFFSET] == 1
    assert postings[2 * FULL_DENSE_BLOCK_BYTES] == 1
    assert len(postings) == 46
    assert len(postings) + 2 == 48  # reconstructed v3 size

    loaded = InvertedIndex.load(str(out))
    direct = idx._cpp.bm25_score("anchor", 260, 1.2, 0.75)
    roundtripped = loaded._cpp.bm25_score("anchor", 260, 1.2, 0.75)
    assert roundtripped == direct


@pytest.mark.parametrize(
    ("replacement", "message"),
    [
        (b"\x00", "invalid first-doc delta"),
        (b"\xff\xff\xff\xff\x0f", "invalid first-doc delta"),
        (b"\x80\x80\x80\x80\x80", "varint overflow"),
    ],
)
def test_c1_corrupt_cross_block_delta_is_rejected(tmp_path, replacement, message):
    _, out = _dense_index(tmp_path, "index")
    path = out / "postings.bin"
    postings = path.read_bytes()
    path.write_bytes(
        postings[:SECOND_BLOCK_OFFSET]
        + replacement
        + postings[SECOND_BLOCK_OFFSET + 1 :]
    )

    with pytest.raises(RuntimeError, match=message):
        InvertedIndex.load(str(out))


def test_c1_multiblock_bytes_are_deterministic(tmp_path):
    _, first = _dense_index(tmp_path, "first")
    _, second = _dense_index(tmp_path, "second")

    first_bytes = (first / "postings.bin").read_bytes()
    second_bytes = (second / "postings.bin").read_bytes()
    assert hashlib.sha256(first_bytes).digest() == hashlib.sha256(second_bytes).digest()
