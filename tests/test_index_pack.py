"""tests/test_index_pack.py — the persisted-index container
(submission/index_pack.py, FINAL_MEMORY_REDUCTION_PASS). build_index() now
leaves a single lzma/gzip artifact in index_dir; these check the round-trip
is byte-exact, deterministic, and fails loudly on corruption."""
import os

import pytest

from submission import index_pack


def _make_src(tmp_path):
    d = tmp_path / "src"
    d.mkdir()
    (d / "meta.bin").write_bytes(b"SPIDX\x00\x01\x02" + bytes(range(30)))
    (d / "postings.bin").write_bytes(bytes(range(256)) * 400)      # compressible
    (d / "docids.bin").write_bytes(os.urandom(4096))               # ~incompressible
    (d / "terms.bin").write_bytes(b"the quick brown fox " * 500)   # very compressible
    (d / "_census.json").write_bytes(b'{"ignore":1}')              # underscore -> skipped
    return d


def test_pack_unpack_round_trip_is_byte_exact(tmp_path):
    src = _make_src(tmp_path)
    pack = tmp_path / "index.pack"
    index_pack.pack(str(src), str(pack))
    out = tmp_path / "out"
    index_pack.unpack(str(pack), str(out))

    src_files = {f for f in os.listdir(src) if not f.startswith("_")}
    assert set(os.listdir(out)) == src_files
    for f in src_files:
        assert (out / f).read_bytes() == (src / f).read_bytes()
    assert not (out / "_census.json").exists()


def test_pack_is_deterministic_and_smaller(tmp_path):
    src = _make_src(tmp_path)
    a, b = tmp_path / "a.pack", tmp_path / "b.pack"
    index_pack.pack(str(src), str(a))
    index_pack.pack(str(src), str(b))
    assert a.read_bytes() == b.read_bytes()
    raw = sum((src / f).stat().st_size for f in os.listdir(src) if not f.startswith("_"))
    assert a.stat().st_size < raw


def test_unpack_rejects_corruption(tmp_path):
    src = _make_src(tmp_path)
    pack = tmp_path / "index.pack"
    index_pack.pack(str(src), str(pack))
    blob = bytearray(pack.read_bytes())

    bad_magic = tmp_path / "bad_magic.pack"
    bad_magic.write_bytes(b"XXXXXXXX" + bytes(blob[8:]))
    with pytest.raises(ValueError):
        index_pack.unpack(str(bad_magic), str(tmp_path / "o1"))

    truncated = tmp_path / "truncated.pack"
    truncated.write_bytes(bytes(blob[: len(blob) // 2]))
    with pytest.raises(Exception):
        index_pack.unpack(str(truncated), str(tmp_path / "o2"))
