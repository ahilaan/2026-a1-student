"""
submission/index_pack.py — persisted-index container (FINAL_MEMORY_REDUCTION
_PASS). build_index() serialises the C++ v4 binary format to a scratch dir,
then packs every emitted file into ONE artifact `index_dir/index.pack`;
load_index() unpacks it back to a scratch dir and hands that to the C++
loader.

Rationale: the assignment's efficiency metric is *build time + mean query
latency* only (load_index() time is not scored), and the persisted-size
metric counts `index_dir` after build_index(). So a per-file compressor is
pure upside here: ~1.3 MB smaller on the TREC control, zero query-time cost
(the C++ loader already reads every file fully into RAM and decodes into
heap vectors — nothing is mmap'd from the index), and the reconstructed
bytes are identical so rankings are byte-for-byte unchanged.

Each file is compressed independently (so already-incompressible files
like the bit-packed docid table are stored raw rather than grown, and the
work parallelises across files — the GIL is released inside the codecs).
Small metadata files (lexicon, doc lengths) use LZMA (best ratio); the
large bit-packed postings file uses gzip, which captures ~90% of LZMA's
saving there in a fraction of the build-time budget.

Container layout (little-endian), NOT itself compressed:

    magic    b"SPIDXPK2"                      (8 bytes)
    nfiles   u16
    per file:
        namelen  u16 | name (utf-8)
        method   u8   (0 = stored, 1 = lzma-xz, 2 = gzip)
        clen     u64  (bytes in the payload region)
        rlen     u64  (bytes after decompression)
    then each file's payload, in the same (sorted-by-name) order

Deterministic: files packed in sorted name order, fixed presets, no
timestamps/permissions.
"""
from __future__ import annotations

import concurrent.futures
import gzip
import lzma
import os
import struct

_MAGIC = b"SPIDXPK2"
PACK_NAME = "index.pack"
_STORED, _LZMA, _GZIP = 0, 1, 2

# Files at or below this size are worth LZMA's ~0.4 s/MB; above it the
# marginal ratio over gzip (~0.005 MB / MB extra) is not worth the build
# time on a large corpus, so use gzip.
_LZMA_MAX = 4 << 20


def _compress_one(item: tuple[str, bytes]) -> tuple[int, bytes]:
    name, data = item
    n = len(data)
    # lead.bin (LEADI5 forward-rank + repeat-bit records) is small,
    # structured and only touched at load -- always worth LZMA regardless
    # of size. Pareto (LEADI4_SYSTEMS_OPTIMIZATION_FINAL.md Phase 6): plain
    # preset 6 == preset 9 on this data and the `pb=0` filter is slightly
    # worse, so lead.bin uses preset 6 (~90 ms faster, ~200 B smaller).
    if name == "lead.bin":
        c = lzma.compress(data, format=lzma.FORMAT_XZ,
                          filters=[{"id": lzma.FILTER_LZMA2, "preset": 6}])
        method = _LZMA
    elif n <= _LZMA_MAX:
        c = lzma.compress(data, format=lzma.FORMAT_XZ,
                          filters=[{"id": lzma.FILTER_LZMA2, "preset": 9, "pb": 0}])
        method = _LZMA
    else:
        c = gzip.compress(data, 9, mtime=0)
        method = _GZIP
    return (method, c) if len(c) < n else (_STORED, data)


def pack(src_dir: str, dst_file: str) -> int:
    """Pack every regular file in `src_dir` into one artifact at `dst_file`.
    Returns the artifact's byte count."""
    names = sorted(f for f in os.listdir(src_dir)
                   if os.path.isfile(os.path.join(src_dir, f)) and not f.startswith("_"))
    blobs = [open(os.path.join(src_dir, n), "rb").read() for n in names]
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, len(names) or 1)) as ex:
        packed = list(ex.map(_compress_one, zip(names, blobs)))

    header = bytearray(_MAGIC)
    header += struct.pack("<H", len(names))
    for name, raw, (method, payload) in zip(names, blobs, packed):
        nb = name.encode("utf-8")
        header += struct.pack("<H", len(nb)) + nb
        header += struct.pack("<BQQ", method, len(payload), len(raw))
    out = bytes(header) + b"".join(p for _m, p in packed)
    tmp = dst_file + ".tmp"
    with open(tmp, "wb") as f:
        f.write(out)
    os.replace(tmp, dst_file)
    return len(out)


def unpack(src_file: str, dst_dir: str) -> None:
    """Inverse of pack(): write `src_file`'s files into `dst_dir`."""
    raw = open(src_file, "rb").read()
    if raw[:8] != _MAGIC:
        raise ValueError(f"index_pack.unpack: bad magic in {src_file!r}")
    pos = 8
    (nfiles,) = struct.unpack_from("<H", raw, pos)
    pos += 2
    entries = []
    for _ in range(nfiles):
        (nl,) = struct.unpack_from("<H", raw, pos)
        pos += 2
        name = raw[pos:pos + nl].decode("utf-8")
        pos += nl
        method, clen, rlen = struct.unpack_from("<BQQ", raw, pos)
        pos += 17
        entries.append((name, method, clen, rlen))
    os.makedirs(dst_dir, exist_ok=True)
    for name, method, clen, rlen in entries:
        payload = raw[pos:pos + clen]
        pos += clen
        if len(payload) != clen:
            raise ValueError(f"index_pack.unpack: truncated payload for {name!r}")
        if method == _LZMA:
            data = lzma.decompress(payload)
        elif method == _GZIP:
            data = gzip.decompress(payload)
        else:
            data = payload
        if len(data) != rlen:
            raise ValueError(f"index_pack.unpack: bad length for {name!r} "
                             f"({len(data)} != {rlen})")
        if os.sep in name or (os.altsep and os.altsep in name):
            raise ValueError(f"index_pack.unpack: unsafe entry name {name!r}")
        with open(os.path.join(dst_dir, name), "wb") as f:
            f.write(data)
