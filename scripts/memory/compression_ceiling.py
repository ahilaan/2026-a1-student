#!/usr/bin/env python
"""FINAL_MEMORY_REDUCTION_PASS Checkpoint B — generic-compression ceiling.

Compresses the untouched persisted index (whole-file and per-section) with
gzip / bz2 / lzma and reports size + comp/decomp time. load_index() time is
NOT part of the assignment efficiency metric (spec: efficiency = build time
+ mean query latency), so decompression cost is free -- only build-time
(compression) cost matters.
"""
import bz2
import gzip
import lzma
import os
import sys
import time

IDX = sys.argv[1] if len(sys.argv) > 1 else "runs/generalization/trec_covid_index"
FILES = ["meta.bin", "docids.bin", "doclen.bin", "terms.bin", "postings.bin"]
F = {f: open(os.path.join(IDX, f), "rb").read() for f in FILES}
tot = sum(len(v) for v in F.values())
whole = b"".join(F[f] for f in FILES)
print(f"baseline: {tot:,} bytes ({tot / 1e6:.3f} MB)\n")


def timed(fn, b):
    t = time.perf_counter()
    r = fn(b)
    return r, time.perf_counter() - t


print("--- whole-file wrappers ---")
for name, comp, dec in [
    ("gzip-9", lambda b: gzip.compress(b, 9), gzip.decompress),
    ("bz2-9", lambda b: bz2.compress(b, 9), bz2.decompress),
    ("lzma-0", lambda b: lzma.compress(b, preset=0), lzma.decompress),
    ("lzma-1", lambda b: lzma.compress(b, preset=1), lzma.decompress),
    ("lzma-2", lambda b: lzma.compress(b, preset=2), lzma.decompress),
    ("lzma-3", lambda b: lzma.compress(b, preset=3), lzma.decompress),
    ("lzma-6", lambda b: lzma.compress(b, preset=6), lzma.decompress),
    ("lzma-9", lambda b: lzma.compress(b, preset=9), lzma.decompress),
]:
    c, ct = timed(comp, whole)
    d, dt = timed(dec, c)
    assert d == whole
    print(f"  {name:8s} {len(c):>11,}  save {(tot - len(c)) / 1e6:6.3f} MB  "
          f"comp {ct * 1000:7.0f}ms  decomp {dt * 1000:6.0f}ms")

print("\n--- per-file lzma-9 (keeps postings mmap-friendly if left raw) ---")
per = {}
for f, b in F.items():
    c = lzma.compress(b, preset=9)
    per[f] = len(c)
    print(f"  {f:13s} {len(b):>11,} -> {len(c):>11,}  save {(len(b) - len(c)) / 1e3:8.1f} KB")

print("\n--- hybrid: metadata blob compressed, postings.bin raw ---")
meta_blob = b"".join(F[f] for f in ["meta.bin", "docids.bin", "doclen.bin", "terms.bin"])
for p in (1, 3, 6, 9):
    c, ct = timed(lambda b: lzma.compress(b, preset=p), meta_blob)
    newtot = len(c) + len(F["postings.bin"])
    print(f"  meta-lzma{p} + raw postings: {newtot:,}  save {(tot - newtot) / 1e6:.3f} MB  comp {ct * 1000:.0f}ms")
for p in (1, 3, 6, 9):
    c, ct = timed(lambda b: gzip.compress(b, p), meta_blob) if p < 10 else (None, 0)
for p in (6, 9):
    c, ct = timed(lambda b: gzip.compress(b, p), meta_blob)
    newtot = len(c) + len(F["postings.bin"])
    print(f"  meta-gzip{p} + raw postings: {newtot:,}  save {(tot - newtot) / 1e6:.3f} MB  comp {ct * 1000:.0f}ms")

print("\n--- postings.bin alone, low presets (build-time sensitive) ---")
for p in (1, 2, 3, 4, 6):
    c, ct = timed(lambda b: lzma.compress(b, preset=p), F["postings.bin"])
    print(f"  postings lzma{p}: {len(c):,}  save {(len(F['postings.bin']) - len(c)) / 1e6:.3f} MB  comp {ct * 1000:.0f}ms")
