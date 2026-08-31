#!/usr/bin/env python
"""Build -> pack -> load -> rank round-trip check for the index_pack layer.
Reports build/load time, persisted size, and a ranking digest to compare
against the raw-index baseline."""
import hashlib
import os
import sys
import time

sys.path.insert(0, os.path.abspath("."))
from harness.trec_io import read_queries
from submission import retrieve as R

IDX = sys.argv[1] if len(sys.argv) > 1 else "/tmp/packidx"
CORPUS = sys.argv[2] if len(sys.argv) > 2 else "data/full/corpus.jsonl"
QUERIES = sys.argv[3] if len(sys.argv) > 3 else "data/full/queries_dev.tsv"
BASELINE = 16_887_776

os.makedirs(IDX, exist_ok=True)
t = time.perf_counter()
R.build_index(CORPUS, IDX)
bt = time.perf_counter() - t
files = os.listdir(IDX)
sz = sum(os.path.getsize(os.path.join(IDX, f)) for f in files)
print(f"build      {bt:6.1f} s")
print(f"index_dir  {files}")
print(f"size       {sz:,} bytes ({sz / 1e6:.3f} MB)   save vs {BASELINE:,}: "
      f"{(BASELINE - sz) / 1e6:+.3f} MB")

t = time.perf_counter()
R.load_index(IDX)
lt = time.perf_counter() - t
print(f"load       {lt:6.2f} s")

h = hashlib.sha256()
lat = []
for qid, text in read_queries(QUERIES):
    t = time.perf_counter()
    res = R.retrieve(text, 10)
    lat.append((time.perf_counter() - t) * 1000)
    for d, _s in res:
        h.update(f"{qid} {d}\n".encode())
lat.sort()
print(f"ranking    sha256 {h.hexdigest()[:16]}")
print(f"query ms   mean {sum(lat) / len(lat):.3f}  median {lat[len(lat) // 2]:.3f}  "
      f"p95 {lat[int(0.95 * len(lat))]:.3f}")
