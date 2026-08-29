#!/usr/bin/env python
"""codex audit §L1 — per-component latency profile of the shipped fusion."""
import statistics
import sys
import time

sys.path.insert(0, ".")
from scripts import phase2_eval as P  # noqa: E402
from submission import retrieve as R  # noqa: E402
from harness.trec_io import read_queries  # noqa: E402

cpp, _ = P.build_or_load_index("stopwords+stem")
qs = read_queries(P.FULL_QUERIES)


def bench(fn, reps=25):
    for _ in range(3):
        [fn(t) for _, t in qs]
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        [fn(t) for _, t in qs]
        ts.append((time.perf_counter() - t0) / len(qs) * 1000)
    return statistics.median(ts)


P2 = lambda t: cpp.prf2_score(t, 100, 2.4, 0.6, 60, 30, 0.2, 0.2, True, 10.0, True, 0, 500)
RM = lambda t: cpp.rm3_score(t, 100, 2.4, 0.6, 50, 15, 0.5, 1000.0, 1.0, False, 60.0, 0.5, 0.15, 500)

print("median ms/query over 25 reps:")
print(f"  analyze only            : {bench(lambda t: cpp.analyze(t)):.3f}")
print(f"  bm25 first-pass k=200   : {bench(lambda t: cpp.bm25_score(t, 200, 2.4, 0.6)):.3f}")
print(f"  prf2 pooled  (arm 1)    : {bench(P2):.3f}")
print(f"  rm3 pooled   (arm 2)    : {bench(RM):.3f}")
print(f"  arm1 + arm2 (no fuse)   : {bench(lambda t: (P2(t), RM(t))):.3f}")
print(f"  full fusion (RRF merge) : {bench(lambda t: R._rrf_fuse(P2(t), RM(t), 10)):.3f}")

# rm3/prf2 without pooled rescore (full scan) for comparison
P2f = lambda t: cpp.prf2_score(t, 100, 2.4, 0.6, 60, 30, 0.2, 0.2, True, 10.0, True, 0, 0)
RMf = lambda t: cpp.rm3_score(t, 100, 2.4, 0.6, 50, 15, 0.5, 1000.0, 1.0, False, 60.0, 0.5, 0.15, 0)
print(f"\n  arm1 + arm2 UNPOOLED    : {bench(lambda t: (P2f(t), RMf(t))):.3f}  (pooled saves ~this - pooled)")
