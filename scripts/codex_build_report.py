#!/usr/bin/env python
"""
scripts/codex_build_report.py — final-report resource metrics for the
grader's three entrypoints (submission/retrieve.py), run exactly as the
harness runs them.

  build   : build_index() -> peak RSS, wall time, on-disk hash
  query   : load_index() then repeated retrieve() -> load time + p50/p95/
            p99/mean query latency + steady-state RSS
  scale   : build_index() over N x-multiplied copies of the corpus ->
            peak-RSS-vs-corpus-bytes slope (the < 8 GB headroom check)

    python scripts/codex_build_report.py build  data/full/corpus.jsonl  /tmp/idx
    python scripts/codex_build_report.py query  /tmp/idx
    python scripts/codex_build_report.py scale  data/full/corpus.jsonl  1 3 6
"""
import hashlib
import json
import os
import resource
import statistics
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

QUERIES = "data/full/queries_dev.tsv"


def _peak_rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _index_hash(d):
    h = hashlib.sha256()
    for fn in sorted(os.listdir(d)):
        h.update(fn.encode())
        h.update(hashlib.sha256(open(os.path.join(d, fn), "rb").read()).digest())
    return h.hexdigest()


def _fresh_dir(d):
    os.makedirs(d, exist_ok=True)
    for f in os.listdir(d):
        p = os.path.join(d, f)
        if os.path.isfile(p):
            os.remove(p)


def do_build(corpus, idx_dir):
    from submission import retrieve as R
    _fresh_dir(idx_dir)
    t0 = time.perf_counter()
    R.build_index(corpus, idx_dir)
    dt = time.perf_counter() - t0
    csize = os.path.getsize(corpus)
    ndocs = sum(1 for _ in open(corpus, "rb"))
    isize = sum(os.path.getsize(os.path.join(idx_dir, f)) for f in os.listdir(idx_dir))
    rss = _peak_rss_mb()
    print(json.dumps({
        "corpus_mb": round(csize / 1e6, 1), "docs": ndocs,
        "index_mb": round(isize / 1e6, 3), "build_s": round(dt, 2),
        "peak_rss_mb": round(rss, 0), "rss_per_corpus": round(rss * 1e6 / csize, 2),
        "index_hash": _index_hash(idx_dir)[:24],
    }))


def do_query(idx_dir, reps=30):
    from submission import retrieve as R
    from harness.trec_io import read_queries
    t0 = time.perf_counter()
    R.load_index(idx_dir)
    load_s = time.perf_counter() - t0
    qs = read_queries(QUERIES)
    for _ in range(3):
        for _, t in qs:
            R.retrieve(t, 10)
    lat = []
    for _ in range(reps):
        for _, t in qs:
            a = time.perf_counter_ns()
            R.retrieve(t, 10)
            lat.append((time.perf_counter_ns() - a) / 1e6)
    lat.sort()

    def pc(q):
        return lat[min(len(lat) - 1, int(q * len(lat)))]

    print(json.dumps({
        "load_s": round(load_s, 2), "queries": len(qs), "samples": len(lat),
        "mean_ms": round(statistics.mean(lat), 3), "p50_ms": round(pc(.5), 3),
        "p95_ms": round(pc(.95), 3), "p99_ms": round(pc(.99), 3), "max_ms": round(lat[-1], 3),
        "steady_rss_mb": round(_peak_rss_mb(), 0),
    }))


def do_scale(corpus, mults):
    import json as _j
    base_lines = open(corpus, encoding="utf-8").read().splitlines()
    out = []
    for m in mults:
        big = f"/tmp/codex_scale_{m}x.jsonl"
        if not os.path.exists(big):
            with open(big, "w", encoding="utf-8") as f:
                for k in range(m):
                    pfx = f"{k:02d}"
                    for ln in base_lines:
                        o = _j.loads(ln)
                        o["doc_id"] = pfx + str(o["doc_id"])
                        f.write(_j.dumps(o) + "\n")
        # child process per multiple so peak RSS is isolated
        import subprocess
        r = subprocess.run([sys.executable, __file__, "build", big, f"/tmp/codex_scale_idx_{m}"],
                           capture_output=True, text=True)
        rec = json.loads(r.stdout.strip().splitlines()[-1])
        out.append(rec)
        print(f"  {m}x: corpus {rec['corpus_mb']} MB / {rec['docs']} docs -> "
              f"peak RSS {rec['peak_rss_mb']} MB  ({rec['rss_per_corpus']}x)")
    if len(out) >= 2:
        x0, x1 = out[0]["corpus_mb"], out[-1]["corpus_mb"]
        y0, y1 = out[0]["peak_rss_mb"], out[-1]["peak_rss_mb"]
        slope = (y1 - y0) / (x1 - x0)
        intercept = y0 - slope * x0
        print(f"  linear fit: peak RSS ~= {slope:.2f} x corpus_MB + {intercept:.0f} MB")
        for gb in (2, 4, 8):
            print(f"    corpus {gb} GB -> ~{(slope * gb * 1000 + intercept) / 1000:.1f} GB peak")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "build":
        do_build(sys.argv[2], sys.argv[3])
    elif mode == "query":
        do_query(sys.argv[2])
    elif mode == "scale":
        do_scale(sys.argv[2], [int(x) for x in sys.argv[3:]])
    else:
        sys.exit(f"unknown mode {mode!r}")
