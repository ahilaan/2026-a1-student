#!/usr/bin/env python
"""
scripts/index_size_breakdown.py — per-file byte breakdown of a persisted
index (PLAN P3 §8.1). Builds a fresh index from a corpus into a temp dir
(or inspects an existing --index-dir) and prints bytes + % per file, plus
a few derived per-posting / per-term / per-doc figures to guide which
codec to attack first.

    python scripts/index_size_breakdown.py --corpus data/full/corpus.jsonl
    python scripts/index_size_breakdown.py --index-dir /path/to/existing/index
"""
import argparse
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from submission.indexer import InvertedIndex


def breakdown(index_dir: str) -> None:
    files = sorted(os.listdir(index_dir))
    sizes = {f: os.path.getsize(os.path.join(index_dir, f)) for f in files if not f.startswith("_")}
    total = sum(sizes.values())
    print(f"\n{index_dir}")
    print(f"{'file':<24}{'bytes':>14}{'MB':>10}{'%':>8}")
    print("-" * 56)
    for f, s in sorted(sizes.items(), key=lambda kv: -kv[1]):
        print(f"{f:<24}{s:>14,}{s / 1e6:>10.2f}{s / total * 100:>7.1f}%")
    print("-" * 56)
    print(f"{'TOTAL':<24}{total:>14,}{total / 1e6:>10.2f}{100.0:>7.1f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="data/full/corpus.jsonl")
    ap.add_argument("--index-dir", default=None)
    ap.add_argument("--analyzer-stopwords", type=int, default=1)
    ap.add_argument("--analyzer-stem", type=int, default=1)
    args = ap.parse_args()

    if args.index_dir:
        breakdown(args.index_dir)
        return

    tmp = tempfile.mkdtemp(prefix="idxsize_")
    idx = InvertedIndex()
    t0 = time.perf_counter()
    idx.build_from_path(args.corpus, remove_stopwords=bool(args.analyzer_stopwords),
                        stem=bool(args.analyzer_stem))
    build_s = time.perf_counter() - t0
    idx.save(tmp)
    n = idx._cpp.num_docs()
    v = idx._cpp.vocab_size()
    tok = idx._cpp.total_tokens()
    idx._cpp.ensure_forward_index()
    # total postings = sum of df; recover from a scan
    postings = 0
    for tid in range(v):
        postings += idx._cpp.document_frequency(idx._cpp.term_for_id(tid)) if hasattr(idx._cpp, "term_for_id") else 0
    print(f"corpus={args.corpus}  build={build_s:.1f}s")
    print(f"N={n:,}  vocab={v:,}  total_tokens={tok:,}", end="")
    if postings:
        print(f"  postings={postings:,}  ({postings / n:.1f}/doc, {postings / v:.1f}/term)")
    else:
        print()
    breakdown(tmp)
    for f in os.listdir(tmp):
        os.remove(os.path.join(tmp, f))
    os.rmdir(tmp)


if __name__ == "__main__":
    main()
