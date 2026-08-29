#!/usr/bin/env python
"""
scripts/codex_index_analysis.py — CODEX_PHASE2_AUDIT_AND_ENDGAME §12.
Decode the persisted v5 postings.bin and account for every bit: per-block
header bytes, gap bits (fixed vs PForDelta-patched), tf-mask bits,
tf-exception bits; width histograms; codec-mode mix; tf value histogram
+ Shannon lower bound. Points at where the postings file is still
spending bits.

    python scripts/codex_index_analysis.py --index-dir <dir>
    python scripts/codex_index_analysis.py --corpus data/full/corpus.jsonl
"""
import argparse
import collections
import math
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from submission.indexer import InvertedIndex

BLOCK = 128


def _rv(buf, pos):
    v = 0
    for i in range(5):
        byte = buf[pos]; pos += 1
        v |= (byte & 0x7F) << (7 * i)
        if not (byte & 0x80):
            return v, pos
    raise ValueError("varint overflow")


class Bits:
    def __init__(self, buf, start):
        self.buf = buf; self.start = start; self.bitpos = 0

    def get(self, w):
        if w == 0:
            return 0
        v = 0
        for b in range(w):
            byte_i = (self.bitpos + b) >> 3
            v |= ((self.buf[self.start + byte_i] >> ((self.bitpos + b) & 7)) & 1) << b
        self.bitpos += w
        return v


def analyse(index_dir):
    meta = open(os.path.join(index_dir, "meta.bin"), "rb").read()
    import struct
    magic = meta[:8]
    N, vocab = struct.unpack_from("<II", meta, 8)

    tb = open(os.path.join(index_dir, "terms.bin"), "rb").read()
    pos = 0
    for i in range(vocab):
        if i % 16 == 0:
            ln, pos = _rv(tb, pos); pos += ln
        else:
            sh, pos = _rv(tb, pos); su, pos = _rv(tb, pos); pos += su
    strings_bytes = pos
    dfs = []
    for _ in range(vocab):
        df, pos = _rv(tb, pos); dfs.append(df)
    df_bytes = len(tb) - strings_bytes
    total_postings = sum(dfs)

    pb = open(os.path.join(index_dir, "postings.bin"), "rb").read()
    p = 0
    n_blocks = patched_blocks = exc_blocks = 0
    firstdoc_bytes = header_bytes = 0
    gap_bit_total = patch_bit_total = mask_bit_total = tf_exc_bit_total = 0
    gapw = collections.Counter(); tfw = collections.Counter()
    tf_hist = collections.Counter()

    for df in dfs:
        base = 0
        while base < df:
            n = min(BLOCK, df - base)
            n_blocks += 1
            _, np_ = _rv(pb, p); firstdoc_bytes += np_ - p; p = np_
            hdr = pb[p]; p += 1; header_bytes += 1
            gap_bits = hdr & 0x3F
            has_exc = bool(hdr & 0x40)
            patched = bool(hdr & 0x80)
            gapw[gap_bits] += 1
            tf_bits = 0
            if has_exc:
                tf_bits = pb[p]; p += 1; header_bytes += 1; exc_blocks += 1
                tfw[tf_bits] += 1
            pfe = phw = 0
            if patched:
                pfe = pb[p]; phw = pb[p + 1]; p += 2; header_bytes += 2; patched_blocks += 1
            br = Bits(pb, p)
            for _ in range(n - 1):
                br.get(gap_bits)
            if patched:
                for _ in range(pfe):
                    br.get(7); br.get(phw)
            exc = 0
            if has_exc:
                bitsmask = [br.get(1) for _ in range(n)]
                exc = sum(bitsmask)
                for _ in range(exc):
                    tf_hist[min(br.get(tf_bits) + 2, 25)] += 1
                for m in bitsmask:
                    if not m:
                        tf_hist[1] += 1
            else:
                tf_hist[1] += n
            gap_bit_total += gap_bits * (n - 1)
            patch_bit_total += pfe * (7 + phw)
            mask_bit_total += n if has_exc else 0
            tf_exc_bit_total += tf_bits * exc
            total_bits = gap_bits * (n - 1) + pfe * (7 + phw) + (n if has_exc else 0) + tf_bits * exc
            p += (total_bits + 7) // 8
            base += n

    files = {f: os.path.getsize(os.path.join(index_dir, f))
             for f in os.listdir(index_dir) if not f.startswith("_")}
    tot = sum(files.values())
    pf = files["postings.bin"]
    print(f"{index_dir}\nmagic={magic}  N={N:,} vocab={vocab:,} postings={total_postings:,} blocks={n_blocks:,}")
    print("\n-- files --")
    for f, s in sorted(files.items(), key=lambda kv: -kv[1]):
        print(f"  {f:14s} {s:>12,}  {s/tot*100:5.1f}%")
    print(f"  {'TOTAL':14s} {tot:>12,}   (size-score threshold ~18,238,301)")
    print(f"  terms.bin  strings={strings_bytes:,}  df={df_bytes:,}")

    print(f"\n-- postings.bin bit budget ({pf:,} B) --")
    print(f"  first-doc varints : {firstdoc_bytes:>11,} B  {firstdoc_bytes/pf*100:4.1f}%")
    print(f"  block headers     : {header_bytes:>11,} B  {header_bytes/pf*100:4.1f}%")
    print(f"  packed gap lows   : {gap_bit_total//8:>11,} B  {gap_bit_total/8/pf*100:4.1f}%   {gap_bit_total/total_postings:.2f} bits/posting")
    print(f"  PForDelta patches : {patch_bit_total//8:>11,} B  {patch_bit_total/8/pf*100:4.1f}%")
    print(f"  tf>1 bitmask      : {mask_bit_total//8:>11,} B  {mask_bit_total/8/pf*100:4.1f}%")
    print(f"  tf exceptions     : {tf_exc_bit_total//8:>11,} B  {tf_exc_bit_total/8/pf*100:4.1f}%")
    print(f"  blocks: {patched_blocks:,} PForDelta ({patched_blocks/n_blocks*100:.0f}%), "
          f"{exc_blocks:,} with tf>1 ({exc_blocks/n_blocks*100:.0f}%), "
          f"{n_blocks-exc_blocks:,} all-tf=1")

    tt = sum(tf_hist.values())
    H = -sum((c/tt) * math.log2(c/tt) for c in tf_hist.values())
    print(f"\n  tf histogram: " + "  ".join(f"{v}:{tf_hist[v]/tt*100:.1f}%" for v in sorted(tf_hist)[:8]))
    print(f"  tf-stream Shannon entropy {H:.3f} bits/posting -> lower bound "
          f"{H*total_postings/8/1e6:.2f} MB  (current tf cost "
          f"{(mask_bit_total+tf_exc_bit_total)/8/1e6:.2f} MB)")
    print(f"  gap-width hist: " + "  ".join(f"{w}:{gapw[w]}" for w in sorted(gapw)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index-dir")
    ap.add_argument("--corpus", default="data/full/corpus.jsonl")
    args = ap.parse_args()
    if args.index_dir:
        analyse(args.index_dir)
        return
    d = tempfile.mkdtemp(prefix="codexidx_")
    idx = InvertedIndex()
    idx.build_from_path(args.corpus, remove_stopwords=True, stem=True)
    idx.save(d)
    analyse(d)
    for f in os.listdir(d):
        os.remove(os.path.join(d, f))
    os.rmdir(d)


if __name__ == "__main__":
    main()
