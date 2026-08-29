#!/usr/bin/env python
"""
scripts/codex_index_analysis.py — CODEX_PHASE2_AUDIT_AND_ENDGAME §12.
Decode the persisted v4 postings.bin and account for every bit: per-block
header bytes, gap bits, tf-mask bits, tf-exception bits; gap-width and
tf-width histograms; all-tf=1 block fraction; df histogram; and the
Shannon lower bound for the tf and gap streams. Points at where the
16.3 MB postings file is wasting bits before any codec change.

    python scripts/codex_index_analysis.py --index-dir <dir>
    python scripts/codex_index_analysis.py --corpus data/full/corpus.jsonl   # builds a temp index
"""
import argparse
import collections
import math
import os
import struct
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from submission.indexer import InvertedIndex

BLOCK = 128


def _read_varint(buf, pos):
    v = 0
    for i in range(5):
        byte = buf[pos]
        pos += 1
        v |= (byte & 0x7F) << (7 * i)
        if not (byte & 0x80):
            return v, pos
    raise ValueError("varint overflow")


def _decode_terms(path):
    """front-coded terms.bin -> list of df (in stored order)."""
    data = open(path, "rb").read()
    return data  # only need df stream length accounting; caller uses meta vocab


def analyse(index_dir):
    meta = open(os.path.join(index_dir, "meta.bin"), "rb").read()
    magic = meta[:8]
    N, vocab = struct.unpack_from("<II", meta, 8)
    total_tokens = struct.unpack_from("<Q", meta, 16)[0]

    # terms.bin: front-coded strings (blocks of 16) then vocab varint dfs.
    tb = open(os.path.join(index_dir, "terms.bin"), "rb").read()
    pos = 0
    prev = b""
    for i in range(vocab):
        if i % 16 == 0:
            ln, pos = _read_varint(tb, pos)
            prev = tb[pos:pos + ln]
            pos += ln
        else:
            shared, pos = _read_varint(tb, pos)
            suf, pos = _read_varint(tb, pos)
            prev = prev[:shared] + tb[pos:pos + suf]
            pos += suf
    dfs = []
    for _ in range(vocab):
        df, pos = _read_varint(tb, pos)
        dfs.append(df)
    terms_string_bytes = 0  # recompute quickly
    # (string byte cost = pos_after_strings; dfs cost = len(tb) - that)
    # redo to capture the split point
    pos2 = 0
    prev = b""
    for i in range(vocab):
        if i % 16 == 0:
            ln, pos2 = _read_varint(tb, pos2)
            pos2 += ln
        else:
            shared, pos2 = _read_varint(tb, pos2)
            suf, pos2 = _read_varint(tb, pos2)
            pos2 += suf
    terms_string_bytes = pos2
    terms_df_bytes = len(tb) - pos2

    pb = open(os.path.join(index_dir, "postings.bin"), "rb").read()
    total_postings = sum(dfs)

    n_blocks = 0
    header_bytes = 0
    gap_bit_total = 0
    mask_bit_total = 0
    tf_exc_bit_total = 0
    gap_w_hist = collections.Counter()
    tf_w_hist = collections.Counter()
    all_tf1_blocks = 0
    zero_exc_blocks = 0
    tf_hist = collections.Counter()
    gap_hist = collections.Counter()   # capped
    firstdoc_bytes = 0

    p = 0
    for df in dfs:
        prev_doc = 0
        first_posting = True
        base = 0
        while base < df:
            n = min(BLOCK, df - base)
            n_blocks += 1
            v0, np_ = _read_varint(pb, p)
            firstdoc_bytes += (np_ - p)
            p = np_
            gap_bits = pb[p]; tf_bits = pb[p + 1]; p += 2
            header_bytes += (np_ - (p - 2 - (np_ - p) if False else 0))  # tracked below
            header_bytes_here = (np_ - (p - 2)) if False else 0
            gap_w_hist[gap_bits] += 1
            tf_w_hist[tf_bits] += 1
            # bit regions
            gapbits = gap_bits * (n - 1)
            maskbits = n
            # need popcount of the mask to know exception bits -> decode
            br_start = p
            total_body_bits_wo_exc = gapbits + maskbits
            # read mask bits to count exceptions
            # decode gaps first
            bitpos = 0

            def getbits(width):
                nonlocal bitpos
                if width == 0:
                    return 0
                val = 0
                for b in range(width):
                    bytei = (bitpos + b) >> 3
                    biti = (bitpos + b) & 7
                    val |= ((pb[br_start + bytei] >> biti) & 1) << b
                bitpos += width
                return val

            docs = [v0 if base == 0 else prev_doc + v0]
            for _ in range(n - 1):
                g = getbits(gap_bits)
                docs.append(docs[-1] + 1 + g)
                gap_hist[min(g, 40)] += 1
            exc = 0
            excmask = []
            for _ in range(n):
                bit = getbits(1)
                excmask.append(bit)
                exc += bit
            for _ in range(exc):
                tv = getbits(tf_bits)
                tf_hist[min(tv + 2, 20)] += 1
            for m in excmask:
                if not m:
                    tf_hist[1] += 1
            total_body_bits = gapbits + maskbits + tf_bits * exc
            block_bytes = (total_body_bits + 7) // 8
            p = br_start + block_bytes

            gap_bit_total += gapbits
            mask_bit_total += maskbits
            tf_exc_bit_total += tf_bits * exc
            if exc == 0:
                all_tf1_blocks += 1
            if tf_bits == 0:
                zero_exc_blocks += 1
            prev_doc = docs[-1]
            base += n
            first_posting = False

    header_bytes = firstdoc_bytes + 2 * n_blocks

    def entropy_bits(counter, total):
        h = 0.0
        for c in counter.values():
            pr = c / total
            h -= pr * math.log2(pr)
        return h

    print(f"index_dir = {index_dir}")
    print(f"magic={magic}  N={N:,}  vocab={vocab:,}  postings={total_postings:,}  blocks={n_blocks:,}")
    files = {f: os.path.getsize(os.path.join(index_dir, f))
             for f in os.listdir(index_dir) if not f.startswith("_")}
    tot = sum(files.values())
    print("\n-- file sizes --")
    for f, s in sorted(files.items(), key=lambda kv: -kv[1]):
        print(f"  {f:16s} {s:>12,}  {s/tot*100:5.1f}%")
    print(f"  {'TOTAL':16s} {tot:>12,}")
    print(f"\n  terms.bin  strings={terms_string_bytes:,}  df={terms_df_bytes:,}")

    print("\n-- postings.bin bit budget --")
    pf = os.path.getsize(os.path.join(index_dir, 'postings.bin'))
    print(f"  first-doc varints : {firstdoc_bytes:>12,} B  ({firstdoc_bytes/pf*100:.1f}%)")
    print(f"  gap_bits+tf_bits u8: {2*n_blocks:>12,} B  ({2*n_blocks/pf*100:.1f}%)")
    print(f"  packed doc gaps    : {gap_bit_total//8:>12,} B  ({gap_bit_total/8/pf*100:.1f}%)  ({gap_bit_total/total_postings:.2f} bits/posting)")
    print(f"  tf>1 bitmask       : {mask_bit_total//8:>12,} B  ({mask_bit_total/8/pf*100:.1f}%)  ({mask_bit_total/total_postings:.2f} bits/posting)")
    print(f"  tf exceptions      : {tf_exc_bit_total//8:>12,} B  ({tf_exc_bit_total/8/pf*100:.1f}%)")
    accounted = firstdoc_bytes + 2*n_blocks + (gap_bit_total+mask_bit_total+tf_exc_bit_total+7)//8
    print(f"  (sum ~{accounted:,} vs file {pf:,}; diff = per-block byte-align padding)")

    print(f"\n  all-tf=1 blocks    : {all_tf1_blocks:,} / {n_blocks:,}  ({all_tf1_blocks/n_blocks*100:.1f}%)"
          f"  -> their {all_tf1_blocks*0:,}?  mask bits wasted:"
          f" {sum(min(BLOCK,1) for _ in range(0))}")
    # mask bits in all-tf1 blocks:
    # approximate: those blocks still wrote n mask bits each
    print(f"  zero-tf_bits blocks: {zero_exc_blocks:,}  ({zero_exc_blocks/n_blocks*100:.1f}%)")

    print("\n-- gap width histogram (bits) --")
    for w in sorted(gap_w_hist):
        print(f"   {w:2d} bits: {gap_w_hist[w]:>8,} blocks")
    print("-- tf width histogram (bits) --")
    for w in sorted(tf_w_hist):
        print(f"   {w:2d} bits: {tf_w_hist[w]:>8,} blocks")

    print("\n-- tf value histogram (capped @20) --")
    tt = sum(tf_hist.values())
    for v in sorted(tf_hist):
        print(f"   tf={v:2d}: {tf_hist[v]:>10,}  ({tf_hist[v]/tt*100:5.2f}%)")
    print(f"   tf-stream Shannon entropy  = {entropy_bits(tf_hist, tt):.4f} bits/posting"
          f"  -> lower bound {entropy_bits(tf_hist, tt)*total_postings/8/1e6:.2f} MB")
    gtot = sum(gap_hist.values())
    print(f"   gap Shannon entropy (intra, capped) = {entropy_bits(gap_hist, gtot):.4f} bits/gap")

    print("\n-- df histogram --")
    dfb = collections.Counter()
    for df in dfs:
        dfb[0 if df == 1 else (1 if df <= 4 else (2 if df <= 16 else (3 if df <= 64 else (4 if df <= 256 else (5 if df <= 1024 else 6)))))] += 1
    labels = ["df=1", "df 2-4", "df 5-16", "df 17-64", "df 65-256", "df 257-1024", "df >1024"]
    for i, lab in enumerate(labels):
        print(f"   {lab:12s}: {dfb[i]:>8,} terms")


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
