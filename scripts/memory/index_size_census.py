#!/usr/bin/env python
"""FINAL_MEMORY_REDUCTION_PASS Checkpoint A — byte census of the persisted
index. Parses meta/doclen/docids/terms.bin from their documented v4 layout
and attributes the rest (postings.bin) as a single section. The postings
sub-breakdown (block headers vs first-doc varints vs bit payload) was
measured once via a temporary SPIDX_CENSUS build of index.cpp::save() and
recorded in MEMORY_REDUCTION_LOG.md §B; it is not reproduced here because
that instrumentation is not kept in the shipped C++.

Usage:
  python -m scripts.memory.index_size_census \
      --index-dir runs/generalization/trec_covid_index --out runs/memory/census_trec.json
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import struct
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))


def _rv(buf, pos):
    """read one varint (LEB128, 7 payload bits/byte); return (value, newpos)."""
    v = 0
    shift = 0
    while True:
        b = buf[pos]
        pos += 1
        v |= (b & 0x7F) << shift
        if not (b & 0x80):
            return v, pos
        shift += 7


def parse_meta(b):
    # magic(8) + N(u32) + vocab(u32) + total_tokens(u64) + avgdl(f64) + 6*u8
    N, vocab = struct.unpack_from("<II", b, 8)
    total_tokens = struct.unpack_from("<Q", b, 16)[0]
    avgdl = struct.unpack_from("<d", b, 24)[0]
    return {"bytes": len(b), "N": N, "vocab": vocab, "total_tokens": total_tokens, "avgdl": avgdl}


def parse_doclen(b):
    # append_packed_u32: varint(count) then blocks of 128: u8 width + width bits/val
    pos = 0
    count, pos = _rv(b, pos)
    vals = []
    while len(vals) < count:
        w = b[pos]
        pos += 1
        take = min(128, count - len(vals))
        need_bits = w * take
        need_bytes = (need_bits + 7) // 8
        chunk = int.from_bytes(b[pos:pos + need_bytes], "little")
        pos += need_bytes
        for i in range(take):
            vals.append((chunk >> (w * i)) & ((1 << w) - 1) if w else 0)
    return {"bytes": len(b), "count": count, "max": max(vals) if vals else 0,
            "mean": sum(vals) / len(vals) if vals else 0,
            "header_bytes": len(vals) // 128 + 1 + len(str(count))}


def parse_docids(b):
    pos = 0
    N, pos = _rv(b, pos)
    mode = b[pos]
    pos += 1
    info = {"bytes": len(b), "N": N, "mode": mode}
    if mode == 0:
        tot = 0
        for _ in range(N):
            ln, pos = _rv(b, pos)
            pos += ln
            tot += ln
        info["string_bytes"] = tot
        info["len_varint_bytes"] = len(b) - tot - pos_of_first(b)
    elif mode == 1:
        L, pos = _rv(b, pos)
        info["fixed_len"] = L
        info["string_bytes"] = L * N
        info["header_bytes"] = len(b) - L * N
    else:  # mode 2: base-|A| bit-packed
        L, pos = _rv(b, pos)
        A = b[pos]
        pos += 1
        alpha = b[pos:pos + A]
        pos += A
        bits_per_id = (int(A) ** L - 1).bit_length()
        info["fixed_len"] = L
        info["alphabet_size"] = A
        info["bits_per_id"] = bits_per_id
        info["packed_code_bytes"] = (bits_per_id * N + 7) // 8
        info["header_bytes"] = len(b) - info["packed_code_bytes"]
    return info


def pos_of_first(b):
    pos = 0
    _, pos = _rv(b, pos)
    return pos + 1


def parse_terms(b, vocab):
    # blocks of 16: term 0 full (varint len + bytes); rest varint(prefix)+
    # varint(suffixlen)+suffix bytes. Then vocab varint df.
    pos = 0
    string_bytes = 0
    len_varint_bytes = 0
    dfs = []
    prev = b""
    for i in range(vocab):
        if i % 16 == 0:
            p0 = pos
            ln, pos = _rv(b, pos)
            len_varint_bytes += pos - p0
            t = b[pos:pos + ln]
            pos += ln
            string_bytes += ln
        else:
            p0 = pos
            pfx, pos = _rv(b, pos)
            sfl, pos = _rv(b, pos)
            len_varint_bytes += pos - p0
            t = prev[:pfx] + b[pos:pos + sfl]
            pos += sfl
            string_bytes += sfl
        prev = t
    df_start = pos
    for _ in range(vocab):
        d, pos = _rv(b, pos)
        dfs.append(d)
    return {"bytes": len(b), "vocab": vocab, "term_suffix_bytes": string_bytes,
            "term_len_varint_bytes": len_varint_bytes, "df_varint_bytes": len(b) - df_start,
            "max_df": max(dfs), "dfs": dfs}


def df_histogram(dfs):
    buckets = [(1, 1), (2, 2), (3, 3), (4, 7), (8, 15), (16, 31), (32, 127), (128, 1 << 30)]
    rows = []
    for lo, hi in buckets:
        terms = [d for d in dfs if lo <= d <= hi]
        npost = sum(terms)
        rows.append({"bucket": f"{lo}" if lo == hi else f"{lo}-{hi if hi < (1 << 30) else '+'}",
                     "terms": len(terms), "postings": npost})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="data/full/corpus.jsonl")
    ap.add_argument("--index-dir", default=None, help="reuse an existing SPIDX_CENSUS index")
    ap.add_argument("--out", type=Path, default=Path("runs/memory/census.json"))
    args = ap.parse_args()

    if args.index_dir:
        idx = args.index_dir
    else:
        from submission.indexer import InvertedIndex
        idx = tempfile.mkdtemp(prefix="census_idx_")
        ii = InvertedIndex()
        ii.build_from_path(args.corpus, remove_stopwords=True, stem=True)
        ii.save(idx)

    meta = parse_meta(open(os.path.join(idx, "meta.bin"), "rb").read())
    doclen = parse_doclen(open(os.path.join(idx, "doclen.bin"), "rb").read())
    docids = parse_docids(open(os.path.join(idx, "docids.bin"), "rb").read())
    terms = parse_terms(open(os.path.join(idx, "terms.bin"), "rb").read(), meta["vocab"])
    postings_bytes = os.path.getsize(os.path.join(idx, "postings.bin"))
    postings = {"file_bytes": postings_bytes}

    total = sum(os.path.getsize(os.path.join(idx, f)) for f in os.listdir(idx)
                if f.endswith(".bin"))
    hist = df_histogram(terms["dfs"])

    sections = {
        "meta.bin header": meta["bytes"],
        "lexicon term strings (suffix bytes)": terms["term_suffix_bytes"],
        "lexicon length varints": terms["term_len_varint_bytes"],
        "lexicon df varints": terms["df_varint_bytes"],
        "postings.bin (v4 block codec)": postings_bytes,
        "doc lengths (packed u32)": doclen["bytes"],
        "external doc IDs": docids["bytes"],
    }
    accounted = sum(sections.values())
    sections["(unaccounted / rounding)"] = total - accounted

    out = {
        "index_dir": str(idx), "total_bin_bytes": total,
        "meta": meta, "doclen": doclen, "docids": docids,
        "terms": {k: v for k, v in terms.items() if k != "dfs"},
        "postings": {**postings, "file_bytes": postings_bytes},
        "sections": sections,
        "df_histogram": hist,
        "widths": {
            "N": meta["N"], "vocab": meta["vocab"],
            "max_doc_len": doclen["max"], "mean_doc_len": round(doclen["mean"], 1),
            "max_df": terms["max_df"], "total_tokens": meta["total_tokens"],
            "N_bits": meta["N"].bit_length(), "max_df_bits": terms["max_df"].bit_length(),
            "max_dl_bits": doclen["max"].bit_length(),
            "fits_u16_dl": doclen["max"] <= 0xFFFF,
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n")

    print(f"total .bin bytes: {total:,}\n")
    print(f"{'section':44s} {'bytes':>12s}  {'% total':>8s}")
    for k, v in sorted(sections.items(), key=lambda x: -x[1]):
        print(f"{k:44s} {v:12,}  {v / total * 100:7.2f}%")
    print(f"\n{'df bucket':10s} {'#terms':>9s} {'#postings':>12s}  {'bytes/list':>11s} {'bytes/posting':>13s}")
    # attribute postings bytes proportionally to postings-per-bucket (approx)
    tot_post = sum(r["postings"] for r in hist)
    for r in hist:
        share = postings_bytes * r["postings"] / tot_post if tot_post else 0
        bpl = share / r["terms"] if r["terms"] else 0
        bpp = share / r["postings"] if r["postings"] else 0
        print(f"{r['bucket']:10s} {r['terms']:9,} {r['postings']:12,}  {bpl:11.1f} {bpp:13.2f}")
    print(f"\nwidths: {json.dumps(out['widths'])}")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
