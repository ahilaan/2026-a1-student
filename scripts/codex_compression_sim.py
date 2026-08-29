#!/usr/bin/env python
"""
scripts/codex_compression_sim.py — post-audit endgame Workstream D.

Offline headroom analysis for the v5 postings codec. Reconstructs every
term's doc-id list from a saved postings.bin + terms.bin, then estimates
what alternative codecs would cost WITHOUT changing the on-disk format:

  * doc-id gaps:  current PForDelta vs Elias-Fano vs best-of, at block
                  sizes 128 / 256 / 512 and df-adaptive
  * tf flags:     current per-block mask/sparse choice vs binary entropy
  * tf values:    current fixed-width (tf-2) vs the (tf-2) distribution's
                  entropy (a Golomb/gamma code's floor)

Conclusion (full dev corpus, see CODEX_AUDIT_LOG.md section K): the v5
codec is within ~3% of the Elias-Fano floor on doc ids and ~6% of binary
entropy on tf flags; the only material remaining headroom (~0.6 MB) is a
variable-length tf-value code, and even taking everything lands at
~15.9 MB, short of the 15-15.5 MB target and at real decode-complexity
cost. Not shipped.

    python scripts/codex_compression_sim.py --index-dir runs/codex_audit/d_idx
"""
import argparse
import collections
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

BLK = 128
TERM_BLK = 16


def _rv(buf, p):
    v = s = 0
    while True:
        b = buf[p]
        p += 1
        v |= (b & 0x7F) << s
        if not b & 0x80:
            return v, p
        s += 7


class _BR:
    __slots__ = ("buf", "pos", "acc", "nb")

    def __init__(self, buf, pos):
        self.buf, self.pos, self.acc, self.nb = buf, pos, 0, 0

    def get(self, w):
        if w == 0:
            return 0
        while self.nb < w:
            self.acc |= self.buf[self.pos] << self.nb
            self.pos += 1
            self.nb += 8
        v = self.acc & ((1 << w) - 1)
        self.acc >>= w
        self.nb -= w
        return v


def _vlen(x):
    n = 1
    while x >= 0x80:
        n += 1
        x >>= 7
    return n


def load_index(index_dir):
    tb = open(os.path.join(index_dir, "terms.bin"), "rb").read()
    pf = open(os.path.join(index_dir, "postings.bin"), "rb").read()
    meta = open(os.path.join(index_dir, "meta.bin"), "rb").read()
    # meta.bin: magic(8) + num_docs(u32) + vocab(u32) + ...
    vocab = int.from_bytes(meta[12:16], "little")
    p = 0
    prev = b""
    for i in range(vocab):
        if i % TERM_BLK == 0:
            ln, p = _rv(tb, p)
            prev = tb[p:p + ln]
            p += ln
        else:
            pfx, p = _rv(tb, p)
            sfl, p = _rv(tb, p)
            prev = prev[:pfx] + tb[p:p + sfl]
            p += sfl
    dfs = []
    for _ in range(vocab):
        df, p = _rv(tb, p)
        dfs.append(df)

    pos = 0
    term_docs, tf_hist = [], collections.Counter()
    mask_bits = sparse_pos_bits = excval_bits = tfwidth_bytes = 0
    for df in dfs:
        docs_all, prev_doc, base = [], 0, 0
        while base < df:
            n = min(BLK, df - base)
            fdc, pos = _rv(pf, pos)
            first_doc = fdc if base == 0 else prev_doc + fdc
            hdr = pf[pos]
            pos += 1
            gap_bits = hdr & 0x3F
            has_exc = bool(hdr & 0x40)
            patched = bool(hdr & 0x80)
            tf_bits = 0
            tf_sparse = False
            if has_exc:
                tbh = pf[pos]
                pos += 1
                tfwidth_bytes += 1
                tf_bits = tbh & 0x3F
                tf_sparse = bool(tbh & 0x40)
            pfor_exc = pfor_hw = 0
            if patched:
                pfor_exc, pfor_hw = pf[pos], pf[pos + 1]
                pos += 2
            tf_exc_count = 0
            if tf_sparse:
                tf_exc_count = pf[pos]
                pos += 1
            br = _BR(pf, pos)
            g = [br.get(gap_bits) for _ in range(max(0, n - 1))]
            if patched:
                for _ in range(pfor_exc):
                    pp = br.get(7)
                    g[pp] |= br.get(pfor_hw) << gap_bits
            docs = [first_doc]
            for j in range(1, n):
                docs.append(docs[-1] + 1 + g[j - 1])
            if has_exc and tf_sparse:
                sparse_pos_bits += tf_exc_count * 7
                excval_bits += tf_exc_count * tf_bits
                for _ in range(tf_exc_count):
                    br.get(7)
                    tf_hist[2 + br.get(tf_bits)] += 1
                tf_hist[1] += n - tf_exc_count
            elif has_exc:
                mask_bits += n
                isx = [br.get(1) for _ in range(n)]
                for j in range(n):
                    if isx[j]:
                        tf_hist[2 + br.get(tf_bits)] += 1
                    else:
                        tf_hist[1] += 1
                excval_bits += sum(isx) * tf_bits
            else:
                tf_hist[1] += n
            pos = br.pos
            docs_all.extend(docs)
            prev_doc = docs[-1]
            base += n
        term_docs.append(docs_all)
    assert pos == len(pf), (pos, len(pf))
    return term_docs, tf_hist, dict(mask_bits=mask_bits, sparse_pos_bits=sparse_pos_bits,
                                    excval_bits=excval_bits, tfwidth_bytes=tfwidth_bytes,
                                    postings_bytes=len(pf))


def _bw(x):
    return x.bit_length()


def cost_pfor(docs, blk):
    total = 0
    for b in range(0, len(docs), blk):
        d = docs[b:b + blk]
        n = len(d)
        code = d[0] if b == 0 else d[0] - docs[b - 1]
        total += _vlen(code) + 1
        gaps = [d[i] - d[i - 1] - 1 for i in range(1, n)]
        if not gaps:
            continue
        fw = _bw(max(gaps))
        srt = sorted(gaps, reverse=True)
        best = fw * (n - 1)
        for w2 in range(fw):
            ne = sum(1 for x in srt if x >= (1 << w2))
            if ne == 0:
                best = w2 * (n - 1)
                break
            hw = _bw(srt[0] >> w2)
            c = w2 * (n - 1) + ne * (7 + hw) + 16
            if c < best:
                best = c
        total += (best + 7) // 8
    return total


def cost_ef(docs, blk):
    total = 0
    for b in range(0, len(docs), blk):
        d = docs[b:b + blk]
        n = len(d)
        code = d[0] if b == 0 else d[0] - docs[b - 1]
        total += _vlen(code) + 1
        if n <= 1:
            continue
        span = d[-1] - d[0]
        m = n - 1
        low_w = int(math.floor(math.log2(span / m))) if span >= m else 0
        low_w = max(0, low_w)
        ef_bits = m * low_w + m + (span >> low_w) + 1
        total += (ef_bits + 7) // 8
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index-dir", default="runs/codex_audit/d_idx")
    args = ap.parse_args()

    term_docs, tf_hist, extra = load_index(args.index_dir)
    npost = sum(len(t) for t in term_docs)
    print(f"terms={len(term_docs):,}  postings={npost:,}  postings.bin={extra['postings_bytes']:,} B")

    schemes = {
        "PFor blk128 (current)": lambda t: cost_pfor(t, 128),
        "PFor blk256": lambda t: cost_pfor(t, 256),
        "PFor blk512": lambda t: cost_pfor(t, 512),
        "Elias-Fano blk128": lambda t: cost_ef(t, 128),
        "Elias-Fano blk256": lambda t: cost_ef(t, 256),
        "best-of(PFor,EF) blk128": lambda t: min(cost_pfor(t, 128), cost_ef(t, 128)),
        "best-of + adaptive blk": lambda t: min(
            cost_pfor(t, 512 if len(t) > 4096 else 256 if len(t) > 512 else 128),
            cost_ef(t, 512 if len(t) > 4096 else 256 if len(t) > 512 else 128)),
    }
    base = None
    print("\ndoc-id coding (firstdoc varint + 1 header byte + gaps):")
    for name, fn in schemes.items():
        tot = sum(fn(t) for t in term_docs)
        if base is None:
            base = tot
        print(f"  {name:26s} {tot:>12,} B  ({tot/1e6:.3f} MB)  {(tot-base)/1e6:+.3f} MB")

    n = sum(tf_hist.values())
    p1 = tf_hist[1] / n
    Hf = -(p1 * math.log2(p1) + (1 - p1) * math.log2(1 - p1))
    cur_flag = (extra["mask_bits"] + extra["sparse_pos_bits"]) / 8
    print(f"\ntf flags: current {cur_flag/1e6:.3f} MB   binary-entropy floor {Hf*n/8/1e6:.3f} MB"
          f"   headroom {(cur_flag - Hf*n/8)/1e6:.3f} MB")

    ge = tf_hist.copy()
    del ge[1]
    tot_ge = sum(ge.values())
    Hv = -sum((c / tot_ge) * math.log2(c / tot_ge) for c in ge.values())
    print(f"tf values: current {extra['excval_bits']/8/1e6:.3f} MB   (tf-2) entropy floor "
          f"{Hv*tot_ge/8/1e6:.3f} MB   headroom {(extra['excval_bits']/8 - Hv*tot_ge/8)/1e6:.3f} MB")
    print(f"tf-width bytes: {extra['tfwidth_bytes']/1e6:.3f} MB")


if __name__ == "__main__":
    main()
