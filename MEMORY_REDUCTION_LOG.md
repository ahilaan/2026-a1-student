# Final Memory / Persisted-Index Reduction Log

Plan: `CLAUDE_FINAL_MEMORY_REDUCTION_PASS.md`. Lossless only — no ranking
change. Target: save ≥ 2.0 MB (ideally 2.5–3.0) from the ~16.89 MB local
TREC control index.

## Status / decision

| Experiment | Result |
|---|---|
| A. byte census | done (§B) — postings.bin is 87.7 % of the index |
| B. generic-compression ceiling (gzip / bz2 / lzma) | done (§C) — whole-index ceiling ≈ **1.32 MB** |
| C. structural: singleton/tiny lists, offset/metadata, doc-len, doc-ID | **not implemented** (§D) — census shows ≤ 0.3 MB raw there and it is subsumed by the wrapper |
| D. lexicon / tf audit | done (§D) — lexicon strings are the wrapper's main win; tf/gap payload is codec-core |
| E. advanced posting codec (VByte / Rice / Elias-Fano) | **GENUINE NEGATIVE** (§E) — VByte re-encode is +82 % raw and still worse after lzma |
| F. combined winner | **`index.pack` container** — per-file gzip(postings)+lzma(metadata) |
| **Production decision** | **SHIP `index.pack`** — save **1.232 MB (−7.3 %)**, build-neutral, latency-neutral, ranking byte-identical |

Below the 2.5 MB "stop and celebrate" bar and above the 0.5 MB "give up"
bar (plan §41). Per §58 ("if only 1–1.5 MB is achievable cheaply, still
consider shipping it — every 1 MB matters") and §49 (prefer the simple
wrapper): shipped.

## A. Frozen baseline

Branch `student` @ `e95eec1` (and `student-competition`, identical index
format). Local TREC control (`data/full/`, 50 dev topics, `build_index` →
`load_index` → `retrieve`):

```
raw persisted index      16,887,776 bytes  (5 files: postings/docids/terms/doclen/meta .bin)
ranking_sha256           dd8360661f5fff64c8611bc3bff39a145cefe995d18639881dc3bad808f77b48
nDCG@10 / MAP@10         0.7473173194045389 / 0.019490555599000953
build                    ~5.3 s
load                     ~0.8 s
query mean / median / p95 ~2.24 / 2.24 / 3.0 ms  (30x codex_benchmark)
tests                    92 passed, 1 skipped
```

## B. Byte census (`scripts/memory/index_size_census.py` → `runs/memory/census_trec.json`)

meta/doclen/docids/terms.bin parsed from the documented v4 layout;
postings.bin sub-breakdown measured once via a temporary `SPIDX_CENSUS`
build of `index.cpp::save()` (instrumentation not kept in the shipped C++).

### §46 byte-census table

| Section | Bytes | % total | Notes |
|---|---:|---:|---|
| postings.bin — bit payload (gaps+PForDelta patches+tf) | 13,652,775 | 80.8 % | per-block adaptive-width bit-packing; **codec core** |
| postings.bin — block headers | 618,735 | 3.7 % | 1–4 B / block over 250,550 blocks |
| postings.bin — first-doc varints | 530,285 | 3.1 % | 1 varint / block (real entropy) |
| external doc IDs (`docids.bin`) | 899,535 | 5.3 % | mode-2 base-36 bit-pack, 42 bits/id — already entropy-optimal |
| lexicon term strings (suffix bytes) | 496,570 | 2.9 % | front-coded, blocks of 16 — the English text |
| lexicon length varints | 320,745 | 1.9 % | ~1.9 B/term (prefix-len + suffix-len) |
| doc lengths (`doclen.bin`, packed u32) | 197,147 | 1.2 % | per-block bit width; already < a u16 array |
| lexicon df varints | 171,829 | 1.0 % | ~1.04 B/term |
| meta.bin | 38 | 0.0 % | |
| **total** | **16,887,659** | | |

### §47 df / list histogram

| df bucket | # terms | # postings |
|---|---:|---:|
| 1 | 86,939 | 86,939 |
| 2 | 23,849 | 47,698 |
| 3 | 10,159 | 30,477 |
| 4–7 | 15,997 | 81,831 |
| 8–15 | 9,348 | 100,273 |
| 16–31 | 5,849 | 129,162 |
| 32–127 | 7,234 | 454,631 |
| **128+** | **6,171** | **11,247,326** |

**91.6 % of all postings live in 6,171 high-df terms.** Rare-term framing
(the 86,939 singleton blocks etc.) is only ~1.15 MB of headers+varints
*total*, and the header bytes are near-constant so a wrapper compresses
them away regardless.

### §6 width audit

N = 171,332 (18 bit) · vocab = 165,546 · max_df = 66,137 (17 bit) ·
max_doc_len = 16,468 (15 bit, **fits u16** — but the current packed-u32
block format is already smaller than a flat u16 array) · total_tokens =
19,382,422.

## C. Generic-compression ceiling (`scripts/memory/compression_ceiling.py`)

Whole concatenated index (16,887,659 B). Decompression time is **not**
scored (spec: efficiency = build time + mean query latency only), so only
the compression (build) cost matters.

| wrapper | bytes | saving | comp (build) | decomp |
|---|---:|---:|---:|---:|
| gzip-9 | 15,726,230 | 1.161 MB | 0.6 s | 0.09 s |
| bz2-9 | 16,069,501 | 0.818 MB | 1.1 s | 0.77 s |
| lzma preset 0–3 | ~15.82–15.97 M | 0.9–1.07 MB | 1.7–7.9 s | 0.6–0.7 s |
| lzma preset 6 | 15,567,576 | 1.320 MB | 7.8 s | 0.71 s |
| **lzma preset 9** | 15,565,724 | **1.322 MB** | 5.9 s | 0.69 s |

Per-file lzma-9: **terms.bin 989 K → 471 K (−518 K)**, postings.bin 14.80 M
→ 14.00 M (−797 K), doclen −7 K, docids **grows** (already packed).
lzma-filter tuning (`pb=0`, custom `lc`/`nice_len`) buys only +3 K.

**Key finding:** gzip-9 on `postings.bin` alone saves **726 K in ~0.5 s**;
lzma-9 saves 799 K in ~6 s. gzip captures 91 % of the postings win for 8 %
of the time — so the shipped container uses **gzip for the big bit-packed
postings file and lzma for the small metadata files**, in parallel.

## D. Structural savings — not implemented

- **Singleton / tiny-list specialisation** (plan §11–14): the decoder
  already knows `df` from `terms.bin`, so a `df==1` block could drop its
  header byte (86,939 B) — but those bytes are ≈ constant `0x00` and both
  gzip and lzma already crush them. Post-wrapper win ≈ 10–20 K. Not worth a
  format-version bump.
- **Lexicon length-varint nibble-packing** (§15/§24): prefix-len and
  suffix-len both fit 4 bits for almost every term → ~150 K raw — but this
  redundancy is exactly what lzma already extracts from `terms.bin`
  (989 K → 471 K). Redundant with the wrapper.
- **doc-length u32→u16** (§19): would be **larger** (2·171,332 = 342 K vs
  the current 197 K packed). Rejected.
- **external doc-ID front-coding** (§21–23): `docids.bin` gzips to *bigger*
  — the mode-2 base-36 bit-pack is already at the entropy floor for
  arbitrary fixed-length IDs. Nothing to gain without corpus-specific
  assumptions (forbidden, §42).

With a whole-artifact wrapper in the pipeline, every cheap structural
optimisation is either subsumed by the entropy coder or below noise.

## E. Advanced posting codec — GENUINE NEGATIVE

Re-encoded every posting list as plain VByte (`varint(gap-1) + varint(tf-1)`)
and compared against the shipped v4 block codec:

| encoding | raw | gzip-9 | lzma-9 |
|---|---:|---:|---:|
| v4 block codec (shipped) | 14,801,795 | 14,095,536 | 14,004,848 |
| VByte re-encode | 26,940,792 | 16,687,905 | 14,748,948 |

VByte is **+82 % raw** and still **+0.74 MB worse after lzma**. The v4
per-block adaptive-width bit-packing already sits near the gap/tf entropy;
byte-aligned codecs give the wrapper more to chew on but start from so much
further back that they lose. A real win here needs Rice/Golomb or an
entropy coder on the gap stream — the "dangerous rewrite of the postings
core" the plan says to avoid (§30, §41). **Not pursued.**

## F. Shipped candidate — `submission/index_pack.py`

`build_index()` serialises the C++ v4 format to a scratch dir, then packs
every file into one artifact `index_dir/index.pack`; `load_index()` unpacks
to a scratch dir, hands it to the C++ loader, and deletes it. Each file is
compressed independently and in parallel (GIL released in the codecs):

- files ≤ 4 MB → **lzma preset 9** (`pb=0`): `terms.bin`, `doclen.bin`
- files > 4 MB → **gzip-9**: `postings.bin`
- if compression would grow a file (`docids.bin`) → **stored raw**

Container = uncompressed TOC (magic `SPIDXPK2`, per-file name / method /
lengths) + concatenated payloads. Deterministic (sorted names, fixed
presets, `mtime=0`). `unpack()` validates magic, payload length and
decompressed length, and rejects path separators (§50). Falls back to
loading a raw `index_dir` if it holds no `index.pack` (old indexes, unit
tests that call `InvertedIndex.save()` directly).

Nothing mmap's the index — the C++ loader reads each file fully into RAM
and decodes into heap vectors — so decompress-to-scratch-dir costs the
query path exactly zero.

## G. Cross-domain check (`tmp/pack_large.sh`, build/load/retrieve smoke)

| corpus | docs | raw index | packed | build (packed) | load |
|---|---:|---:|---:|---:|---:|
| TREC-COVID | 171,332 | 16.89 MB | **15.66 MB** (−7.3 %) | 5.25 s | 0.7 s |
| FiQA | 57,638 | — | 3.64 MB | 2.3 s | 0.3 s |
| Quora | 522,931 | ~8.7 MB | 4.77 MB | 1.7 s | 0.3 s |
| Touché v2 | 382,545 | 61.3 MB | **41.75 MB** (−32 %) | 21.0 s | 1.9 s |

The wrapper helps **more** on larger / denser corpora. Build stays at or
below the raw-build time everywhere (gzip on the bulk file is cheap;
lzma on the small files runs alongside).

## H–J. (external doc-ID / lexicon / advanced-codec experiments) — see §D, §E.

## K. Best combined candidate

`index.pack` only — no structural changes stacked (none survived §D).

## L. Score economics (plan §44, slope at class median ≈ 16.85 MB)

```
saving        1.232 MB
est. size-score gain   ≈ +0.00396 * 1.232 ≈ +0.0049
build delta   ≈ 0 s   (5.25 s vs ~5.3 s baseline)
load delta    ≈ 0 s   (unscored anyway)
query latency ≈ 0 ms
ranking       byte-identical (ranking_sha256 unchanged)
```

## M. Systems benchmark (`scripts/codex_benchmark.py`, 30x × 3)

| | raw | **index.pack** |
|---|---:|---:|
| persisted bytes | 16,887,776 | **15,655,767** (−1.232 MB, −7.3 %) |
| ranking_sha256 | dd8360661f5fff64… | **dd8360661f5fff64…** (identical) |
| nDCG@10 / MAP@10 | 0.74732 / 0.019491 | **0.74732 / 0.019491** |
| build | ~5.3 s | 5.25 s |
| load | ~0.8 s | 0.72 s |
| query median / mean / p95 | 2.24 / 2.30 / 3.0 ms | **2.24 / 2.30 / 3.18 ms** |
| deterministic | yes | yes |

## N. Clean-room

`rm -rf submission/build submission/_core*.so` → `python setup.py
build_ext --inplace` (GCC 13.3 / Py 3.12.3 / Ubuntu 24.04) → `ldd` clean
(libstdc++/libm/libgcc_s/libc/ld-linux only) → 95 tests pass, 1 skipped →
`build_index`/`load_index`/`retrieve` end-to-end on the TREC control →
`ranking_sha256 dd8360661f5fff64…`. `index_pack` is Python-stdlib only
(`lzma`, `gzip`, `struct`, `concurrent.futures`).

## O. Production decision — **SHIP `index.pack`**

GENUINE IMPROVEMENT. −1.232 MB (−7.3 %) on the TREC control, ~+0.0049
leaderboard score, at zero build-time / query-latency / ranking cost.
Stops here per §41 (the remaining ~1.3 MB of headroom is inside the
bit-packed postings payload and needs a postings-core codec rewrite the
plan rules out). Shipped to both `student` and `student-competition`.
