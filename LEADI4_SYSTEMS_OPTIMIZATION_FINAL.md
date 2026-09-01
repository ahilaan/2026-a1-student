# LEADI4 — systems-only optimization pass

**Goal:** same LEADI4 rankings, lower build time, lower query latency,
smaller index. **Non-negotiable:** `ranking_sha256 =
9cf557b79b793fef679bca264699130fcc0c021e77efffd9a3ac995d626ef2ad`, all 9
collection metrics identical, deterministic, clean-room, all tests. No
quality / semantics / parameter changes.

Branch: `student-aditya-recon-sys` (from tag `leadi4-frozen` = `ff6b4b7`).

---

## PHASE 0 — frozen LEADI4 baseline (MEASURED, `ff6b4b7`)

Local TREC-COVID control, `.venv-wsl`, 4-core WSL.

```
ranking_sha256   9cf557b79b793fef679bca264699130fcc0c021e77efffd9a3ac995d626ef2ad  (deterministic)
nDCG@10 0.743098   MAP@10 0.019685
index.pack       16,492,122 B  (+5.34% vs B0 15,655,767)
lead.bin         1,817,835 B raw   (~835,844 B compressed-in-pack)
load             2.535 s
query ms         mean 3.109  median 3.013  p95 4.120  p99 4.848
build (5x)       min 12.1  median 12.6  max 13.9 s
peak build RSS   1089 MB
```

### Build-time phase breakdown (mirrors `retrieve.build_index`)

| phase | s | note |
|---|---:|---|
| `build_from_path` (C++ index) | 4.18 | read+split 0.77, workers 2.91, merge 0.35, finalize 0.14 |
| `ensure_term_ids` | 0.18 | needed by the lead encode |
| `ensure_forward_index` | 0.20 | needed by the lead encode |
| **`capture_lead_tokens`** (C++, re-streams corpus) | **1.98** | ← Phase 1 target |
| **`lead_sets`** (Python: dedup + top-8 IDF + tf) | **2.15** | ← Phase 2 target |
| **`encode` LEADI4** (Python: fwd-rank + 2-bit tf) | **2.13** | ← Phase 2 target |
| `idx.save` (C++ v4 serialise) | 0.69 | B0 also pays this |
| `index_pack.pack` (LZMA/gzip) | 1.24 | ~1.1 without lead.bin |
| **TOTAL** | **12.74** | |

**Lead overhead ≈ 6.6 s of build** (capture 1.98 + lead_sets 2.15 +
encode 2.13 + term_ids/fwd 0.38) and **~+0.4 ms query p95** (LEADI3 p95
3.7 → LEADI4 4.12) from the `_lead_bonus` Python `_LEAD_TF` dict-of-dicts
lookup + `g()` call per candidate.

### B0 / LEADI3 references

```
B0      build ~5.5 s   q p95 ~3.3 ms   index 15,655,767   hash b68f81b3
LEADI3  build ~10.8 s  q p95 ~3.7 ms   index 16,397,770 (+4.74%)   hash 9a9e872a
```

Targets: build ≤ 8 s (stretch 6–7), query median ≤ 2.9 ms / p95 ≤ 3.7 ms,
index smaller.

---

## PHASE 1+2 — fuse lead capture into the C++ build + port selection/encode to C++

**Phase 1.** `build()` / `build_from_path()` take `capture_lead_window`;
`build_shard` captures each doc's first-`window` analysed lead tokens (of
its first 512 codepoints, `truncate_codepoints` == Python `str[:512]`)
**from the same analysis pass** — no corpus re-stream, no JSON re-parse.
The standalone `capture_lead_tokens()` (re-stream) stays as the parity
oracle only.

**Phase 2.** `InvertedIndex::build_lead_blob(window, top_k, tf_bits)` ports
the whole `lead_index.lead_sets()` + `encode()` to C++:

| step | rule (exactly the Python codec) |
|---|---|
| **document ordering** | internal id 0..N-1 = corpus order (shard concat) |
| **dedup** | first occurrence of each token string in `toks[:window]` |
| **resolve** | `term_to_id_` lookup; drop OOV (== `[i for i in map(tid,seen) if i>=0]`) |
| **primary sort** | IDF descending (`term_idf_`, the BM25-smoothed value) |
| **tie-break** | `std::stable_sort` → equal IDF keeps first-occurrence order (== Python `sorted(key=idf, reverse=True)`) |
| **top-k** | keep the first 8 after the sort |
| **tf** | occurrences of each selected id in `toks[:window]` (≥1) |
| **term ordering on disk** | forward-rank ascending (`std::lower_bound` on the CSR row), escape `F + term_id` for a 512-cap-truncated token not in the forward list |

Python codec kept as the oracle. **VERIFIED byte-identical** blob (C++ vs
Python) on trec-covid, touche-v2 (49-doc 512-cap edge), fiqa, scifact,
for LEADI3 / LEADI4 / LEADI5.

Result: **ranking hash `9cf557b7` unchanged**, nDCG/MAP/index bytes
identical, 95 tests pass. **build 12.6 s → 9.1 s** (capture fuse −1.2 s;
`lead_sets`+`encode` 4.3 s of Python → `build_lead_blob` ~1.6 s of C++).

## PHASE 3 — LEADI5: 1 repeat-bit per lead term (was 2-bit tf)

The `repeat_sqrt2` scorer is `g(tf) = 1 if tf<2 else √2` — only the
repeat/not-repeat bit is used, and the frozen `_lead_bonus` already only
reads it. So the 2-bit `min(tf,3)` code (LEADI4) → **1 bit** "repeats in
the window" (LEADI5): `ceil(k/8)` bytes/doc after the rank block, not
`ceil(k/4)`.

Ranking-preserving by construction: `_LEAD_TF` becomes `{ext: {tid: 2}}`
for the repeat ids, `g_rep = g(2) = √2`, and `(v*g_rep if repeat else v)`
is bit-identical to the frozen `v * g(tf_or_1)` (`v*1.0 == v` exactly).

_(size / hash pending)_

## PHASE 4 — final lead-bonus scoring fully in C++
_(pending)_

## PHASE 5 — hot-path layout audit (only if p95 still > 3.7 ms)
_(pending)_

## PHASE 6 — lead-section compression Pareto
_(pending)_

## PHASE 7 — canonical systems benchmark + score economics
_(pending)_
