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
_(pending)_

## PHASE 3 — 1-bit repeat mask instead of 2-bit tf
_(pending)_

## PHASE 4 — final lead-bonus scoring fully in C++
_(pending)_

## PHASE 5 — hot-path layout audit (only if p95 still > 3.7 ms)
_(pending)_

## PHASE 6 — lead-section compression Pareto
_(pending)_

## PHASE 7 — canonical systems benchmark + score economics
_(pending)_
