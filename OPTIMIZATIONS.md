# Shipped optimizations

Everything in `submission/retrieve.py`'s default path, vs the frozen
Phase-2 baseline (`git tag phase2-baseline-0.7314`: tuned BM25 + heuristic
PRF, 32.2 MB index, ~6 ms query, ~18 s build). Full evidence in
`PHASE2_EXPERIMENT_LOG.md` and `CODEX_AUDIT_LOG.md`.

## Ranking quality

| # | change | what it does | effect |
|---|---|---|---|
| 1 | **RM3 background-smoothing fix** | the Dirichlet background `μ·P(w|C)/(dl+μ)` was only added for terms *present* in a feedback doc; factorised fix adds it for absent terms too | RM3 alone 0.694 → 0.732; enabled #2 |
| 2 | **PRF2 ⊕ RM3 reciprocal-rank fusion** (w=0.4, c=60, depth 100) | fuse the heuristic count·IDF PRF arm with the RM3 relevance-model arm — they make complementary errors | **nDCG@10 0.7314 → 0.7501 (+0.0187)**, MAP@10 0.0181 → 0.0195, P@10 0.806 → 0.822. Held-out nested-CV: mean +0.0187, positive on 84 % of folds, paired-bootstrap P(Δ>0)=0.95 |

*(For context, the tuned BM25 config + heuristic PRF that make up the
baseline itself took nDCG@10 from 0.5607 → 0.7314.)*

## Index size — 32,226,981 → 16,887,659 B (−47.6 %), ranking byte-identical

| # | change | effect |
|---|---|---|
| 3 | v5 block-compressed postings: 128-doc blocks, cross-block first-doc deltas, **PForDelta-patched gap blocks**, implicit `tf=1` (1 bit, or nothing for the 37 % of blocks with no `tf>1`), per-block bitmask-vs-sparse-list choice for the rest | postings.bin 16.49 → 14.80 MB |
| 4 | base-36 packing of the uniform-length external ids (8 chars → 42 bits) | docids.bin 1.37 → 0.90 MB |
| 5 | bit-packed doc lengths + lexicographically sorted, front-coded vocabulary | doclen + terms ≈ −0.2 MB |

Comfortably under the size-score threshold. A further push toward 15.5 MB
was investigated and **rejected** — the codec is already within ~3 % of
the Elias–Fano entropy floor on doc-id gaps (`CODEX_AUDIT_LOG.md` §K).

## Query latency — ~6 ms → ~2.2 ms, ranking byte-identical

| # | change | effect |
|---|---|---|
| 6 | precomputed per-doc BM25 length term `K_d = k1(1−b+b·dl/avgdl)` | ~6 → ~4.2 ms |
| 7 | **pooled feedback re-score** (`rescore_pool=500`): the final weighted-BM25 pass scores only the first-pass top-500 via the forward index, exact for those docs | fusion 10.6 → 5.4 ms, top-10 byte-identical |
| 8 | **shared-work fusion pass** (`prf2_rm3_fusion_score`): one analyze, one first-pass BM25, one feedback-doc scan, one re-score-pool traversal shared by both arms | 5.6 → 4.05 ms |
| 9 | **CSR forward index**: one contiguous `(term_id, tf)` buffer + offsets array instead of N per-doc heap vectors | 4.05 → 2.3 ms |
| 10 | dense generation-stamped expansion-weight lookup + skip the `tf·(k1+1)/(tf+Kd)` arithmetic for terms in neither weight set | 2.3 → 2.2 ms |

30×-warm benchmark: mean 2.2 ms, p50 2.2, **p95 2.85**, p99 3.4 ms.
`ranking_sha256` unchanged through #6–#10.

## Index build — ~18 s → ~5 s, index byte-identical

| # | change | effect |
|---|---|---|
| 11 | surface-form → Porter-stem cache on the build path (~100× more tokens stemmed than distinct surface forms) | tokenize 13.1 → 5.0 s |
| 12 | **deterministic 4-worker build**: split the corpus into contiguous doc-id ranges, tokenize/accumulate each on its own thread, concatenate shards in range order — every term's list stays globally doc-id-ascending with no sort and no dependence on thread count | ~11 → ~5 s |
| 13 | `mmap` the corpus + parse through `string_view` spans (no per-line copy) + release the corpus before the shard merge | build time unchanged; **peak build RSS 624 → 425 MB** (~1.6 × corpus bytes; < 8 GB well beyond TREC-COVID scale) |

Byte-identical index verified across 1/2/4/8 workers, repeat runs, and
mmap-vs-heap ingestion (`tests/test_build_parallel.py`).

## Net

| metric | Phase-2 baseline | shipped |
|---|---:|---:|
| nDCG@10 | 0.7314 | **0.7501** |
| MAP@10 | 0.0181 | **0.0195** |
| index size | 32,226,981 B | **16,887,659 B** (−47.6 %) |
| mean query latency | ~6 ms | **~2.2 ms** |
| index build | ~18 s | **~5 s** |
| peak build RSS | — | **425 MB** |

84 tests + an opt-in full-corpus equivalence check pass; clean-room
validated on Ubuntu 24.04 / GCC 13.3.0 / Python 3.12.3.
