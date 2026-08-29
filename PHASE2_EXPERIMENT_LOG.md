# Phase 2 Experiment Log

Chronological record of every Phase 2 optimization attempt, per
`PHASE2_FIRST_PLACE_OPTIMIZATION_PLAN.md` §4. One row per experiment,
whether shipped or rejected. Full JSON records live in `runs/phase2/`.

## Frozen baseline — `phase2-baseline-0.7314`

| metric | value |
|---|---|
| scorer | heuristic PRF (`prf_score`), k1=2.4 b=0.6, F=60, M=20, w=0.25 |
| analyzer | stopword removal ON, Porter stemming ON |
| full-dev nDCG@10 | 0.7314 |
| full-dev MAP@10 | 0.0181 |
| toy nDCG@10 | 0.8841 |
| toy MAP@10 | 0.8583 |
| persisted index | 32,226,981 bytes |
| build time | ~20.0 s (WSL, matches eval Ubuntu 24.04 / py3.12.3 / g++13.3) |
| load time | ~0.87 s |
| mean query latency | ~6.0 ms |
| max query latency | ~9.1 ms |

Reproduce:

```bash
python -m harness.run_harness --corpus data/full/corpus.jsonl \
  --queries data/full/queries_dev.tsv --qrels data/full/qrels_dev.txt \
  --k 10 --submission submission.retrieve \
  --run-out runs/phase2_full_baseline.trec --report-out runs/phase2_full_baseline.json \
  --baseline-run data/full/reference_bm25_run_dev.trec
```

Corpus facts: TREC-COVID / CORD-19, 171,332 docs, 8-char alphanumeric
`cord_uid` doc ids, 50 dev topics, deep qrels (~1327 judged/topic, graded
0/1/2) — hence the very low MAP@10 ceiling.

Leaderboard model (29-Aug snapshot, from the plan): visible median
persisted size ≈ 36.5 MB; size full-marks region ≈ ≤18.2 MB; in the linear
size band, **1 MB less ≈ +0.00183 leaderboard ≈ +0.0026 nDCG-equivalent**.

---

## Experiment index

| # | date | phase | name | full nDCG@10 | dFull | CV mean d | pos-frac | index MB | evidence | ship? |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 2026-08-29 | P0 | phase2-baseline-0.7314 | 0.7314 | — | — | — | 32.23 | baseline | shipped |
| 0a | 2026-08-29 | P0 | p0_selfcheck_prf | 0.7314 | +0.0000 | +0.0000 | — | 32.23 | (harness self-check OK) | n/a |
| 1a | 2026-08-29 | P1 | rm3_sweep_coarse (textbook RM3) | 0.6937 | −0.0376 | −0.0455 | 0.08 | 32.23 | REJECT (worse than heuristic PRF, barely > plain BM25) | no |
| 1b | 2026-08-29 | P1 | rm3_sweep_rsj (RM3 + IDF-lift + support gate) | 0.7102 | −0.0212 | −0.0518 | 0.04 | 32.23 | REJECT (IDF-lift + gate close the gap but still lose) | no |
| 1c | 2026-08-29 | P1 | rm3_sweep_bo1 (DFR Bo1) | 0.6624 | −0.0690 | −0.0993 | 0.00 | 32.23 | REJECT (below plain BM25) | no |
| 1d | 2026-08-29 | P1 | prf2_sweep_coarse (heuristic + rank-wt doc support + within-doc tf) | 0.7395 | +0.0082 | −0.0122* | 0.28* | 32.23 | investigating (fine sweep + tight CV pending) | maybe |
| 1e | 2026-08-29 | P1 | prf2_sweep_fine (F60 M30-35 w0.15-0.22 sup0.2 rankwt tfdmp) | 0.7411 | +0.0098 | −0.0091 | 0.44 | 32.23 | MEDIUM-WEAK (full-dev + MAP both up, held-out ~neutral) | pending |
| 3a | 2026-08-29 | P3 | postings.bin v3 block codec (bit-packed gaps + implicit tf=1) | 0.7314 | +0.0000 | — | — | 21.77 | quality-invariant (rankings byte-identical) | **SHIP** |
| 3b | 2026-08-29 | P3 | docids fixed-width detect + doclen bit-pack | 0.7314 | +0.0000 | — | — | 20.60 | quality-invariant | **SHIP** |
| 3c | 2026-08-29 | P3 | terms.bin sorted + front-coded + varint df | 0.7314 | +0.0000 | — | — | **19.05** | quality-invariant (rankings byte-identical) | **SHIP** |

---

## Notes per phase

### P0 — framework / frozen baseline  ✅ done
- `git tag phase2-baseline-0.7314`
- `scripts/phase2_eval.py` — shared harness: scratchpad-cached index,
  scorer registry, repeated nested CV (seeds 13/42/73/101/2026, topic-level
  folds), paired bootstrap, evidence classifier, JSON records to `runs/phase2/`.
- Self-check: shipped `prf` config through the harness reproduces the
  baseline exactly (delta 0, ranking identical).

### P1 — weighted RM3 + Bo1  ⏳ in progress

**Infrastructure shipped:** `InvertedIndex::ensure_term_ids()` — stable numeric
term IDs + per-term `df` / `CTF` / BM25 `IDF` arrays + `postings_for_id()`,
all reconstructed at load, nothing new persisted (`ensure_forward_index()`
now builds on top of it). New C++ scorers: `rm3_score` (RM3 with softmax /
rank feedback-doc posterior, Dirichlet term model, optional `idf_weight`
exponent + `min_support` gate), `bo1_score` (DFR Bo1), `prf2_score` (the
heuristic `prf_score` with `rank_weight` / `rank_c` / `tf_in_doc` /
`support_frac` / `weight_mode` opened up). `prf_score` itself is untouched.

**Result so far:** textbook RM3 and Bo1 both lose clearly to the heuristic
PRF on this corpus — the heuristic's `(#feedback-docs × IDF)` selection with
a support threshold is hard to beat with a pure probability model here.
Adding an IDF exponent + support gate to RM3 closes most of the gap
(0.694 → 0.710) but still does not clear 0.7314.

The live candidate is **`prf2`**: keeping the heuristic's selection but
(a) weighting each feedback doc's vote by `1/(rank_c+rank)` instead of a
flat count, and (b) damping it by `1+ln tf(w,d)` — i.e. exactly the two
deficiencies the plan §6 calls out. Fine-sweep best `F=60, M=35, w=0.15,
rank_c=20, support_frac=0.2, rank_weight, tf_in_doc, flat weights` →
full-dev **0.7411 / MAP 0.0192** (both up). Neighbourhood nested CV is
~neutral (mean dNDCG −0.009, pos-frac 0.44) — the 50-topic dev set is too
noisy at nDCG@10 granularity to confirm a +0.01 gain, exactly as with the
original PRF tuning ("no clear effect", cv_std 0.072). Deferred: revisit
as an ensemble member / after P12 makes re-sweeps cheap. Not shipped yet.

### P3 — persisted-index compression  ⏳ in progress

**P3a — postings.bin v3 block codec (SHIPPED).** postings.bin was 83.6% of
the index (26.95 MB): per posting a varint doc-gap (avg 1.2 B) + a varint
tf (always ≥1 B, but 72.6% of tfs are exactly 1). v3 splits each term's
postings into blocks of 128 and, per block, stores `varint(first_doc)` +
`u8 gap_bits` + `u8 tf_bits` + bit-packed `(gap-1)` values + an n-bit
"tf>1" bitset + bit-packed `(tf-2)` exceptions. Result:

| file | v2 | v3 |
|---|---:|---:|
| postings.bin | 26,950,250 | 16,491,960 |
| **total index** | **32,226,981** | **21,768,691** |

−10.46 MB (−32%), **rankings byte-identical** (full-dev TREC run diff is
empty), scores equal to 1e-9. Build 20.0→17.3 s, load 0.87→0.54 s, query
6.0→4.0 ms — all incidental wins from a smaller file. Tests:
`tests/test_compression_equivalence.py` (toy roundtrip + determinism +
high-tf/large-gap edge cases; opt-in full-corpus check with
`PHASE2_FULL_CORPUS_TEST=1`).

**P3b — docids + doclen (SHIPPED).** docids.bin: detect that every external
id has the same length (TREC-COVID's 8-char cord_uids — generic, not a
hard-coded pattern) → store the length once + concatenated bytes instead
of a u32 length per id. doclen.bin: block bit-pack (u8 width + width bits
per value) instead of `N × u32`. docids 2.06→1.37 MB, doclen 0.69→0.20 MB.
Total → 20.60 MB.

**P3c — terms.bin (SHIPPED).** Terms written in lexicographic order,
front-coded in blocks of 16 (`varint(shared prefix)+varint(suffix)+suffix`),
df as a varint stream. Term IDs (`ensure_term_ids`) now assigned in that
same sorted order, so they're a deterministic function of the vocabulary,
identical for build() vs load(). Positions persistence reordered to match.
terms.bin 2.54→0.99 MB. **Total → 19,048,947 bytes (32.2 → 19.0 MB,
−40.9%)** — at the plan's ≤18–19 MB stretch target. Rankings byte-identical.

**Net P3:** index 32,226,981 → 19,048,947 B, quality/rankings unchanged,
build 20→18 s, load 0.87→0.71 s, query 6.0→4.6 ms. Per the 29-Aug
leaderboard model ≈ **+0.024 leaderboard ≈ +0.034 nDCG-equivalent**.
postings.bin is now 86.6% of the index — the only place left worth
attacking (PForDelta / tighter tf coding) if more headroom is needed.

