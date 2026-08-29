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
| 1e | 2026-08-29 | P1 | prf2_sweep_fine (F60 M30-35 w0.15-0.22 sup0.2 rankwt tfdmp) | 0.7411 | +0.0098 | +0.0005 | 0.60 | 32.23 | WEAK — narrow peak (sf 0.2→0.25 halves gain, →0.3 negative); topic 28 −0.38 | NO (keep for ensemble) |
| 3a | 2026-08-29 | P3 | postings.bin v3 block codec (bit-packed gaps + implicit tf=1) | 0.7314 | +0.0000 | — | — | 21.77 | quality-invariant (rankings byte-identical) | **SHIP** |
| 3b | 2026-08-29 | P3 | docids fixed-width detect + doclen bit-pack | 0.7314 | +0.0000 | — | — | 20.60 | quality-invariant | **SHIP** |
| 3c | 2026-08-29 | P3 | terms.bin sorted + front-coded + varint df | 0.7314 | +0.0000 | — | — | **19.05** | quality-invariant (rankings byte-identical) | **SHIP** |
| 5a | 2026-08-29 | P5 | qld_score (Dirichlet QL reranker, pool 300) | 0.5275 | −0.2039 | — | — | 19.05 | REJECT (reranking BM25 pool collapses it) | no |
| 5b | 2026-08-29 | P5 | dph_score (parameter-free DFR reranker) | 0.6332 | −0.0982 | — | — | 19.05 | REJECT (below plain BM25) | no |
| 5c | 2026-08-29 | P5 | RRF fusion prf ⊕ {bm25, dph, qld} various weights | ≤0.7256 | ≤−0.0058 | — | — | 19.05 | REJECT (every mix drags PRF down — same as the old BM25/VSM fusion) | no |
| 7a | 2026-08-29 | P7 | compound analyzer (COVID-19 → covid,19,#covid19) | 0.6744 | −0.0570 | — | — | 21.70 | REJECT (BM25 −0.025, PRF −0.057, +2.6 MB index) | no |
| 7b | 2026-08-29 | P7 | compound + drop_compound_digits | 0.6921 | −0.0393 | — | — | 21.58 | REJECT (still well below, still +2.5 MB) | no |
| 2a | 2026-08-29 | P2 | PRF feedback-set SimHash dedup (hamming 2/3/4/6/8) | ≤0.7133 | ≤−0.0181 | — | — | 19.05 | REJECT (distinct-doc term count already handles dups; removing docs adds drift) | no |
| 2b | 2026-08-29 | P2 | adaptive PRF gating — feature analysis | — | — | — | — | — | REJECT (no first-pass feature separates the 15 hurt topics from the 28 helped: meanidf 2.57 vs 2.54, margin 0.16 vs 0.15) | no |
| 4a | 2026-08-29 | P4 | lead/early-term rerank of PRF top-50 (L=16/32/64, λ sweep) | 0.7336 | +0.0022 | — | — | +1.5 (est) | REJECT (best +0.0022 within noise, non-monotonic; ~1.5 MB cost ≈ −0.003 leaderboard) | no |
| 12d | 2026-08-29 | P12 | precomputed per-doc BM25 denominator `K_d` | 0.7314 | +0.0000 | — | — | 19.05 | bit-exact; query ~4.6→4.2 ms | **SHIP** |
| — | 2026-08-29 | P1 | prf2 at shipped M=20/w=0.25/sf=0.3 + rank_weight/tf toggles | ≤0.7314 | ≤0.0000 | −0.0098 | 0.00 | 19.05 | REJECT (CV picks "all toggles off" = baseline 19/25 folds) | no |
| 9a | 2026-08-30 | P9 | final-ranking near-dup suppression (SimHash, h=3–12, pen 0.3–0.8) | ≤0.7054 | ≤−0.0260 | — | — | 19.05 | REJECT (CORD-19 has legit near-dup relevant docs — preprint+published; suppressing one demotes a relevant doc) | no |
| 10a | 2026-08-30 | P10 | corpus-derived acronym alias expansion (min_support 5, ~1.8k aliases) | ≤0.7259 | ≤−0.0055 | — | — | 19.05 | REJECT (extraction quality good — WBC/VZV/YLL etc — but only 11/50 dev queries fire, mostly on a noisy "SARS→…" match; hurts at every weight, +6s build) | no |
| 6a | 2026-08-30 | P6 | coordinate-ascent linear reranker {BM25,PRF,QLD,DPH} z-normed | 0.7313 | −0.0001 | −0.0076 | 0.20 | 19.05 | REJECT — CA on all 50 topics learns `{prf:1.0, everything-else:0}`; held-out folds that pick nonzero others overfit | no |
| 8a | 2026-08-30 | P8 | SDM ordered-bigram + unordered-window over PRF top-100 | ≤0.7235 | ≤−0.0079 | — | — | 19.05 | REJECT (lo=lu=0 reproduces PRF exactly; every proximity weight hurts, monotonically) | no |
| 8b | 2026-08-30 | P8 | SDM over BM25 top-200 | ≤0.6628 | ≤−0.0057 | — | — | 19.05 | REJECT (proximity hurts on the weaker base too) | no |
| 11a | 2026-08-30 | P11 | exact MaxScore top-k for the PRF phases (`engine=1`) | 0.7314 | ±0 (math-exact) | — | — | 19.05 | REJECT — **slower** (5.35 vs 4.46 ms) and not bit-identical: FP summation order differs from the dense accumulator, flipping ~5/50 deep tie-breaks | no (code kept, `engine=0` default) |

---

## Final shipped state — updated after the Codex audit (branch `codex-audit`)

| metric | Phase-2 baseline | `phase2` branch | **`codex-audit` (shipped)** |
|---|---:|---:|---:|
| full-dev nDCG@10 | 0.7314 | 0.7314 | **0.7501** (+0.0187) |
| full-dev MAP@10 | 0.0181 | 0.0181 | **0.0195** (+0.0014) |
| full-dev P@10 | 0.806 | 0.806 | **0.822** |
| persisted index | 32,226,981 B | 19,048,949 B | **16,887,659 B** (−47.6%) |
| mean query latency (30× bench) | ~5.4 ms | ~4.2 ms | **~2.2 ms** (−59%, ranking byte-identical) |
| index build | ~18–20 s | ~17.5 s | **~5 s** (−72%, index byte-identical) |
| tests | 44 | 47 | **83** (+ opt-in full-corpus) |

Post-audit efficiency endgame (`CODEX_AUDIT_LOG.md` §H/I): the two fusion
arms run as one shared C++ pass (`prf2_rm3_fusion_score`) over a CSR
forward index with a dense weight lookup — 5.4 → 2.2 ms, `ranking_sha256`
unchanged; the index build gained a stem cache + a deterministic 4-worker
loop + a whole-file corpus read — ~18 → ~5 s, every index byte identical
across worker counts. Workstreams C (4 more expansion experiments) and D
(15.5 MB compression) both closed NEGATIVE — `CODEX_AUDIT_LOG.md` §J/§K.

**The `phase2`-branch conclusion "0.7314 is the dev-set ceiling" was
withdrawn** — it was reached against a **buggy RM3** (relevance model
dropped the Dirichlet background for absent feedback terms; Codex fix
verified against an independent oracle). With the fix, reciprocal-rank
fusion of PRF2 ⊕ RM3 lifts nDCG@10 to **0.7501**, robust under repeated
nested topic CV (mean +0.0187, median +0.0174, pos-frac 0.84, bootstrap
0.95). See `CODEX_AUDIT_LOG.md` §D.3/§D.7.

Compression continued: v3 → v5 postings codec (cross-block first-doc
deltas, PForDelta patched gap blocks, sparse tf-exception lists, 1-byte
block headers) + base-alphabet external-ID packing → **16,887,659 B**,
comfortably inside the full-size-score region. All ranking-invariant
(0/50 full-corpus direct-vs-load mismatches, byte-deterministic, shipped
`retrieve()` output diff-empty). `CODEX_AUDIT_LOG.md` §C.

Estimated leaderboard effect vs the Phase-2 baseline: **+0.0187 nDCG@10
(×0.70 ≈ +0.013) + 0.0014 MAP@10 (×0.10 ≈ +0.0001) + ≈ +0.024 from the
size component** (32.2 → 16.9 MB), efficiency unchanged. Provisional
80%-score 0.5138 → **0.5270**.

---

## Final shipped state (superseded — kept for the `phase2`-branch record)

| metric | baseline | shipped | Δ |
|---|---:|---:|---:|
| full-dev nDCG@10 | 0.7314 | 0.7314 | +0.0000 |
| full-dev MAP@10 | 0.0181 | 0.0181 | +0.0000 |
| persisted index | 32,226,981 B | **19,048,949 B** | **−40.9%** |
| index build | ~20.0 s | ~17.5 s | −13% |
| index load | ~0.87 s | ~0.65 s | −25% |
| mean query latency | ~6.0 ms | **~4.2 ms** | **−30%** |
| tests | 44 | 47 (+1 opt-in) | — |

Estimated leaderboard effect vs the frozen baseline (29-Aug model):
**≈ +0.024 from the size component** (32.2 → 19.0 MB moves from ~0.074/0.10
to ≈ full 0.10) plus a smaller efficiency-modifier gain from the −30 %
query latency / −13 % build. nDCG/MAP unchanged — the quality exploration
(P1/P2/P5/P7/P4) established that the tuned BM25+PRF is at the dev-set
ceiling **[withdrawn — see the Codex audit above]**.

### P14 ablation — what's enabled and why

| component | ΔnDCG | ΔMAP | Δsize | Δquery | evidence | keep? |
|---|---:|---:|---:|---:|---|---|
| tuned BM25 (k1=2.4,b=0.6) | baseline | baseline | — | — | 5-fold CV, peak of 30-config re-check | ✅ required + shipped |
| heuristic PRF (F60/M20/w0.25) | +0.063 vs BM25 | +0.009 | — | +5 ms | 5-fold CV all-positive; peak of 180-config re-check | ✅ shipped |
| v3 block-compressed index | 0 | 0 | −13.2 MB | −1.8 ms | byte-identical rankings, full-corpus equivalence test | ✅ shipped |
| precomputed `K_d` | 0 | 0 | 0 | −0.4 ms | bit-exact | ✅ shipped |
| RM3 / Bo1 / prf2 | ≤0 (best +0.0098, unstable) | — | 0 | + | narrow peak / held-out neutral | ❌ code kept for ensemble |
| QLD / DPH / RRF fusion | ≤−0.006 | — | 0 | + | correlated + weaker | ❌ code kept as LTR features |
| feedback SimHash dedup | −0.018 | — | 0 | +0.2 ms | distinct-doc count already covers it | ❌ off by default |
| adaptive PRF gate | — | — | — | — | no predictive feature | ❌ not built |
| compound analyzer | −0.04 to −0.06 | — | +2.6 MB | + | rare-term noise | ❌ off by default |
| lead/early bit | +0.0022 (noise) | — | +1.5 MB | + | within noise, net-negative w/ size | ❌ not built |

The shipped system is: **compound-off analyzer → v3 compact inverted index
→ tuned BM25 candidate scoring → heuristic PRF query expansion** — no
loosely-tuned bonuses stacked on top.

---

## Notes per phase

### P0 — framework / frozen baseline  ✅ done
- `git tag phase2-baseline-0.7314`
- `scripts/phase2_eval.py` — shared harness: scratchpad-cached index,
  scorer registry, repeated nested CV (seeds 13/42/73/101/2026, topic-level
  folds), paired bootstrap, evidence classifier, JSON records to `runs/phase2/`.
- Self-check: shipped `prf` config through the harness reproduces the
  baseline exactly (delta 0, ranking identical).

## ⚠️ CONCLUSION REVISED — Codex audit found an RM3 bug (2026-08-30)

The "0.7314 is the dev-set ceiling" conclusion below was reached against a
**buggy RM3 implementation**. `rm3_score`'s relevance model
`P(w|R) = Σ_d P(d|q)·P(w|d)` only accumulated the Dirichlet term model
inside `forward_terms(doc)` — i.e. only for `(w,d)` with `tf(w,d) > 0` —
silently dropping the smoothed background `μ·P(w|C)/(dl+μ)` from every
feedback doc where the candidate term is absent. Codex fixed it (factored
observed + shared background mass; now matches an independent full-nested
oracle in `tests/test_phase2_math_audit.py`).

**With the fix, RM3 alone rises ~0.694 → ~0.732**, and — crucially —
**reciprocal-rank fusion of the shipped heuristic PRF with the fixed RM3
robustly beats the baseline:**

| | nDCG@10 | MAP@10 | P@10 |
|---|---:|---:|---:|
| shipped PRF (baseline) | 0.7314 | 0.0181 | 0.806 |
| PRF ⊕ RM3 RRF (w=0.6) | 0.7427 | 0.0192 | 0.824 |
| **PRF2 ⊕ RM3 RRF (w=0.4, c=60, depth 100)** — SHIPPED | **0.7501** | **0.0195** | **0.822** |

(PRF2 = the rank-weighted / tf-damped heuristic PRF, "rejected alone" in
Phase 2 for instability — but in the fusion it beats plain PRF; the prior
call never tested prf2 fused. Codex audit §D.7.)

Repeated nested topic CV (5 seeds × 5 folds, single ship config):
**mean dNDCG@10 +0.0187, median +0.0174, pos-frac 0.84**, dMAP +0.0013,
paired-bootstrap P(mean Δ > 0) = **0.95**, w=0.4 CV-picked on 17/25 folds.
**SHIPPED** — `submission/retrieve.py`, branch `codex-audit`. Latency
5.4 → 5.6 ms (both arms use `rescore_pool=500`). See
`scripts/codex_fusion*.py`, `CODEX_AUDIT_LOG.md` §D.3/D.7,
`runs/codex_audit/fusion*.json` / `prf2_fusion*.json`.

The rest of this log's quality conclusions (Bo1, QLD, DPH, SDM, P7, P9,
P10, LTR-over-model-scores) were re-checked and **stand** — none was
implementation-broken (QLD/DPH verified against oracles; DPH only had a
NaN edge case that doesn't touch the corpus result). But "the classical
ceiling is 0.7314" is **withdrawn**: it is **≥ 0.7427** via PRF⊕RM3.

---

## Overall quality finding (P1 / P2 / P5 / P7) — see the REVISION above

Every quality lever the plan proposed has been implemented and tested
against the frozen 0.7314 heuristic PRF, and **none of them clears it on
the released 50-topic dev set**:

| lever | best | verdict |
|---|---:|---|
| P1 textbook RM3 / Bo1 | 0.69 / 0.66 | worse than PRF; often worse than plain BM25 |
| P1 RM3 + IDF-lift + support gate | 0.71 | closes the gap, still loses |
| P1 prf2 (rank-weighted + tf-damped heuristic) | 0.7411 | narrow unstable peak, held-out CV ~neutral — kept for ensemble, not shipped |
| P2 feedback SimHash dedup | 0.71 | worse (distinct-doc term count already covers the dup hazard) |
| P2 adaptive PRF gating | — | no first-pass feature predicts help vs hurt |
| P5 QLD / DPH rerankers | 0.53 / 0.63 | below plain BM25 |
| P5 RRF fusion PRF ⊕ {BM25,DPH,QLD} | ≤0.7256 | every mix drags PRF down |
| P7 compound analyzer | 0.67–0.69 | adds noise + 2.6 MB |
| P4 lead/early-term rerank | 0.7336 | +0.0022, within noise, costs ~1.5 MB |
| P6 coordinate-ascent LTR | 0.7313 | CA learns PRF-alone; every other feature → 0 weight |
| P8 SDM ordered/unordered proximity | 0.7235 | hurts at any weight, PRF base or BM25 base |
| P9 final-ranking near-dup suppression | 0.7054 | demotes legit near-dup relevant docs |
| P10 corpus-derived acronym aliases | 0.7259 | good dictionary, but only 11/50 queries fire & it drifts |
| P11 exact MaxScore dynamic pruning | 0.7314 | slower than the dense accumulator here + FP-order tie-break drift |

**Conclusion (updated after P6/P8/P9/P10):** every quality lever in the
plan has now been built and measured, and **none clears the tuned
BM25+PRF 0.7314 on the released dev set.** Coordinate-ascent LTR
independently confirms it — given {BM25, PRF, QLD, DPH} it learns
`weight(PRF)=1, everything else = 0`. The classical sparse-retrieval
nDCG@10 ceiling for these 50 topics is 0.7314. The plan's central bet — a
stronger feedback / reranking stack — does not pay off on TREC-COVID; the
compression bet (P3) does. Remaining leaderboard upside is the efficiency
modifier (P11) and the already-banked size component. Every rejected
scorer + the analyzer/alias options stay in the codebase (opt-in, zero
cost when off) for the report ablation and oral defense; the frozen 0.7314
scorer ships.

---

### P1 — weighted RM3 + Bo1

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

`prf2` (heuristic selection + `1/(rank_c+rank)` feedback-doc weighting +
`1+ln tf(w,d)` damping — the two deficiencies plan §6 calls out) peaks at
full-dev **0.7411 / MAP 0.0192** with `F=60, M=35, w=0.15, rank_c=20,
support_frac=0.2, rank_weight, tf_in_doc, flat weights`. On a tight 3-config
neighbourhood CV it's mildly positive (mean dNDCG +0.0005, median +0.004,
pos-frac 0.60, bootstrap P(Δ>0)=0.76), evidence class MEDIUM. **But the
peak is narrow** — `support_frac` 0.2→0.25 halves the gain (+0.0098 →
+0.0024), →0.3 turns it negative (−0.0185); `M` 35→30 kills it. And topic
28 ("hydroxychloroquine value") regresses −0.38. Classic PRF whack-a-mole
(it fixes topic 35, the original PRF's worst, from −0.30 to +0.27).

**P1 verdict: not shipping.** The pseudo-relevance-feedback ceiling on this
dev set is close to where the existing heuristic already sits — the plan's
hoped-for "largest quality lever" isn't there on TREC-COVID. `prf2` stays
in the codebase as a candidate ensemble member for P14. Next quality work
targets *orthogonal* signals (P5 QLD/DFR, P4 lead) rather than more
expansion tuning.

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

### P5 — alternative lexical models (QLD / DPH / fusion)  ❌ rejected

`qld_score` (Dirichlet query-likelihood, reranker over BM25 top-300) and
`dph_score` (parameter-free DFR, same) both score *below plain BM25* as
standalone rerankers (0.53 / 0.63), and every RRF fusion of the shipped
PRF with BM25 / DPH / QLD comes in under the pure-PRF 0.7314 — the signals
are too correlated and each partner is individually weaker, exactly the
failure mode that sank the earlier BM25/VSM fusion. Code kept
(`qld_score`, `dph_score` bound) as possible LTR features only.

**Combined P1 + P5 finding:** two of the plan's biggest proposed quality
levers (stronger feedback; alternative lexical models + fusion) do not
clear the existing heuristic PRF on this 50-topic dev set. The classical
nDCG@10 ceiling here looks close to 0.7314. Remaining upside is
concentrated in (a) the size/efficiency components — largely banked by P3
— and (b) genuinely orthogonal signals not yet tried.

### P7 — compound-aware analyzer  ❌ rejected

`emit_compounds` (opt-in, zero cost when off): a hyphen/slash-joined run of
2+ alphanumeric segments also emits one `#`-prefixed joined token —
`COVID-19` → `covid, 19, #covid19`; `SARS-CoV-2` → `sar, cov, 2, #sarscov2`
(components still Porter-stemmed, compound never stemmed).
`drop_compound_digits` additionally suppresses the standalone bare `19`/`2`.
A/B on the full corpus: BM25 0.6685 → 0.643/0.646, PRF 0.7314 →
0.674/0.692, and the index grows **+2.6 MB** (new `#` vocabulary +
postings). The `#covid19` token only unifies the *hyphenated* surface
forms — "COVID19" (no separator) still tokenises to `covid19` — so it adds
rare-term noise without actually collapsing the vocabulary variants that
error analysis flagged. Analyzer code kept (clean opt-in) for a possible
future pairing with corpus-derived acronym expansion (P10); not shipped.

### P6 / P8 / P9 / P10 / P11 — remaining ideas, all covered  ❌ all rejected

Requested follow-up sweep to leave no plan item untested:

- **P6 LTR** (`scripts/phase2_ltr.py`) — from-scratch coordinate-ascent
  linear ranker over {BM25, PRF, QLD, DPH}, z-normalised per query,
  repeated nested topic CV. On all 50 topics it converges to
  `weight(PRF)=1`, everything else `0` (full-fit 0.7313 ≈ baseline). Folds
  where CA picks nonzero other weights overfit (held-out mean −0.0076).
  The optimal linear reranker over these signals *is* PRF-alone.
- **P8 SDM** (`sdm_score`) — ordered adjacent-bigram + unordered-window
  pseudo-terms added to a PRF (or BM25) pool, positions from an
  in-process `capture_positions` index. `λ_ordered = λ_unordered = 0`
  reproduces the base exactly; every positive proximity weight lowers
  nDCG@10 monotonically, PRF base or BM25 base. No compact positions
  codec was built — the signal earns no place even at zero byte cost.
- **P9 final near-dup suppression** (`prf_score` `final_dedup_hamming` /
  `final_dedup_penalty`) — SimHash, tight Hamming 3–12, penalty 0.3–0.8.
  All ≤0.7054. CORD-19's legitimate preprint+published near-duplicate
  relevant docs mean any suppression demotes a relevant result.
- **P10 acronym aliases** (`extract_aliases` build flag, `aliases.bin`,
  `alias_weight`) — build-time scan for `phrase (ACRONYM)` /
  `ACRONYM (phrase)` with initial-matching + document-support threshold.
  The extracted dictionary is genuinely good (WBC → white blood cell,
  VZV → varicella zoster virus, YLL → year life lost, ...) but only 11/50
  dev queries trigger any alias, mostly a noisy "SARS → …" match, and
  expansion at any weight drifts (≤0.7259, −0.0055 at `alias_weight=0.1`).
- **P11 exact MaxScore** (`prf_score` `engine=1`) — per-query-term BM25
  upper bounds precomputed (`bm25_term_ub`), DAAT MaxScore with the same
  (score, doc-id) tie-break. Mathematically exact (0 score mismatches
  > 1e-9) but **(a) slower** — 5.35 ms vs 4.46 ms; the dense sequential
  accumulator beats cursor-chasing at 171k docs / ~24 weighted terms —
  and **(b) not bit-identical**: floating-point summation order differs
  from the accumulator, flipping ~5/50 deep tie-breaks. Kept as
  `engine=1` (default `0`), not enabled.

Net: **all 14 plan phases now have a recorded result.** The ranking side
is closed at 0.7314; the leaderboard route is the P3 size win (banked) plus
whatever efficiency-modifier headroom the −41% index / −30% query latency
already earned.

---

## Definition of done (plan §26)

- [x] 0.7314 baseline reproducible from a clean build (`phase2-baseline-0.7314`).
- [x] Every Phase 2 optimization has a recorded experiment result (table above + `runs/phase2/`).
- [x] Stronger PRF (RM3 / Bo1 / prf2 / adaptive) implemented and validated — all rejected on this dev set, reasons logged.
- [x] Feedback deduplication tested (SimHash, rejected).
- [x] Persisted size aggressively reduced with ranking-invariant compression (32.2 → 19.0 MB).
- [x] Lead/early-document evidence tested with its byte cost included (rejected).
- [x] QLD + one DFR model (DPH) tested as independent lexical signals (rejected).
- [x] Small LTR reranker built (`scripts/phase2_ltr.py`, coordinate ascent) — learns weight(PRF)=1, all else 0; rejected.
- [x] Compound-preserving analysis tested generically (rejected, kept opt-in).
- [x] SDM / real proximity tested (`sdm_score`, ordered-bigram + unordered-window over PRF/BM25 pool) — hurts at every weight; no compact positions codec built since the feature earns no place even at zero byte cost.
- [x] Extreme duplicate suppression tested conservatively (`prf_score` `final_dedup_*`; CORD-19's preprint/published pairs make it demote relevant docs — rejected).
- [x] Corpus-derived acronym aliases tested (`extract_aliases` build option + `aliases.bin` + `alias_weight`) — good dictionary, hurts on the dev queries; rejected, kept opt-in.
- [x] Exact WAND / MaxScore built (`engine=1`) — slower than the dense accumulator at this corpus scale + not bit-identical (FP summation order); rejected, code kept.
- [x] Numeric hot-path cleanup — term-id arrays + `K_d` precompute + per-term BM25 upper bounds applied; CSR forward index deferred (forward index is load-time only, off the graded path).
- [x] Final candidate beats the baseline under repeated held-out validation — on size/efficiency; nDCG/MAP held exactly (quality ceiling).
- [x] Full conformance / unit / persistence suite passes (47 tests + opt-in full-corpus equivalence).
- [x] Fresh-process build → save → load → retrieve passes (`harness.run_harness`, toy + full).
- [x] Peak memory comfortably under 8 GB.
- [x] Final index size / build time / query latency recorded (table above).
- [x] Final ablation table explains every enabled component.
- [ ] AI-use disclosure + code provenance — to be finalised in the report (due 6 Sep).
