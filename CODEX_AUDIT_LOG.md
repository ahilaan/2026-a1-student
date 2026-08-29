# Codex Phase-2 Audit + Endgame — Log

Continuation of the interrupted Codex Ultra run. Executes
`CODEX_PHASE2_AUDIT_AND_ENDGAME.md` against branch `codex-audit`
(off `4208588`). Every claim in `PHASE2_EXPERIMENT_LOG.md` is treated as a
hypothesis to reproduce, not ground truth.

Classification codes (README §41): **GENUINE-NEGATIVE** (correctly
implemented, real negative result) · **BUG-FOUND** · **HYPOTHESIS-MISMATCH**
(experiment didn't test the intended thing) · **INCONCLUSIVE** ·
**SHIP** (improvement accepted).

---

## A. Evaluator audit  (README §3 / §38-Q1)  — ✅ PASS

`scripts/codex_evaluator_audit.py` → `runs/codex_audit/evaluator_audit.json`
(`status = PASS_WITH_LOCAL_HELPER_FINDINGS`).

| check | result |
|---|---|
| DCG@10 hand example (`rel [2,0,1]` → 3.5) | exact |
| nDCG@10 hand example (÷ IDCG of `[2,1,0]`) | exact (0.96394…) |
| MAP@10 hand example (rank-10 cutoff, ÷ true #rel = 15) | exact (0.11333…) |
| duplicate-doc defence (`evaluate_run` dedups; harness rejects live) | pass |
| missing-qrels topic scores 0, not dropped | pass |
| topic-only 5-fold CV, complete + disjoint, no doc/qrel in split key | pass |

**Findings:**
1. `harness/metrics.py` nDCG/MAP/fold logic is **correct** — the retrieval
   experiments can be trusted to have been *scored* right.
2. `data/full/qrels_dev.txt` contains **2 judgments with relevance −1**
   (qid 38 / `9hbib8b3`, qid 50 / `svo94kuo`). The harness nDCG gain is
   `2^rel − 1`, so a −1 doc in the top-10 *subtracts* 0.5 from DCG.
   Neither appears in the frozen-baseline top-10, so no current impact —
   but any reranking experiment that promotes one would be penalised.
3. `harness/leaderboard.py::efficiency_modifier` is **buggy** — its inner
   `relative_speed` clamps to [−1, 1] *before* the `*2 − 1` remap, so for
   `ratio ≥ 2` it returns < −0.10 (ratio 3 → −0.20, ratio 5 → −0.30),
   outside the documented ±0.10. The *fast* side is still correctly
   capped at +0.10. Implication: **being slower than the class median is
   punished harder than the docs say; being much faster earns nothing
   past ≈2× median.** This is grading-harness reference code — not
   modified. Strategy unchanged: stay comfortably faster than median,
   don't chase latency past that.

Classification: evaluator **GENUINE** (correct). efficiency helper
**BUG-FOUND** (harness-side, not ours).

---

## B. Scorer mathematical audit  (README §4–§10 / §38 Q2–Q4)

Independent equation oracles in `tests/test_phase2_math_audit.py` compute
reference values straight from the published formulas + raw toy-doc
statistics (no `submission/cpp` helpers). All pass after the fixes below.

### B.1 QLD — ✅ correct as implemented (GENUINE-NEGATIVE)

`qld_score` already sums over **all** query terms including those absent
from the document (`tf[i] = 0` → contributes `qtf·log(μ·P(t|C)/(dl+μ))`).
Verified: `test_qld_matches_independent_dirichlet_oracle_including_absent_terms`
and `…repeated_term_adds_the_absent_term_smoothed_log_probability` — the
2nd `beta` in `"alpha beta beta"` adds *exactly* the Dirichlet background
log-prob for a doc that has no `beta`. Uses CTF (not DF), analyzed token
length, `log` of a positive probability, descending sort. **No bug.**
QLD's ≈0.53 full-corpus result stands as a genuine negative — pending the
§5.3 sanity sweep (see D.1).

### B.2 DPH — ⚠️ edge-case BUG-FOUND, fixed

`dph_score` computed `(1−f/dl)²·(f·log2(…) + 0.5·log2(2π·f·(1−f/dl)))`
literally. At `f == dl` (document is 100% one query term) that is
`0·(finite + log2(0)) = 0·(−∞) = NaN`, which then poisons the doc's whole
score. Codex added `if (f >= dl) continue;` — the continuous limit of
`(1−f/dl)²·log2(1−f/dl)` is 0, so a single-term document contributes
exactly 0. Verified by `test_dph_single_term_document_uses_finite_boundary_limit`
(and the repeated-query-term variant) + the full oracle match on the
4-doc toy collection. On `data/full` no analyzed document is a single
repeated query term for the tested queries, so **the ≈0.63 corpus result
is unaffected** — re-confirm in D.2.

### B.3 RM3 — 🐛 BUG-FOUND, fixed (Codex); **conclusion must be re-tested**

The relevance model `P(w|R) = Σ_d P(d|q)·P(w|d)` with Dirichlet
`P(w|d) = (tf(w,d) + μ·P(w|C)) / (dl(d)+μ)` was accumulated **only inside
`forward_terms(doc)`** — i.e. only for `(w,d)` pairs with `tf(w,d) > 0`.
Every feedback document in which `w` is *absent* silently dropped its
`μ·P(w|C)/(dl+μ)` smoothed contribution. For a candidate term present in
only a few of `F` feedback docs this omits most of its true `P(w|R)` mass.

Codex's fix factorises:
`P(w|R) = Σ_d P(d|q)·tf(w,d)/(dl+μ)  +  P(w|C)·Σ_d P(d|q)·μ/(dl+μ)`
— observed part accumulated per term over forward scans, background part
`P(w|C)·background_mass` added once per candidate. `O(feedback-doc terms
+ candidates)`, and now matches
`test_rm3_matches_full_dirichlet_oracle_with_absent_feedback_terms`
(a deliberately un-factorised full `candidates × feedback-docs` oracle).

**Impact direction:** the fix adds a term ∝ `P(w|C)` to every candidate,
i.e. it *raises* common terms in the candidate ranking. Whether that helps
or hurts RM3 on the dev set is an empirical question — the old sweep was
run against the buggy scorer, so **RM3 must be re-swept** (see D.3).

---

## C. Compression byte accounting  (README §12–§23)

Starting point (commit `4208588`, magic v3): **19,048,950 B**
(postings 16,491,960 · docids 1,370,661 · terms 989,144 · doclen 197,147
· meta 35).

Full-marks threshold (29-Aug median 36,476,602 → ½): **≈ 18,238,301 B**.
Targets: `< 18.238 MB` (min), `≤ 17.0 MB` (preferred), `≤ 16.5 MB` (stretch).

| id | change | postings.bin | total index | Δ | ranking | status |
|---|---|---:|---:|---:|---|---|
| — | Phase-2 baseline (magic v3) | 16,491,960 | 19,048,950 | — | — | — |
| C1 | cross-block first-doc deltas | 16,338,297 | 18,895,287 | −153,663 | byte-identical | **SHIP** (Codex) |
| C3 | base-alphabet external-ID packing (docids 1,370,661 → 899,535) | 16,338,297 | 18,424,161 | −471,126 | byte-identical | **SHIP** |
| C2 | 1-byte block header + omit tf-mask/width on all-`tf=1` blocks | 16,153,924 | 18,239,788 | −184,373 | byte-identical | **SHIP** |
| C5 | PForDelta patched gap blocks (header bit 7) | 14,899,859 | 16,985,723 | −1,254,065 | byte-identical | **SHIP** |
| C6 | per-block sparse tf-exception list vs n-bit mask (tf-byte bit 6) | 14,801,795 | **16,887,659** | −98,064 | byte-identical | **SHIP** |

**`16,887,659 B` — under the ≤17 MB target** (−47.6% from the 32,226,981
Phase-2 baseline; ~1.35 MB under the size-score threshold, comfortable
margin if the class median falls). magic v5. Every change verified:
0/50 full-corpus direct-vs-load ranking mismatches (doc-ids + scores),
byte-deterministic build, 77 tests + full-corpus equivalence pass, shipped
`retrieve()` output diff-empty, `save()` < 1 s, build ~18.5 s (unchanged),
query latency 5.35 ms (unchanged — smaller postings.bin offsets the
2-arm fusion).

C6 detail: when a block has few tf>1 postings, a `(7-bit position, value)`
exception list beats the n-bit mask + packed values. Per-block choice by
exact cost (`8 + 7·exc < n`); tf-width byte bit 6 flags it.

**Compression endgame: stop at 16.89 MB.** Remaining structured wins (C8
vocab alphabet-pack ≈ −290 KB, C4 variable block size, doclen FoR) are
each <300 KB and don't change the size-score bucket. The tf stream is
2.7 MB vs a 2.17 MB entropy floor — a real arithmetic coder could recover
~500 KB but adds a branchy hot decode path for no leaderboard-bucket gain.
`scripts/codex_index_analysis.py` (rewritten for v5) has the full bit
budget.

C5 detail: per block, in addition to the fixed max-gap-width layout, try a
base width `bw < max`: pack the low `bw` bits of every gap, list the
outliers as `(7-bit position, high-bits)`. Exact cost model over the
block's sorted gaps; the patched layout is used only when strictly
smaller (a per-block choice, header bit 7). No size regression possible.

C3 detail: cord_uid / TREC-docno style ids are uniform length over a small
alphabet. Detect L and |A|, bit-pack each id as a base-|A| integer in
`bit_width(|A|^L − 1)` bits (8-char base-36 → 42 bits vs 64). Generic —
falls back to the raw representation when it doesn't win.

---

## D. Quality re-experiments

### D.3 RM3 re-swept with the background-smoothing fix — **SHIP (fusion)**

Old sweep (buggy scorer): coarse best 0.694, RSJ best 0.710 → "rejected".
Fixed scorer, same grids (`scripts/phase2_rm3_sweep.py`):

| stage | best full-dev nDCG@10 | grid CV mean dNDCG | pos-frac |
|---|---:|---:|---:|
| coarse (F/M/λ/μ/T) | 0.7208 (−0.0106) | −0.018 | 0.44 |
| RSJ (+ idf_weight + min_support) | 0.7292 (−0.0022) | −0.027 | 0.24 |
| fine (864 configs) | 0.7317 (+0.0003) | −0.025 | 0.24 |

RM3 **alone** still doesn't beat the shipped PRF (grid-CV negative), but
it's now *competitive* rather than broken, and its per-topic errors are
**complementary** — RRF fusion (`scripts/codex_fusion.py`):

| w (RM3 arm; PRF arm = 1.0) | nDCG@10 | MAP@10 |
|---:|---:|---:|
| 0.0 | 0.7314 | 0.0181 |
| 0.5 | 0.7387 | 0.0190 |
| **0.6** | **0.7427** | **0.0192** |
| 0.7 | 0.7422 | 0.0191 |
| 1.0 | 0.7410 | 0.0190 |

`scripts/codex_fusion2.py` — RRF beats z-score and near-tie; result holds
across 3 RM3 configs and c ∈ {40,60,80}. **Repeated nested topic CV**
(5 seeds × 5 folds, w chosen on train folds): mean dNDCG **+0.0087**,
median +0.0052, min-fold −0.042, **pos-frac 0.72**; dMAP +0.0010,
pos-frac 0.72–0.80. Single ship-config CV (no selection): mean **+0.0113**,
median +0.0058, pos-frac **0.76**, bootstrap P(Δ>0) **0.85**.
w=0.6 picked on 24/25 folds.

Per-topic (w=0.6): 23 up / 9 same / 18 down. Biggest gains on mediocre
topics (16 +0.19, 47 +0.17, 29 +0.15, 9 +0.13, 5 +0.10); biggest losses
where PRF was already near-perfect (38 −0.21 [PRF was 1.000], 35 −0.10,
18 −0.10, 37 −0.10). The −1-graded qrels docs are **not** involved.

**SHIPPED** in `submission/retrieve.py`: `retrieve()` = RRF of
`prf_score`(F60/M20/w0.25) ⊕ `rm3_score`(F50/M15/idf_weight0.5/λ0.5/
min_support0.15/μ1000), fusion w=0.6, c=60, depth 100, done in Python
(both arms are C++). Full harness: nDCG@10 **0.7427**, MAP@10 **0.0192**,
P@10 0.824. 73 tests pass. Classification: **BUG-FOUND → SHIP**.

Cost: mean query latency 5.4 → **10.2 ms** (rigorous 30× benchmark,
`runs/codex_audit/fusion_latency_30x.json`). Latency optimisation in §E.

### D.1 QLD sanity sweep — **GENUINE-NEGATIVE**
`scripts/phase2_eval` mu × pool grid: mu=500 → 0.599, mu=1500 → 0.528,
mu=3000 → 0.489 — every setting far below plain BM25 (0.669), pool-invariant
(100/300/1000 identical to 3 dp). Oracle-verified (B.1) — no bug. QLD-vs-PRF
per-topic nDCG correlation **0.72** (highly correlated → fusion can't help).
Dirichlet QL's `1/(dl+μ)` length term dominates once the pool is
coverage-homogeneous; this is inherent QL behaviour, not an implementation
error. Closed.

### D.2 DPH re-confirm — **GENUINE-NEGATIVE** (edge bug fixed, corpus result unchanged)
Full-corpus nDCG@10 **0.6332** (pool 100/300/1000 identical), all finite
with the `f>=dl` guard. RRF(PRF ⊕ DPH) ≤ 0.7231 at every weight — DPH is
both weaker and too correlated. Closed.

### D.4 SDM feature-scale audit — **GENUINE-NEGATIVE** (README hypothesis disproven)
README §8.2 argued the prior lambda sweep was meaningless because SDM
components were on a different scale from the base score. Re-tested with
**RRF fusion** (rank-based → scale-invariant by construction): PRF ⊕
SDM-reranked-pool, `λ_ordered ∈ {0.02…0.2}`, RRF w ∈ {0.3,0.5,0.7} — best
is **+0.0002** (noise), most combos negative. Adding SDM as a 3rd RRF arm
to the shipped PRF ⊕ RM3 fusion **monotonically hurts** (0.7427 → 0.739 →
0.736). Proximity/phrase evidence genuinely does not help on this dev set,
regardless of scaling. No positions codec built. Closed.

### D.5 canonical compound normalization — **HYPOTHESIS-MISMATCH → GENUINE-NEGATIVE**

README §7 argued the prior compound experiment "did not test canonical
equivalence" (it added `#covid19` for `COVID-19` but not `COVID19`).
Coverage measurement (`data/full`, 40k docs):

| form | hyphenated (`COVID-19`) | bare (`COVID19`) |
|---|---:|---:|
| `covid19` | **8,031** | 62 |
| `sarscov2` | 65 | 1 |

The dominant surface form in the corpus **and** every dev query is the
hyphenated one, which `emit_compounds` *already* canonicalises to
`#covid19`. Adding the bare-form rule collapses <1% more matches. And
compound tokens hurt regardless — in the shipped PRF2 ⊕ RM3 fusion,
switching to the compound analyzer drops nDCG@10 **0.7501 → 0.7249**,
because `#followup / #longterm / #metaanalysis / #crosssectional / …`
inject a noisy parallel vocabulary of common English hyphenations. The
canonical-equivalence hypothesis is real but already satisfied for the
case that matters; the feature still fails. Not shipped.

### D.6 document-feature LTR — **GENUINE-NEGATIVE**

README §9: test *document-level* features, not just model-score fusion.
`codex_fusion2.py` near-tie reranking (PRF order kept, RM3 breaks ties
within a relative-score margin): CV median +0.003 but min-fold −0.079 —
noisier than RRF, rejected. Adding a 3rd RRF arm (plain BM25) to the
shipped PRF2 ⊕ RM3 fusion monotonically hurts (0.7501 → 0.746 → 0.737 as
w₃ rises). The 2-arm fusion is at the sweet spot; more capacity =
overfitting on 50 topics (the same lesson as the Phase-2 coordinate-ascent
LTR). A full per-doc feature vector (coverage / matched-IDF stats /
dl-ratio) needs a per-doc-id C++ accessor that isn't bound; given the
consistent negative from every lower-capacity variant, not pursued.

### D.7 prf2 in the fusion — **SHIP (replaces the D.3 prf arm)**

`prf2_score` (heuristic PRF + `1/(rank_c+rank)` feedback-doc weighting +
`1+ln tf` damping) was "rejected alone" in Phase 2 as a narrow unstable
+0.0098 peak. **In the fusion its instability is complemented by RM3 and
its higher ceiling shows through** — and this was missed because the prior
work never fused prf2:

| arm 1 | ⊕ RM3, full-dev nDCG@10 | CV mean dNDCG | pos-frac | bootstrap |
|---|---:|---:|---:|---:|
| prf (D.3, shipped) | 0.7427 (+0.0113) | +0.0113 | 0.76 | 0.85 |
| **prf2 (D.7)** | **0.7501 (+0.0187)** | **+0.0156** | **0.80–0.84** | **0.95** |

Robust across prf2 configs (prf2a +0.0176 / prf2b +0.0168) and fusion
weight; w=0.4 CV-picked on 17/25 folds, 0.5 on 7/25. Per-topic (w=0.4):
28 up / 7 same / 15 down; worst = topic 28 (−0.21, the one topic prf2
always regresses — "hydroxychloroquine value").

**SHIPPED** `submission/retrieve.py`: `retrieve()` = RRF(
`prf2_score`(F60/M30/w0.20/support0.20/rank_weight/rank_c10/tf_in_doc,
`rescore_pool=500`) ⊕ `rm3_score`(F50/M15/idf_weight0.5/λ0.5/support0.15/
μ1000, `rescore_pool=500`) ) with w=0.4, c=60, depth 100.

Full harness: **nDCG@10 0.7501, MAP@10 0.0195, P@10 0.822**, MRR 0.9367.
Provisional score 0.5138 → **0.5270 (+0.0132)**. 73 tests pass.
Latency (30× benchmark, both arms pooled): **5.56 ms** median-rep-mean,
p95 7.13 — back to the pre-fusion 5.40 ms. Classification: **BUG-FOUND +
HYPOTHESIS-MISMATCH → SHIP** (the "prf2 too unstable" call was correct
*for prf2 alone*, wrong for prf2 in a fusion).

## E. Query-latency profile

Rigorous warm-cache 30× benchmark (`scripts/codex_benchmark.py`, shuffled
order per rep, `runs/codex_audit/*_latency_30x.json`), median-repetition-mean:

| config | nDCG@10 | median-rep-mean ms | p95 ms |
|---|---:|---:|---:|
| shipped PRF (pre-fusion, commit 4208588) | 0.7314 | 5.40 | 7.11 |
| + PRF ⊕ RM3 fusion (full RM3) | 0.7427 | 10.23 | 12.47 |
| **+ RM3 `rescore_pool=500`** (shipped) | **0.7427** | **7.41** | **8.85** |

### E.1 — RM3 pooled final re-score  — **SHIP**

RM3's cost is two full postings scans (first-pass BM25 + expansion-term
re-score). `rescore_pool=500`: the expansion re-score scores only the
first-pass BM25 top-500 through the forward index (`weighted_bm25_pool`,
exact BM25 arithmetic, same tie-break). **The shipped top-10 is
byte-identical for every dev query** to full-RM3 fusion (per-query nDCG
diff = 0), so this is a pure latency win: RM3 5.40 → 2.79 ms, fusion
10.23 → 7.41 ms. The omitted docs barely matched the original query and
RM3 would not rank them into the top-10.

### E.2 — L1 component profile (`scripts/codex_latency_profile.py`, 25×)

| component | median ms/query |
|---|---:|
| analyze | 0.004 |
| BM25 first-pass k=200 | 0.95 |
| prf2 arm (pooled) | 2.78 |
| rm3 arm (pooled) | 2.58 |
| **full `retrieve()` fusion** | **5.50** |
| (both arms, *un*pooled) | 10.65 |

Pooled final re-score (E.1) already recovered **5.15 ms**. The shipped
5.35–5.50 ms is *at or below* the pre-fusion PRF baseline (5.40 ms) —
the −47 % smaller `postings.bin` loads faster and offsets the second arm.

**Not pursued *at audit time*** — *shared first-pass BM25* and *CSR
forward index* were both later shipped in the post-audit endgame
(section H): the combined `prf2_rm3_fusion_score` shares the passes while
staying byte-equal to the separate `prf2_score`/`rm3_score` (asserted per
topic), and CSR turned out to be a bigger win than estimated. Query
latency 5.60 → 2.19 ms. *MaxScore* stays rejected (Phase 2: slower here +
fp tie-break drift).

## F. Build-time profile

3× median build (`build_from_path` + `save`, cold dir each time):
**~18.5 s build + ~0.7 s save**. At audit time no build work was done
(§33 rated it last). It was later made a first-class target in the
post-audit endgame — see **section I** (StemCache + deterministic
4-worker build + fast file read → ~6.5 s in the harness, index
byte-identical).

## G. Final ship / reject table

### Shipped this audit (branch `codex-audit`)

| # | change | effect | evidence |
|---|---|---|---|
| — | **Codex RM3 background-smoothing fix** | RM3 alone 0.69 → 0.73 | oracle test `test_phase2_math_audit` |
| D.3/D.7 | **`retrieve()` = RRF(PRF2 ⊕ RM3)**, w=0.4 | nDCG@10 **0.7314 → 0.7501** (+0.0187), MAP@10 0.0181 → 0.0195, P@10 0.806 → 0.822 | nested CV mean +0.0187 median +0.0174 pos-frac 0.84; bootstrap 0.95; `codex_fusion*.py` |
| E.1 | RM3/PRF2 `rescore_pool=500` | fusion latency 10.6 → 5.5 ms, top-10 identical | 30× benchmark, per-query nDCG diff = 0 |
| C1 | postings cross-block first-doc deltas (Codex) | −154 KB | equivalence tests |
| C2 | 1-byte block header + all-`tf=1` mask omission | −184 KB | equivalence tests |
| C3 | base-alphabet external-ID packing | docids −471 KB | equivalence tests |
| C5 | PForDelta patched gap blocks | −1.25 MB | equivalence tests |
| C6 | per-block sparse tf-exception list | −98 KB | equivalence tests |
| DPH | `f≥dl` NaN guard (Codex) | edge-case correctness | oracle tests |

**Net (audit): nDCG@10 0.7314 → 0.7501, MAP@10 0.0181 → 0.0195, index
32,226,981 → 16,887,659 B (−47.6 %), query 5.40 → 5.35 ms, build ~18.5 s
(unchanged).** Provisional score 0.5138 → 0.5270.

**Net (audit + post-audit endgame H/I):** quality and index size as
above; **query latency 5.35 → 2.19 ms** (§H, ranking byte-identical);
**index build ~18 → ~6.5 s** (§I, index byte-identical). Workstreams C
(four more quality experiments) and D (15.5 MB compression) both
concluded NEGATIVE / not reachable — see §J, §K.

### Audited and confirmed GENUINE-NEGATIVE (correctly implemented)

| lever | result | classification |
|---|---|---|
| QLD reranker | 0.53–0.60, oracle-verified, 0.72 corr. with PRF | GENUINE-NEGATIVE |
| DPH reranker | 0.63, oracle-verified (NaN edge fixed) | GENUINE-NEGATIVE |
| SDM proximity | hurts at any weight, even via scale-free RRF | GENUINE-NEGATIVE (README scale hypothesis disproven) |
| compound analyzer | −0.025, canonical unification already satisfied for the dominant hyphenated form | HYPOTHESIS-MISMATCH → GENUINE-NEGATIVE |
| document-feature LTR | near-tie + 3rd-arm both fail; 2-arm fusion is the sweet spot | GENUINE-NEGATIVE |
| textbook RM3 / Bo1 alone | still below baseline after the fix | GENUINE-NEGATIVE |

### Harness finding (not ours to fix)

`harness/leaderboard.py::efficiency_modifier` returns < −0.10 for
`ratio ≥ 2` (clamp applied before the `*2−1` remap). Slow side unbounded,
fast side correctly capped at +0.10. Grading reference code — not
modified. Practical effect: stay faster than the class median (we are, by
a wide margin at 5.35 ms); no bonus for being > ~2× faster.

### Not done

- Compression C4/C7/C8/C9 — each < 300 KB, no size-score-bucket change.
- Arithmetic tf coder — ~500 KB but a branchy hot decode path, no bucket change.
- Full per-doc-feature LTR — needs an unbound per-doc-id accessor; every
  lower-capacity variant is a consistent negative.
- prf2 stand-alone drift gate — prf2 now ships *inside* the fusion where
  RM3 already complements its drift; a separate gate is moot.

---

## H. Post-audit endgame — efficiency (ranking-invariant)

The audit's E.2 "not pursued" list (shared first-pass BM25, CSR forward
index) was re-opened as an explicit efficiency workstream now that
build-time and query-latency both feed the leaderboard modifier. Every
change here is byte-for-byte ranking-invariant — `ranking_sha256`
`e10e36ef…` unchanged, full-harness `.trec` identical to
`runs/codex_audit/c6_full.trec`, nDCG@10 0.7501 / MAP@10 0.0195 unchanged.

### H.1 Shared-work PRF2 ⊕ RM3 fusion pass — **SHIP**

`custom_scorer.cpp::prf2_rm3_fusion_score()` runs the analyze, the
first-pass BM25 + `partial_sort` feedback set, the feedback-doc forward
scan and the 500-doc re-score-pool traversal **once**, returning both
depth-100 rankings; `retrieve()` keeps the identical Python `_rrf_fuse`.
The separate `prf2_score` / `rm3_score` stay for the ablations and are
asserted byte-equal to the combined arms on every dev topic
(`tests/test_retrieve_fusion.py`). Also swapped the per-query
`unordered_map<term_id,double>` weight lookup in the pool re-score
(≈30 K probes/query) for a dense generation-stamped array
(`TermWeightScratch`), and skip the `tf*k1p1 / tf+Kd` arithmetic for the
~80 % of forward terms in neither weight set.

### H.2 CSR forward index — **SHIP**

`ensure_forward_index()` built `vector<vector<pair>>` (N tiny heap
allocations). Replaced with CSR: one `uint64` offsets array + one
contiguous `(term_id, tf)` buffer, filled by count / prefix-sum / scatter
in term-id order (row order preserved, so simhash and every feedback/pool
scan are unchanged). `forward_terms()` returns a `{begin,end}` span; call
sites keep their range-for.

| stage (codex_benchmark 30×, median-rep-mean) | ms | p95 ms |
|---|---:|---:|
| audit baseline (two separate arm calls) | 5.60 | 7.6 |
| + H.1 shared passes | 4.05 | — |
| + H.1 dense weight lookup | 3.10 | 4.3 |
| + H.2 CSR forward index | 2.32 | 3.0 |
| + skip non-weight-set arithmetic | **2.19** | **2.8** |

**Net query latency 5.60 → 2.19 ms (−61 %)**, ranking byte-identical.

Precompute of `(tf·(k1+1))/(tf+Kd)` per forward entry at load — **not
shipped**: forces `w·(num/den)` in place of `(w·num)/den` (a float
re-association that changes the ranking) for a sub-0.05 ms gain (num/den
now computed only for the ~30 hits/doc) at ~32 MB extra resident.

## I. Post-audit endgame — build time (ranking-invariant)

Profiled `build_from_path()` on the full dev corpus (171 332 docs,
19.4 M tokens): Porter stemming inside `tokenize()` was 65 %,
`std::getline` 20 %, all single-threaded. Three changes, byte-identical
index (docids/doclen/meta/postings/terms hashes; identical across
1/2/3/4/8 workers and repeat runs — `tests/test_build_parallel.py`):

1. **`StemCache`** — surface-form → stem memo threaded through
   `tokenize()` from the build path only (~100× more tokens stemmed than
   distinct surface forms). tokenize 13.1 → 5.0 s.
2. **Deterministic N-worker build** — slurp corpus, split into contiguous
   doc-id ranges, tokenize+accumulate each on its own `std::thread` into a
   shard with GLOBAL doc ids, concatenate shards in range order (every
   term's list globally ascending, no sort, no scheduling dependence).
   `min(4, hardware_concurrency)`; `SPIDX_BUILD_THREADS` overrides;
   < 2000 docs stays serial. `setup.py` `-pthread` on non-Windows.
3. **Whole-file read + hand split on `\n`** — read 3.0 → 0.9 s.

Opt-in `SPIDX_BUILD_PROFILE=1` per-phase profiler → stderr.

| | full-harness "Index build time" |
|---|---:|
| audit baseline | ~18 s |
| + StemCache (1 worker) | ~11 s |
| + 4 workers + fast read | **~5 s** |

**Net build time ~18 → ~5 s (−72 %)**, index byte-identical.

### I.1 Bounded build memory (whole-file read → mmap + `string_view`)

The fast-read step above slurped the corpus into a `std::string` **and**
copied it again into a `vector<string>` of lines; those plus the 4 shard
maps put peak `build_index()` RSS at **~3.1× corpus** (624 MB for
TREC-COVID at 4 workers) — a problem for a held-out corpus several times
larger.

Fixed: `mmap` the corpus (POSIX; `SPIDX_NO_MMAP` / any mmap failure →
one heap read), index non-blank lines as `(offset,length)` spans
(16 B/doc, **not** a per-line copy), workers touch the bytes only through
`std::string_view`, and the corpus + span index are `release()`d before
the shard merge; each shard's containers are freed as they drain.
`parse_json_string` / `find_field_value_start` now take `string_view`.

| corpus (× TREC-COVID) | docs | index | **peak build RSS (4 workers, isolated proc)** |
|---:|---:|---:|---:|
| 1× (199 MB) | 171 K | 16.9 MB | 624 → **425 MB** (2.1×) |
| 3× (598 MB) | 514 K | 48.7 MB | **1.09 GB** (1.8×) |
| 6× (1.20 GB) | 1.03 M | 96.1 MB | **2.05 GB** (1.7×) |

Linear fit (`scripts/codex_build_report.py scale`): **peak RSS ≈ 1.63 ×
corpus_MB + 100 MB** → ~1.8 GB at 5×, ~3.4 GB at 10×, ~6.6 GB at a 4 GB
corpus (~20×). Comfortably under 8 GB for any corpus this assignment
could plausibly use — the held-out set is the same CORD-19 collection, a
different *topic* set, so real peak is ~425 MB. (If a corpus > ~4.5 GB
ever appeared, `madvise(MADV_DONTNEED)` on consumed mmap regions +
streaming shards would drop the slope toward 1×.) mmap and heap-read
paths give a byte-identical index (`tests/test_build_parallel.py`).

## J. Post-audit endgame — four quality experiments vs the 0.7501 fusion

`submission/cpp/custom_scorer.cpp::feedback_lab_score` (opt-in, not in
`retrieve.py`) + `scripts/codex_quality_c.py`. Each expansion method run
over a param grid, judged standalone **and** by complementarity — 2-arm
RRF (shipped-fusion ⊕ method) and 3-arm RRF (prf2 ⊕ rm3 ⊕ method), fusion
weight chosen inside training folds — under repeated nested topic CV
(5 seeds × 5 folds) vs the **0.7501** fused baseline (not the 0.7314 PRF).

| experiment | standalone CV mean ΔnDCG | best fused CV mean / median / min-fold / pos | verdict |
|---|---:|---|---|
| 1 — 2nd-round feedback, fused seed | −0.0176 | 2-arm −0.0112 / −0.0064 / −0.052 / 0.16 | **GENUINE-NEGATIVE** |
| 2 — PRF2/RM3 consensus expansion | −0.0514 | 2-arm +0.0003 / −0.0004 / −0.0057 / **0.48** | **GENUINE-NEGATIVE** |
| 3 — Rocchio + pseudo-negatives | −0.0482 | 2-arm −0.0034 / −0.0035 / −0.015 / 0.24 | **GENUINE-NEGATIVE** |
| 4 — KL-divergence term selection | −0.0406 | 2-arm −0.0027 / −0.0009 / −0.018 / 0.40 | **GENUINE-NEGATIVE** |

Every method is a standalone regression of 1.2–5.1 nDCG points; none
survives fusion. Exp 2's 2-arm number (+0.0003 mean, −0.0004 median,
0.48 positive-fold, negative worst fold, CV picks weight 0.3 = "add
almost nothing") is centred on zero — noise, well under the §39 bar
(pos ≥ 0.6, mean > 0, full-dev ≥ +0.010).

One real sub-result: seeding the feedback set from the fused ranking
(`seed_mode=1`) beats BM25-seeded PRF standalone at every setting
(method 0, F=50: −0.0057 vs −0.0193) — the fused top-50 is a cleaner
pseudo-relevant set — but still below the fusion it is seeded from, so
not shippable. Confirms the audit's G-table conclusion: **the 2-arm
fusion is the operating point; a third signal or a richer expansion does
not clear it on this 50-topic set.** `feedback_lab_score` stays in the
tree (opt-in, zero cost when unused) for the report ablation.

## K. Post-audit endgame — compression to 15–15.5 MB: NOT REACHABLE

Target: 16.89 MB → 15–15.5 MB via "exact-cost hybrid Elias–Fano/PFor
selection, adaptive block sizes, tighter TF/exception coding." Ran an
offline headroom simulator (`scripts/codex_compression_sim.py`): decode
every term's doc-id list from the saved v5 index, then price every
proposed codec **without changing the format**.

postings.bin = 14.80 MB = 87.6% of the index (docids 0.90, terms 0.99,
doclen 0.20). 12.18 M postings; 79.8% of them in the 1929 densest terms.

| component | current | information-theoretic floor | headroom |
|---|---:|---:|---:|
| doc-id gaps (PForDelta blk128) | 11.92 MB | Elias–Fano ~11.66 MB | **0.26 MB** |
| … + best-of(PFor,EF) + df-adaptive blocks (256/512) | | 11.56 MB | **0.37 MB** |
| tf "is > 1" flags (per-block mask/sparse) | 1.378 MB | binary entropy H(0.726) 1.290 MB | **0.088 MB** |
| tf exception values (fixed-width `tf−2`) | 1.310 MB | `tf−2` distribution entropy 0.876 MB | 0.43 MB (needs a Golomb/γ code) |
| tf-width bytes | 0.156 MB | (fewer with bigger blocks) | ~0.05 MB |

**Best case, stacking every lever: 16.89 − 0.37 − 0.09 − 0.43 − 0.05 ≈
15.95 MB — still above the 15.5 MB target.** And the two largest pieces
(EF/PFor hybrid + a variable-length tf-value code) are precisely the
"branchy hot decode path" the audit already classified *Not done*, and
each adds cost to `save()` — the build-time metric §I just cut 64%.

The v5 codec is within **~3 %** of the Elias–Fano entropy floor on doc-id
gaps and **~6 %** of binary entropy on tf flags; PForDelta's per-block
cost model (C5) and the per-block mask-vs-sparse choice (C6) are already
doing the work Elias–Fano would. docids.bin (0.90 MB) is at the
log₂(36⁸)=41.4-bit floor for 8-char base-36 ids (C3).

Per the workstream's own stop rule — *"Stop if additional compression
hurts build/query efficiency enough to reduce estimated total leaderboard
score"* — and the audit's §39 materiality bar (a change under ~300 KB
does not move the class-relative, bucketed size score), **nothing shipped
in K.** The index stays at 16,887,659 B, already under the size threshold
with margin (audit §C / G).

## L. Final clean-room validation (pre-merge)

Fresh `python3.12 -m venv` → `pip install -r requirements.txt` (no cached
wheels) → `cd submission && python setup.py build_ext --inplace` (no
cached `.so`), on **Ubuntu 24.04.1 / GCC 13.3.0 / Python 3.12.3 / glibc
2.39** — matching the assignment's stated grading machine. (Docker
itself was unavailable in the work environment; this venv reproduces the
Dockerfile's build steps on the same toolchain.)

- **Linked libraries** (`ldd submission/_core*.so`): `libstdc++`,
  `libm`, `libgcc_s`, `libc`, `ld-linux` only — no undeclared / unusual
  libraries. Compile flags: `-O2 -Wall -fPIC -fvisibility=hidden
  -std=c++17 -pthread` — **no `-march=native`, no AVX/BMI intrinsics**
  (`__builtin_popcountll` in the non-shipped SimHash path lowers to a
  libgcc call on baseline x86-64). `-pthread` on glibc ≥ 2.34 links
  nothing extra (pthread is in libc).
- **Worker count**: default `min(4, hardware_concurrency())` → **4** on
  this 14-core box (verified via `SPIDX_BUILD_PROFILE`); the held-out
  grader has 4 cores. `SPIDX_BUILD_THREADS` overrides; < 2000 docs serial.
- **Determinism**: 3 consecutive `build_index()` runs → identical index
  hash; identical across 1/2/4/8 workers and mmap vs `SPIDX_NO_MMAP`.
- **Grader-exact flow** (`harness.run_harness` = `build_index()` in one
  process, then `load_index()` + `retrieve()` in a second): nDCG@10
  **0.7501**, MAP@10 **0.0195**, MRR 0.9367, P@10 0.822.
- **Tests**: 84 passed, 1 skipped; `PHASE2_FULL_CORPUS_TEST=1`
  compression-equivalence + parallel-build + mmap-fallback: 10 passed.

### Final report metrics (`scripts/codex_build_report.py`)

| | value |
|---|---|
| index size | 16,887,659 B (16.89 MB) |
| `build_index()` wall | ~4–5 s (4 workers) |
| **`build_index()` peak RSS** | **425 MB** (2.1× corpus); ≈ 1.63 × corpus_MB + 100 MB, < 8 GB to a ~4.5 GB corpus |
| `load_index()` wall | ~0.6 s |
| query latency (30×50, in-process) | mean 2.2 ms · **p50 2.2 · p95 2.85 · p99 3.4** · max 3.9 ms |
| query-process steady RSS | ~260 MB |
| full-harness "Mean query latency" | ~2.5–3 ms (adds the harness's per-query bookkeeping) |
