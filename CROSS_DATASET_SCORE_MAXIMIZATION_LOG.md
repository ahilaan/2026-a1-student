# Cross-Dataset Score Maximization Log

Plan: `CLAUDE_CROSS_DATASET_SCORE_MAXIMIZATION_ENDGAME.md`. Strategic shift:
stop protecting TREC-COVID at all costs; maximize **expected score on an
unknown private evaluator that appears sparse / ad-hoc (Robust04-like)**,
while keeping the index/build/latency systems lead. Treat ranking as a
low-cost portfolio-selection problem over already-computed BM25 / PRF2* /
adaptive-RM3 rankings.

Baseline: `crossdataset-score-baseline` = git `572999b` (P3 shipped;
`student-generalized` branch marks this state). No production code changed
yet — `student` still == the generalized ranker.

## Status

| Phase | State |
|---|---|
| A — ranker portfolio (A0–A6) | DONE (§B) — BM25-only not proxy-competitive; a BM25 arm helps |
| B — cross-domain BM25 `k1/b` retune | DONE (§C) — `k1=1.8, b=0.6` shifts the whole fusion toward sparse (+0.004 proxy, free) |
| C — fixed 3-arm fusion weight search | DONE (§D) |
| B+C combined (retuned BM25 + 3-arm) | DONE (§E) — **the chosen candidate** |
| E — RRF `c`/`depth` | DONE (§F) — not a lever; keep `c=60`, `depth=100` |
| D/F/H — PRF2-arm reg / expansion cap / analyzer | not pursued (§G) — Case A met |
| G — cross-domain LTR | not built (§G) — fixed mixture already clears the stop rule; LTR is the fallback |
| J — systems benchmark | DONE (§J) — index/build/latency unchanged |
| Decision / branches | DONE (§L) — `student-competition` shipped, `student-generalized` kept |

## Method

`scripts/generalization/portfolio.py`. Stage `cache`: per dataset/query,
retrieve and store the top-200 doc-ID lists for BM25, PRF2 (frozen arm),
PRF2\* (shipped P3 arm, `p_cov_gamma=0.25`) and adaptive RM3 — one fusion
call + one `bm25_score` call per query, `k1/b`-parameterised. Stage `eval`:
pure rank-list RRF arithmetic over the cache — the A0–A6 portfolio, the
99-point arm-weight grid, `c/depth` — no retrieval. `bm25sweep` /
`fullsweep`: re-retrieve per `(k1,b)`.

**Competition proxy** (plan §7, comparison only, not "truth"): weighted mean
nDCG@10 with TREC 0.20, Touché 0.20, FiQA 0.20, SciFact 0.15, SCIDOCS 0.10,
NFCorpus 0.05, ArguAna 0.05, Quora 0.05 — encodes "the private evaluator is
likelier to resemble sparse ad-hoc retrieval than dense TREC-COVID."
Reported alongside mean / worst domain Δ vs BM25 and catastrophic-query
counts (Δ≤−0.20 vs BM25, summed over the 8 collections).

## A. Frozen baseline (current production = `student` HEAD, P3 shipped)

| Dataset | BM25 | PRF2\* | adaptive RM3 | current fusion (A3) | fusion−BM25 |
|---|---:|---:|---:|---:|---:|
| TREC-COVID | 0.6685 | 0.7363 | 0.7309 | **0.7473** | +0.0788 |
| Touché v2 | 0.3754 | 0.4125 | 0.4112 | **0.4196** | +0.0442 |
| Quora | 0.7792 | 0.7758 | 0.7767 | 0.7759 | −0.0033 |
| SciFact | 0.6838 | 0.6655 | 0.6717 | 0.6664 | −0.0174 |
| FiQA | 0.2421 | 0.2169 | 0.2160 | 0.2234 | −0.0187 |
| NFCorpus | 0.3307 | 0.3295 | 0.3304 | 0.3321 | +0.0013 |
| ArguAna | 0.3499 | 0.3495 | 0.3063 | 0.3546 | +0.0047 |
| SCIDOCS | 0.1580 | 0.1533 | 0.1525 | 0.1538 | −0.0042 |

Current fusion: proxy Δ vs BM25 **+0.0180**, mean domain Δ +0.0107, worst
−0.0187 (FiQA), catastrophic queries 236. Absolute proxy ≈ 0.4666.

## B. Phase A — ranker portfolio (`runs/generalization/portfolio_A.json`)

RRF, `c=60`, `depth=100`, one global set.

| Candidate | TREC | Touché | SciFact | FiQA | SCIDOCS | proxy Δ | mean Δ | worst Δ | cat20 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A0 BM25 | 0.6685 | 0.3754 | 0.6838 | 0.2421 | 0.1580 | 0 | 0 | 0 | 0 |
| A1 PRF2\* | 0.7363 | 0.4125 | 0.6655 | 0.2169 | 0.1533 | +0.0125 | +0.0065 | −0.0252 | 223 |
| A2 adaptive RM3 | 0.7309 | 0.4112 | 0.6717 | 0.2160 | 0.1525 | +0.0097 | +0.0010 | −0.0436 | 435 |
| **A3 current** | 0.7473 | 0.4196 | 0.6664 | 0.2234 | 0.1538 | **+0.0180** | +0.0107 | −0.0187 | 236 |
| **A4 BM25⊕PRF2\*** | 0.7210 | 0.4166 | 0.6777 | 0.2331 | 0.1586 | +0.0162 | +0.0101 | **−0.0090** | **87** |
| A5 BM25⊕RM3 | 0.6847 | 0.3941 | 0.6829 | 0.2387 | 0.1588 | +0.0066 | +0.0048 | −0.0034 | 56 |
| **A6 BM25⊕PRF2\*⊕RM3** | 0.7175 | 0.4270 | 0.6777 | 0.2320 | 0.1563 | +0.0172 | +0.0109 | −0.0102 | 106 |
| A3raw (pre-P3 PRF2) | 0.7501 | 0.4178 | 0.6609 | 0.2190 | 0.1533 | +0.0163 | +0.0093 | −0.0231 | 251 |

**Findings.** (1) BM25-only is *not* a competition candidate on the proxy —
feedback genuinely helps Touché (+0.037) and TREC (+0.079). (2) Adding a
full-weight BM25 arm (A4/A6) nearly halves the FiQA/SciFact gap, pushes
SCIDOCS/NFCorpus above BM25, and cuts catastrophic queries from 236 to
87–106 — for a TREC cost of ~0.025–0.030 (down to ~0.72, at the edge of the
plan's "review" zone). (3) P3-modified PRF2\* beats the raw PRF2 arm inside
the fusion (A3 +0.0180 vs A3raw +0.0163; Touché 0.4196 vs 0.4178) — keep P3.
(4) RM3-only is the weakest arm and the most catastrophe-prone (cat20 435,
ArguAna collapse).

**Classification:** BM25-only GENUINE NEGATIVE as a standalone competition
candidate; the BM25-arm fusions (A4/A6) are the promising direction — refined
in §D.

## C. Phase B — cross-domain BM25 `k1/b` retune (`portfolio_fullsweep.json`)

Full pipeline (current 2-arm PRF2\*⊕RM3 fusion) re-run per `(k1,b)`.
`k1 ∈ {0.8..2.4}`, `b ∈ {0.3..0.9}`. Current `k2.4_b0.6` proxy 0.4665.

| `(k1,b)` | proxy | TREC | Touché | SciFact | FiQA | SCIDOCS | ArguAna |
|---|---:|---:|---:|---:|---:|---:|---:|
| **1.5 / 0.75** | **0.4708** | 0.7322 | 0.4301 | 0.6778 | 0.2347 | 0.1541 | 0.3734 |
| 1.8 / 0.6 | 0.4699 | 0.7362 | 0.4455 | 0.6706 | 0.2244 | 0.1525 | 0.3497 |
| 2.1 / 0.6 | 0.4695 | 0.7444 | 0.4366 | 0.6704 | 0.2213 | 0.1542 | 0.3531 |
| 1.5 / 0.6 | 0.4689 | 0.7323 | 0.4481 | 0.6713 | 0.2214 | 0.1507 | 0.3464 |
| **2.4 / 0.6 (current)** | 0.4665 | 0.7473 | 0.4196 | 0.6664 | 0.2234 | 0.1538 | 0.3546 |

**Finding.** The TREC-tuned `k1=2.4, b=0.6` is mildly sparse-adverse. Moving
to `k1≈1.5–1.8, b≈0.6–0.75` lifts Touché, SciFact, FiQA, SCIDOCS, ArguAna and
Quora simultaneously — proxy **+0.0043 for zero bytes / zero latency** — at a
TREC cost of ~0.011–0.015 (still ≥ 0.73). `k1=1.5,b=0.75` is the proxy
optimum; `k1=1.8,b=0.6` keeps Touché highest (0.4455) with TREC 0.7362.
**Classification: GENUINE IMPROVEMENT for the competition branch.** Combined
with a BM25 arm in §D.

## D. Phase C — fixed 3-arm fusion weight search (`portfolio_armgrid.json`)

`bm25 ∈ {0,.25,.5,.75,1}`, `prf2p3 ∈ {0,.25,.5,.75,1}`, `rm3 ∈ {0,.2,.4,.6}`,
99 points, `k1/b` = current, `c=60`, `depth=100`. Feasibility filter: TREC ≥
0.73, Quora Δ ≥ −0.006 vs BM25, ArguAna/NFCorpus Δ ≥ −0.008.

Refined finalists (`portfolio_finalists.json`), Δ vs BM25:

| candidate | TREC | Touché | SciFact | FiQA | SCIDOCS | proxy Δ | mean Δ | worst Δ | cat20 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A3 current | 0.7473 | 0.4196 | −0.0174 | −0.0187 | −0.0042 | +0.0180 | +0.0107 | −0.0187 | 236 |
| **b0.4 · p3 1.0 · r0.6** | 0.7362 | 0.4348 | −0.0116 | −0.0118 | −0.0011 | **+0.0213** | **+0.0132** | −0.0118 | 167 |
| b0.5 · p3 1.0 · r0.6 | 0.7328 | 0.4360 | −0.0104 | −0.0122 | −0.0020 | +0.0210 | +0.0129 | −0.0122 | 153 |
| b0.5 · raw 1.0 · r0.6 | 0.7350 | 0.4307 | −0.0109 | −0.0121 | −0.0023 | +0.0202 | +0.0125 | −0.0121 | 157 |
| b0.6 · p3 1.0 · r0.6 | 0.7326 | 0.4308 | −0.0109 | −0.0115 | −0.0022 | +0.0199 | +0.0124 | −0.0116 | 147 |

**Finding.** A BM25 arm at weight **≈0.4–0.5** (PRF2\*=1.0, RM3=0.6) is the
sweet spot: proxy Δ +0.021 (vs current +0.018), Touché **+0.015 vs current**,
every sparse domain within ~0.012 of BM25 (was ~0.019), catastrophic queries
236 → 150–170, for a TREC cost of −0.011 to −0.015 (0.736–0.733, inside the
plan's 0.73–0.745 target). RM3 at 0.6 (up from 0.4) helps slightly. P3\* > raw
PRF2 here too.

## F. Phase E — RRF `c` / `depth` (`portfolio_cdepth_*.json`)

`c ∈ {20,40,60,100}` × `depth ∈ {50,100,200}` on the finalists. Proxy Δ
varies < 0.002 across the whole grid for every candidate; `c=60, depth=100`
(the current default) is within noise of the best. **Not a lever — keep
`c=60, depth=100`.**

## E. Phase B+C combined — retuned BM25 + 3-arm fusion (the finalist)

Caches rebuilt at `k1 ∈ {1.6, 1.8, 2.0}, b=0.6` (`portfolio_fine_k1.8_b0.6.json`
etc.); the 99-point arm grid re-run on each. **`k1=1.8, b=0.6` dominates** —
per-`k1` best feasible proxy: `k1.6` 0.4717, **`k1.8` 0.4746**, `k2.0` 0.4733.
The plateau is very flat: everything with `BM25 ∈ [0.2,0.4]`, `PRF2* ∈
[0.9,1.0]`, `RM3 ∈ [0.6,0.7]` scores proxy 0.4739–0.4746 (current 0.4665).

**Chosen `student-competition` config:**

```
BM25  k1 = 1.8,  b = 0.6
fusion: RRF( BM25 0.30, PRF2* 1.00, RM3 0.65 ),  c = 60,  depth = 100
```

vs current production. **End-to-end `submission.retrieve.retrieve()` on this
branch reproduces the portfolio-cache prediction exactly** (`tmp/e2e_eval.py`,
8 collections):

| Dataset | current prod | **competition** | comp − current | comp − BM25 (k1.8) | MAP@10 cur→comp |
|---|---:|---:|---:|---:|---:|
| TREC-COVID | 0.7473 | 0.7409 | **−0.0064** | +0.0785 | 0.0195 → 0.0195 |
| Touché v2 | 0.4196 | **0.4509** | **+0.0313** | +0.0727 | 0.169 → 0.183 |
| Quora | 0.7759 | 0.7801 | +0.0042 | −0.0033 | 0.730 → 0.731 |
| SciFact | 0.6664 | 0.6775 | **+0.0111** | −0.0059 | 0.611 → 0.626 |
| FiQA | 0.2234 | 0.2301 | **+0.0067** | −0.0196 | 0.165 → 0.171 |
| NFCorpus | 0.3321 | 0.3310 | −0.0011 | +0.0003 | 0.121 → 0.122 |
| ArguAna | 0.3546 | 0.3496 | −0.0050 | +0.0001 | 0.228 → 0.227 |
| SCIDOCS | 0.1538 | 0.1535 | −0.0003 | −0.0045 | 0.089 → 0.090 |

Absolute weighted proxy **0.4744 vs 0.4665** (**+0.0079**); mean domain Δ vs
BM25 +0.0148 (current +0.0107); catastrophic queries (Δ≤−0.20, 8 collections)
**236 → 236** (unchanged). Every proxy-basket domain except TREC improves or
holds; TREC −0.0064 is well inside the plan's 0.73–0.745 target. ArguAna
−0.0050 and SCIDOCS ~flat are the only soft spots.

**Classification: GENUINE IMPROVEMENT for the competition regime — SHIP to
`student-competition`** (plan §46 Case A: substantially better proxy, TREC ≥
0.73, systems unchanged).

## F. Phase E — RRF `c` / `depth` (`portfolio_cd2_*` grid, discarded)

`c ∈ {40,60,100}` × `depth ∈ {60,100,150}` on the finalists. Proxy varies
< 0.001 across the whole grid; `c=40` is ~0.0002 better than `c=60`, within
noise. **Keep `c=60, depth=100`** (the production default) — no lever.

## G. Phases D / F / H — not pursued (Case A met)

- **§19 PRF2-arm BM25 rank regularization** (`p_bm25_reg_beta`): already
  implemented and classified GENUINE NEGATIVE in `FINAL_PRF2_ROBUSTNESS_LOG.md
  §C` (the TREC-safe β is inert, the effective β breaks the guardrail). In
  this competition frame an *explicit* BM25 arm in the outer RRF subsumes it
  and is simpler — §E already does this.
- **§20 per-document PRF2 expansion cap** (`p_exp_cap_rho`): conclusively
  GENUINE NEGATIVE, `FINAL_PRF2_ROBUSTNESS_LOG.md §B`. Not re-run.
- **§21 cross-domain LTR**: the fixed 3-arm mixture already closes SciFact
  (comp −0.006 vs BM25, was −0.017) and moves FiQA/Touché materially; per the
  plan's stop rule (§30, §46 Case A) a strong simple candidate has emerged,
  so the higher-capacity, overfit-prone LTR (§25: "reject if unstable across
  LODO folds") is not built. It remains the fallback if a hidden probe shows
  the fixed mixture underperforming.
- **§28 analyzer audit**: no cross-domain diagnostic points at tokenization;
  analyzer changes are index-wide and high-risk. Not opened.

## H. Implementation

C++: `prf2_rm3_fusion_score` now returns `(prf2, rm3, bm25)` — the third
element is the depth-k prefix of the first-pass BM25 feedback ranking the two
arms already sort internally (zero extra retrieval). The pybind wrapper drops
it unless `p_emit_bm25=True`, so all existing 2-tuple callers and the
`student-generalized` ranking are **byte-identical** (`ranking_sha256`
`dd8360661f5fff64…` unchanged, 92 tests pass). `student-competition`'s
`retrieve.py` sets `_BM25_K1 = 1.8`, adds `_FUSION_W_BM25 = 0.30` /
`_FUSION_W_RM3 = 0.65` / `_FUSION_W_PRF2 = 1.00`, and `_rrf_fuse` becomes a
3-arm blend. No index-format change, no new persisted field.

## I. Master cross-domain table — see §A (baseline) and §E (competition).

## J. Systems benchmark

`scripts/codex_benchmark.py`, 30 repetitions, `runs/generalization/trec_covid_index`
(the index format is `k1/b`-independent — `K_d` is computed per query — so the
same persisted index serves both branches):

| | ranking_sha256 | nDCG@10 | MAP@10 | index bytes | median q | mean q | p95 q |
|---|---|---:|---:|---:|---:|---:|---:|
| student-generalized | dd8360661f5fff64… | 0.74732 | 0.019491 | 16,887,776 | 2.29 ms | 2.33 ms | 3.13 ms |
| **student-competition** | b68f81b36bf00e43… | 0.74085 | 0.019517 | 16,887,776 | 2.24 ms | 2.32 ms | 3.16 ms |

Zero index/build change; latency indistinguishable (the BM25 arm is one
`std::vector` slice of the already-sorted feedback ranking plus one more RRF
loop over ≤ depth items — no extra posting traversal, no extra `analyze`).
Deterministic. `runs/generalization/portfolio_competition_bench.json`.

## K. Private leaderboard probes

Not run by this session (submissions are the user's). Plan §34/§35 sequence:
Probe 1 = BM25-only (is feedback hurting the private eval?); Probe 2 =
`student-competition`. §B here shows BM25-only is **not** a proxy-competitive
candidate, so Probe 1's value is purely diagnostic.

## L. `student-generalized` vs `student-competition`

| Metric | student-generalized (`crossdataset-score-baseline`) | student-competition |
|---|---:|---:|
| BM25 `k1/b` | 2.4 / 0.6 | 1.8 / 0.6 |
| fusion | RRF(PRF2\* 1.0, RM3 0.4) | RRF(BM25 0.30, PRF2\* 1.0, RM3 0.65) |
| TREC-COVID nDCG@10 | 0.7473 | 0.7409 |
| Touché nDCG@10 | 0.4196 | 0.4509 |
| SciFact / FiQA nDCG@10 | 0.6664 / 0.2234 | 0.6775 / 0.2301 |
| weighted proxy nDCG@10 | 0.4665 | **0.4744** (+0.0079) |
| mean domain Δ vs BM25 | +0.0107 | **+0.0148** |
| worst domain Δ vs BM25 | −0.0187 (FiQA) | −0.0196 (FiQA) |
| catastrophic queries (Δ≤−0.20, 8 ds) | 236 | 236 |
| MAP@10 (TREC dev) | 0.019491 | 0.019517 |
| index bytes / build / latency | 16.89 MB / ~5 s / 2.29 ms | 16.89 MB / ~5 s / 2.24 ms |
| ranking_sha256 (TREC dev) | dd8360661f5fff64… | b68f81b36bf00e43… |
| git | `student` / `student-generalized` @ `de75404` | `student-competition` |

**Recommendation:** submit `student-competition` if the private leaderboard
regime stays sparse/ad-hoc (the current 0.199-vs-0.22 gap suggests it does);
keep `student-generalized` as the fallback if a probe shows TREC-COVID-like
private data or if the final evaluation is stated to use yet another unseen
dataset. Both branches share the systems engine and the M-adaptive-RM3 + P3
robustness fixes.

## M. Selection sensitivity (no new ranker — cached portfolio only)

`scripts/generalization/portfolio_sensitivity.py` over 28 curated configs ×
5 BM25 `k1` values (140 cached evaluations, `portfolio_sens_k*.json`). Each
config re-scored under 7 objective weightings and 8 leave-one-dataset-out
folds. **Neighbourhood** = `k1 ∈ [1.5,2.1]`, BM25 arm `∈ [0.15,0.45]`,
PRF2\* `≥ 0.85`, RM3 `∈ [0.55,0.75]` (52 of the 140 configs).

### Objective scenarios — winner

| scenario | winner | in nbhd? | nbhd-best gap |
|---|---|:--:|---:|
| current-proxy (.20/.20/.20/.15/…) | `k1.8 / b0.3·p1.0·r0.65` | **yes** | — |
| ad-hoc-heavy (Touché .30) | `k1.8 / b0.2·p1.0·r0.65` | **yes** | — |
| equal-domain (.125 each) | `k≈1.5 / 2-arm p1.0·r0.4` | no | −0.0002 |
| sparse-heavy (FiQA .25, SciFact .20) | `k≈1.5 / 2-arm p1.0·r0.4` | no | −0.0005 |
| no-Touché (weight → 0, renorm) | `k≈1.5 / b0.6·p0.6·r0.5` | no | −0.0004 |
| no-TREC (weight → 0, renorm) | `k1.6 / b0.75·p1.0·r0.6` | no | −0.0001 |
| BM25-lean (FiQA/SciFact/SCIDOCS heavy) | `k≈1.5 / 2-arm p1.0·r0.4` | no | −0.0004 |

### Leave-one-dataset-out (current-proxy weights, target removed + renorm)

| held out | winner (all 140) | in nbhd? | nbhd-restricted winner | gap |
|---|---|:--:|---|---:|
| FiQA | `k1.8 / b0.2·p1.0·r0.65` | **yes** | (same) | — |
| SciFact | `k1.8 / b0.2·p1.0·r0.65` | **yes** | (same) | — |
| SCIDOCS | `k1.8 / b0.3·p1.0·r0.65` | **yes** | (same) | — |
| NFCorpus | `k1.8 / b0.2·p1.0·r0.7` | **yes** | (same) | — |
| ArguAna | `k1.8 / b0.2·p1.0·r0.7` | **yes** | (same) | — |
| Quora | `k1.8 / b0.3·p1.0·r0.65` | **yes** | (same) | — |
| TREC | `k1.6 / b0.75·p1.0·r0.6` | no | `k1.8 / b0.4·p0.9·r0.7` | −0.0001 |
| Touché | `k≈1.5 / b0.6·p0.6·r0.5` | no | `k2.0 / b0.3·p1.0·r0.65` | −0.0004 |

### Verdict — the neighbourhood is robust; the candidate is not Touché-driven

- **2 of 7 scenarios and 6 of 8 LODO folds select the neighbourhood
  outright.** Every scenario/fold that doesn't is won by a config **within
  0.0001–0.0005 weighted-proxy** of the best neighbourhood config — i.e.
  choosing `k1≈1.8 / BM25 0.2–0.4 / PRF2\* ~1 / RM3 0.6–0.7` costs
  essentially nothing anywhere.
- The out-of-neighbourhood "winners" are all still **retuned-`k1` + feedback**:
  either the same fusion minus the explicit BM25 arm (the retuned `k1` does
  BM25's job), or a slightly heavier BM25 arm (0.4–0.75). No scenario
  selects a BM25-dominant or feedback-free ranker.
- **The feared outcome does not occur.** `BM25 1.0 / PRF2 0 / RM3 0.2`
  ranks **#131–134 / 140** (wProxy ≈ 0.454) and `BM25-only` ranks
  **#135–140** (≈ 0.449) — nowhere near winning even in `no-Touché` or
  `no-TREC`. Removing Touché nudges the BM25 arm from ~0.3 to ~0.5–0.6, not
  to 1.0, and PRF2\* stays at full weight.
- The only parameter the objective genuinely moves is the **BM25 arm weight**
  (0.2 when TREC/Touché matter more → 0.5–0.75 when they matter less) and
  whether `b` is 0.6 or ~0.75. `k1 ≈ 1.5–1.8`, `PRF2\* ≈ 1.0`, `RM3 ≈ 0.5–0.7`
  are stable across every objective tried.

Per the plan's stop rule and the instruction ("if yes, stop immediately"):
**stopped.** `student-competition` (`k1=1.8, RRF(BM25 0.30, PRF2\* 1.0,
RM3 0.65)`) sits at the centre of a wide, objective-robust plateau.
(Caveat: `_gen`/`2-arm` configs shown at `k1 ≠ 2.4` are 2-arm fusions on the
retuned BM25 cache, **not** the real generalized production, which is
`k2.4 / 2-arm` at wProxy 0.4665 — rank #97.)
