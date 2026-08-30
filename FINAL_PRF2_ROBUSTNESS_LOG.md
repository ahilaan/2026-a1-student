# Final PRF2 Robustness Log

Plan: `CLAUDE_FINAL_PRF2_ROBUSTNESS_PASS.md`. One tightly-bounded pass on the
**PRF2 arm only**, targeting the residual SciFact/FiQA negative transfer with
result-side (candidate-document) regularizers, not more feedback-set
conservatism (round 1 = `ROBUST_PRF_GENERALIZATION_LOG.md §M`, GENUINE NEGATIVE).

## Status

| Experiment | Result |
|---|---|
| P1 — per-document expansion-contribution cap (`p_exp_cap_rho`) | **GENUINE NEGATIVE** (§B) |
| P2 — BM25-rank prior on the PRF2 arm only (`p_bm25_reg_beta`) | **GENUINE NEGATIVE** (§C) |
| P3 — result-side original-query coverage modulation (`p_cov_gamma`) | **GENUINE IMPROVEMENT · SHIP** (§D/§J) |
| P4 — support-confidence reweighting | not pursued (§E) |
| P5 — stacking | no complementary stack inside the TREC guardrail (§F) |
| Production decision | **SHIP P3, `_PRF2_COV_GAMMA = 0.25`** (§J) |

## A. Frozen baseline

Tag `final-prf2-robustness-baseline` = git `269c050`.

```
ranking_sha256   e10e36ef9f9d2695dc6e7ef4bd68d4dfc1070acb007570141383e60521c9992f
core_sha256      86593bced70dae4c3230d247f43fc8d9f8225e665a5f2ad23bf377d7a0185605
TREC-COVID (data/full, 50 dev topics)   nDCG@10 0.7501309711685166   MAP@10 0.01947299664010524
persisted index                          16,887,776 bytes
TREC query latency (30x, this machine)   median ~2.3-2.4 ms (indicative; see §I for the paired A/B)
tests                                    91 passed, 1 skipped  (92 after this pass's new test)
```

Shipped RM3 generalization fix (`_RM3_ADAPT_TARGET = 15`) is untouched — no
correctness bug found. The baseline for every comparison below is the shipped
**M-adaptive-RM3 fusion** (labelled `adapt_only`: `adapt_target=15`, all PRF2
regularizers off), which is byte-identical to `current` on all 7 non-Quora
datasets and fixes Quora.

### Frozen 8-collection table (one global parameter set)

| Dataset | rel/q | BM25 | shipped fusion | fus−BM25 |
|---|---:|---:|---:|---:|
| TREC-COVID | 493 | 0.66851 | 0.75013 | **+0.08162** |
| Touché v2 | 19.0 | 0.37540 | 0.41780 | **+0.04241** |
| ArguAna | 1.0 | 0.34990 | 0.35490 | +0.00500 |
| Quora | 1.6 | 0.77919 | 0.77573 | −0.00346 |
| NFCorpus | 38.2 | 0.33070 | 0.33021 | −0.00049 |
| SCIDOCS | 4.9 | 0.15804 | 0.15332 | −0.00472 |
| SciFact | 1.1 | 0.68378 | 0.66088 | **−0.02290** |
| FiQA | 2.6 | 0.24213 | 0.21900 | **−0.02313** |

mean +0.0093, median −0.0020, worst −0.0231, 3+/5−. The two worst domains
(SciFact/FiQA) are **PRF2** drift — PRF2 alone is the weaker arm on both.

## Implementation

`prf2_rm3_fusion_score` (the shipped fusion path and the only path touched)
gains three parameters, each defaulting to exact frozen reproduction:

* **`p_exp_cap_rho`** (P1): in the shared re-score pool, split each pooled
  doc's PRF2 weighted-BM25 score into `S_orig` (original-query term-ids) +
  `S_exp` (expansion term-ids — the two sets are disjoint by construction) and
  cap the expansion part:
  `S' = S_orig + min(S_exp, rho·(S_orig + eps_q))`, `eps_q = 0.01·S^BM25_top1`.
  `rho <= 0` disables (== ∞).
* **`p_bm25_reg_beta`** (P2): after the PRF2 arm is ranked but before it is
  handed to the outer RRF, re-key it by
  `R*(d) = 1/(60 + r_PRF2(d)) + beta/(60 + r_BM25(d))` (BM25 rank = the doc's
  position in the shared first-pass feedback set). `beta <= 0` disables. Only
  the one unstable arm gets the BM25 prior — unlike round 1's outer
  `RRF(PRF2, RM3, BM25)` safety arm.
* **`p_cov_gamma`** (P3): scale each pooled doc's `S_exp` by
  `0.5 + 0.5·C(d,q)^gamma`, where `C(d,q) = Σ_{t∈q∩d} IDF(t) / Σ_{t∈q} IDF(t)`
  is the IDF-weighted fraction of the original query `d` covers (∈ [0,1]).
  `gamma <= 0` disables (`C^0 == 1` ⇒ multiplier 1).

`_PRF2_EXP_CAP_RHO` / `_PRF2_BM25_REG_BETA` / `_PRF2_COV_GAMMA` in
`retrieve.py`, all `0.0`. Disabled ⇒ `ranking_sha256` unchanged, `.trec`
byte-identical, 92 tests pass (new: `test_prf2_fusion_result_side_regularizers_reproduce_and_engage`).
Harness: `scripts/generalization/robust_rm3_experiments.py --experiment
{p1_cap,p2_bm25reg,p3_coverage,p_stack}` → `runs/generalization/p{1,2,3}_*.json`.

## B. P1 — per-document expansion-contribution cap — GENUINE NEGATIVE

`runs/generalization/p1_cap_full.json`. ρ grid {0.5, 1.0, 2.0, 4.0} on the
shipped adaptive-RM3 fusion, one global set. Δ vs `adapt_only`:

| ρ | TREC | Touché | Quora | SciFact | FiQA | NFCorpus | ArguAna | SCIDOCS |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.5 | **−0.01860** | −0.00005 | +0.00004 | +0.00634 | +0.00328 | +0.00086 | 0 | +0.00183 |
| 1.0 | −0.00114 | +0.01031 | 0 | +0.00176 | +0.00019 | +0.00293 | 0 | +0.00002 |
| 2.0 | 0 | 0 | 0 | +0.00004 | 0 | +0.00149 | 0 | 0 |
| 4.0 | 0 | 0 | ~0 | 0 | 0 | ~0 | 0 | ~0 |

ρ=0.5 does cut catastrophic-query counts hard (NFCorpus Δ≤−0.05 42→23 / ≤−0.20
8→0; Touché ≤−0.20 3→1; SciFact ≤−0.20 25→21; FiQA 55→50) and helps both
targets — but **TREC −0.0186, 6× the guardrail**. ρ=1.0 is TREC-safe
(−0.0011) and Touché/NFCorpus-positive but **does not fix FiQA** (+0.0002) and
barely SciFact. ρ ≥ 2.0 is inert. No ρ improves both SciFact and FiQA within
the TREC guardrail → plan §27 fail-fast. **GENUINE NEGATIVE.**

## C. P2 — BM25-regularized PRF2 arm — GENUINE NEGATIVE

`runs/generalization/p2_bm25reg_full.json`. β grid {0.05, 0.10, 0.20}. Δ vs
`adapt_only`:

| β | TREC | Touché | Quora | SciFact | FiQA | NFCorpus | ArguAna | SCIDOCS |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.05 | −0.00051 | −0.00002 | 0 | +0.00110 | +0.00037 | +0.00002 | 0 | 0 |
| 0.10 | −0.00145 | −0.00201 | +0.00011 | +0.00167 | +0.00164 | +0.00025 | −0.00002 | +0.00045 |
| 0.20 | **−0.00573** | +0.00319 | +0.00029 | +0.00170 | +0.00398 | +0.00065 | 0 | +0.00077 |

Same wall as P1: β=0.2 helps FiQA (+0.0040) and cuts catastrophic queries
(FiQA ≤−0.20 55→49, NFCorpus Δ≤−0.05 42→34) but **TREC −0.0057**; β=0.1 is
inside the guardrail but sub-material on both targets (+0.0017 each). A small
BM25 prior on the PRF2 arm cannot separate the workloads. **GENUINE NEGATIVE.**

## D. P3 — result-side original-query coverage modulation — GENUINE IMPROVEMENT

`runs/generalization/p3_coverage_full.json`. γ grid {0.15, 0.25, 0.35, 0.5},
one global set. Δ vs `adapt_only`:

| γ | TREC | Touché | Quora | SciFact | FiQA | NFCorpus | ArguAna | SCIDOCS | mean g vs BM25 | worst g | cat≤−0.20 (8ds) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 (base) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | +0.0093 | −0.0231 | 251 |
| **0.15** | −0.00175 | +0.00072 | +0.00007 | +0.00256 | +0.00286 | +0.00186 | −0.00048 | −0.00033 | +0.0100 | −0.0203 | 243 |
| **0.25** | −0.00281 | +0.00181 | +0.00018 | **+0.00548** | **+0.00441** | +0.00184 | −0.00032 | +0.00050 | +0.0107 | −0.0187 | 236 |
| 0.35 | **−0.00601** | +0.00441 | +0.00022 | +0.00567 | +0.00526 | +0.00197 | −0.00049 | +0.00108 | +0.0108 | −0.0179 | 232 |
| 0.5 | **−0.00336** | +0.01324 | +0.00025 | +0.01053 | +0.00716 | +0.00199 | −0.00071 | +0.00119 | +0.0131 | −0.0160 | 223 |

γ ≥ 0.35 breaks the TREC guardrail (γ=0.35 −0.0060; γ=0.5 −0.0034, and
introduces a TREC catastrophic topic). The guardrail-feasible set is
**{0, 0.15, 0.25}**, and within it **γ = 0.25 dominates** on mean gain, worst
domain, positive-domain count (3→4, NFCorpus flips positive) and
catastrophic-query count.

### γ = 0.25 vs the shipped adaptive-RM3 fusion

| Dataset | BM25 | shipped | **P3 γ=0.25** | cand−BM25 | cand−shipped | MAP@10 shipped→cand |
|---|---:|---:|---:|---:|---:|---:|
| TREC-COVID | 0.66851 | 0.75013 | 0.74732 | +0.07881 | **−0.00281** | 0.019473 → 0.019491 (**+**) |
| Touché v2 | 0.37540 | 0.41780 | 0.41961 | +0.04421 | +0.00181 | 0.16853 → 0.16944 |
| Quora | 0.77919 | 0.77573 | 0.77591 | −0.00328 | +0.00018 | 0.72603 → 0.72621 |
| SciFact | 0.68378 | 0.66088 | 0.66636 | −0.01742 | **+0.00548** | 0.60709 → 0.61233 |
| FiQA | 0.24213 | 0.21900 | 0.22342 | −0.01872 | **+0.00441** | 0.16086 → 0.16462 |
| NFCorpus | 0.33070 | 0.33021 | 0.33205 | +0.00134 | +0.00184 | 0.12238 → 0.12257 |
| ArguAna | 0.34990 | 0.35490 | 0.35458 | +0.00468 | −0.00032 | 0.23121 → 0.23136 |
| SCIDOCS | 0.15804 | 0.15332 | 0.15382 | −0.00422 | +0.00050 | 0.08887 → 0.08931 |

mean domain gain vs BM25 **+0.0093 → +0.0107**, median −0.0020 → −0.0010,
worst domain **−0.0231 → −0.0187**, positive domains **3 → 4**. Only
regressions: TREC −0.0028 (inside the −0.003 tolerance; MAP +0.00002), ArguAna
−0.0003 (noise).

### PRF2-arm standalone (γ=0.25, insight only — decisions use the fusion)

| | TREC | Touché | SciFact | FiQA | NFCorpus | ArguAna | SCIDOCS |
|---|---:|---:|---:|---:|---:|---:|---:|
| PRF2* − PRF2 | −0.00328 | +0.00428 | +0.00706 | +0.00643 | +0.00115 | +0.00033 | +0.00009 |

The mechanism does exactly what it is designed to: it makes the PRF2 arm less
expansion-driven, which helps most where PRF2 was the weak arm (SciFact/FiQA)
and costs a little only where deep expansion is genuinely good (TREC-COVID).

### Per-query behaviour (§16)

TREC-COVID γ=0.25: 37/50 topics unchanged, 7 helped, 6 hurt; the loss is
concentrated in **3 topics** (3, 13, 44, each −0.066…−0.070) where expansion
legitimately promotes lower-coverage relevant docs — not diffuse degradation —
while topics 27/34/31 gain +0.02…+0.04. SciFact/FiQA: the helped queries are
the ones where a low-original-coverage doc was sitting in the PRF2 top-10.

### LODO (§19)

`scripts/generalization/analyze_p3_coverage.py --mode lodo`. Holding out **any of the 7 non-TREC
domains** → the guardrail-feasible mean-gain-maximising γ is **0.25 every
time**, and the held-out domain's own Δ@γ=0.25 is ≥ 0 in every case except
ArguAna (−0.0003, noise). Holding out TREC removes the *mandated* guardrail
(§18.1) so unconstrained selection rises to γ=0.5 — expected, since TREC-COVID
is the only dense-relevance domain and the only one P3 costs; the γ ranking by
cross-domain robustness is monotone and consistent. Not fragile.

## E. P4 — support-confidence reweighting — not pursued

Round 1 candidate 4 (`ROBUST_PRF_GENERALIZATION_LOG.md §M`) already established
that PRF2 has **no fixed-mass pathology** — its expansion mass is
`M · expansion_weight` with no `|Q|` rescale — and a weak-support mass cap had
**zero effect on every dataset**. P4's premise (harmful terms cluster near the
support threshold, so replace raw support with a Wilson/Beta lower bound)
therefore has no lever to pull, and P3 already delivers a material fix. Per
plan §13/§29 (do not stack heuristics for their own sake) P4 is closed
without implementation.

## F. P5 — stacking

`runs/generalization/p_stack_full.json` (7 non-Quora datasets). `P1(ρ=1.0) ⊕ P3(γ=0.25)`:
SciFact +0.0060 / FiQA +0.0044 / Touché +0.0130 / NFCorpus +0.0043, cat≤−0.20
(7ds) 142→125 — but **TREC −0.0040** (fails the guardrail). `P1(ρ=2.0) ⊕
P3(γ=0.25)` is just P3 alone (ρ=2.0 inert). No pairing adds cross-domain value
without pushing TREC past −0.003. Ship a single mechanism.

## G. Cross-domain table — see §D.

## H. Catastrophic-query table

Δ ≤ threshold vs BM25, summed over all 8 datasets:

| candidate | ≤−0.05 | ≤−0.10 | ≤−0.20 |
|---|---:|---:|---:|
| shipped fusion (`adapt_only`) | 910 | 613 | 251 |
| P3 γ=0.15 | 889 | 596 | 243 |
| **P3 γ=0.25** | **871** | **585** | **236** |
| P3 γ=0.5 | 831 | 556 | 223 |

## I. TREC systems benchmark

`scripts/codex_benchmark.py`, 30 repetitions, `_PRF2_COV_GAMMA` A/B alternated
3× on the same machine/session (`tmp/` scratch, not committed):

| | nDCG@10 | MAP@10 | index bytes | median q | mean q | p95 q | ranking_sha256 |
|---|---:|---:|---:|---:|---:|---:|---|
| γ = 0 | 0.750131 | 0.019473 | 16,887,776 | 2.29 ms | 2.33 ms | 3.13 ms | e10e36ef… (frozen) |
| **γ = 0.25 (shipped)** | 0.747317 | 0.019491 | 16,887,776 | 2.34 ms | 2.40 ms | 3.14 ms | **dd836066…** |

Δ median +0.05 ms / mean +0.07 ms / p95 +0.01 ms — well under the +0.2 ms
review threshold (§24). Zero persisted-byte change (P3 reads only what the
shared re-score pool already traverses). The decomposition uses one dense
generation-stamped O(1) probe per weighted term (`p_qflag`, same mechanism as
`p_widf`) and one `pow` per pooled doc that has any expansion mass. `γ = 0` is
byte-identical to the frozen model (`ranking_sha256` unchanged, `.trec`
identical). New frozen reference: `runs/codex_audit/p3_ship_full.{json,trec}`,
`ranking_sha256 dd8360661f5fff64c8611bc3bff39a145cefe995d18639881dc3bad808f77b48`.
92 tests pass (1 skipped).

## J. Production decision — **SHIP P3 (`_PRF2_COV_GAMMA = 0.25`)**

P1/P2 are GENUINE NEGATIVE (§B/§C). P3 at **γ = 0.25** is a GENUINE
cross-domain robustness IMPROVEMENT that clears every written criterion:

- **Targets fixed materially** (plan §28): SciFact fusion −0.0229 → −0.0174
  (+0.0055), FiQA −0.0231 → −0.0187 (+0.0044).
- **TREC guardrail** (§21): dev nDCG@10 0.75013 → 0.74732 (−0.00281, inside
  the −0.003 tolerance); MAP@10 0.019473 → 0.019491 (**+**, well inside the
  −0.0005 tolerance). The loss is 3 topics, not diffuse.
- **No new regression**: Touché +0.0018, Quora +0.0002, NFCorpus +0.0018
  (flips positive), SCIDOCS +0.0005, ArguAna −0.0003 (noise).
- **Robustness up**: mean domain gain vs BM25 +0.0093 → +0.0107, worst
  −0.0231 → −0.0187, positive domains 3 → 4, catastrophic queries (Δ≤−0.20,
  8 collections) 251 → 236.
- **Systems** (§24): zero index bytes, +0.05 ms/query, deterministic.
- **LODO** (§19): γ=0.25 is the stable guardrail-feasible pick holding out any
  non-TREC domain.
- **One global parameter, one monotone formula, no dataset branching, no
  qrels at runtime, no new library / embedding / index field** (§3).

The single soft miss is §21's "preferred: ΔnDCG = 0", unreachable while
clearing the §28 material bar (γ=0.15 gets TREC to −0.0018 but SciFact/FiQA
fall to +0.0026/+0.0029, below material). Chosen by the user (2026-08-31) over
the conservative γ=0.15.

`retrieve.py`: `_PRF2_COV_GAMMA = 0.25` (P1/P2 knobs `_PRF2_EXP_CAP_RHO` /
`_PRF2_BM25_REG_BETA` stay `0.0`, opt-in, for the report ablation).
`custom_scorer.cpp::prf2_rm3_fusion_score` gains `p_exp_cap_rho` /
`p_bm25_reg_beta` / `p_cov_gamma` (all default 0 = frozen).
