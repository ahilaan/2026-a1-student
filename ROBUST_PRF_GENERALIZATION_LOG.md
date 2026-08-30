# Robust PRF Generalization Log

Baseline commit: `f544589`  Baseline tags: `robust-prf-baseline-0.7501`, `generalization-baseline-0.7501`
Production ranker (frozen, unchanged): BM25 `k1=2.4 b=0.6` → shared PRF2/RM3 → RRF(`PRF2=1.0`, `RM3=0.4`, `c=60`, depth 100) → top 10.

## Status

| Step | State |
|---|---|
| Robust04 large-corpus lab | **ABANDONED** — licensed TREC disks 4/5 (528,155 docs) unobtainable. Access probe in `runs/generalization/robust04/access_probe.json`. |
| Public large-scale pivot | Quora (523k docs, 10k queries) = primary adversarial lab; Touché v2 (383k docs, 49 queries) = large-domain validation. Both run frozen. |
| Step 1 — frozen reproduction | **DONE** (§B). |
| Step 2 — deep RM3 collapse diagnosis | **IN PROGRESS** (§C). |
| Steps 3–8 — RM3 robustification | not started. |
| Production ranking | unchanged. |

## A. Dataset access and conversion

`scripts/generalization/export_beir_dataset.py`, deterministic policy `title + ". " + text` for docs, `text` field only for queries (title-only, the terse ad-hoc setting). Fingerprints in each `data/generalization/<ds>/meta.json`; research data is `export-ignore` and gitignored.

| Dataset | ir_datasets id | Docs | Queries | qrels | rel/q (mean) | query tok | doc tok | relevance |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Quora | `beir/quora/test` | 522,931 | 10,000 | 15,675 | 1.57 | 9.5 | 11.5 | binary |
| Touché v2 | `beir/webis-touche2020/v2` | 382,545 | 49 | 2,214 | 19.0 | 6.6 | 293.8 | graded 0/1/2 |

Robust04 remains blocked: local `disks45` cache holds only `04.testset.gz` + `qrels.robust2004.txt`; `FileNotFoundError: ~/.ir_datasets/disks45/corpus`. Per directive, no further access attempts.

## B. Frozen reproduction (Step 1)

No parameter changed between datasets. Full per-query results in `runs/generalization/{quora,touche_v2}.zero_shot.json`; safety-arm grids in `*.robustness.json`; tails in `*.failure_tail.json`.

### Quora — RM3 collapse **REPRODUCED**

| System | nDCG@10 | MAP@10 | P@10 | ΔnDCG vs BM25 | Δ≤−0.05 | Δ≤−0.10 | Δ≤−0.20 |
|---|---:|---:|---:|---:|---:|---:|---:|
| BM25 | **0.77919** | **0.72976** | 0.11919 | 0 | — | — | — |
| PRF2 | 0.77559 | 0.72606 | 0.11881 | −0.00360 | 230 | 174 | 114 |
| corrected RM3 | **0.48631** | 0.44531 | 0.07845 | **−0.29288** | **3,912** | **3,885** | **3,790** |
| PRF2 ⊕ RM3 (current) | 0.67968 | 0.60874 | 0.11498 | **−0.09951** | 2,485 | 2,315 | 2,067 |
| + BM25 safety w=0.1 | 0.68770 | — | — | −0.09149 | — | — | — |
| + BM25 safety w=0.5 | 0.71361 | — | — | −0.06558 | — | — | — |

RM3 p10 delta = **−1.00** (the 10th-percentile query loses a full nDCG point). Engineering: index 8.70 MB, build 1.44 s, load 0.22 s, fusion query mean 0.79 ms / p95 1.58 ms, **peak RSS ~298 MiB**, deterministic.

### Touché v2 — RM3 **does not collapse** (large-domain control)

| System | nDCG@10 | MAP@10 | P@10 | ΔnDCG vs BM25 | Δ≤−0.20 |
|---|---:|---:|---:|---:|---:|
| BM25 | 0.37540 | 0.14863 | 0.3612 | 0 | — |
| PRF2 | 0.40822 | 0.16325 | 0.3592 | +0.03282 | 5 |
| corrected RM3 | 0.41116 | 0.16202 | 0.3714 | **+0.03576** | **1** |
| PRF2 ⊕ RM3 (current) | **0.41780** | **0.16853** | 0.3796 | **+0.04241** | 3 |
| + BM25 safety w=0.1 | 0.41313 | — | — | +0.03773 | — |

Engineering: index 61.3 MB, build 24.4 s, load 2.0 s, fusion query mean 2.98 ms / p95 4.37 ms, **peak build RSS 1.38 GiB** (686 MB corpus, 4 workers — well under 8 GB), deterministic.

**Interpretation.** Terse queries + large corpus are not the cause: Touché has both and RM3 is its best arm. The Quora-specific conditions are (1) ~1 relevant document per query which is a near-lexical paraphrase of the query, and (2) a dense cluster of similar nonrelevant questions dominating pseudo-feedback. This matches the "coherent wrong pseudo-relevant cluster" hypothesis. Touché's 19 graded-relevant docs/query give feedback a real signal.

### 8-collection frozen table (one global parameter set)

| Dataset | rel/q | BM25 | PRF2 | RM3 | fusion | fus−BM25 | RM3−BM25 |
|---|---:|---:|---:|---:|---:|---:|---:|
| TREC-COVID | 493 | 0.66851 | 0.73954 | 0.73088 | **0.75013** | **+0.08162** | +0.06237 |
| Touché v2 | 19.0 | 0.37540 | 0.40822 | 0.41116 | **0.41780** | **+0.04241** | +0.03576 |
| ArguAna | 1.0 | 0.34990 | 0.34920 | 0.30626 | 0.35490 | +0.00500 | −0.04364 |
| NFCorpus | 38.2 | 0.33070 | 0.32834 | 0.33036 | 0.33021 | −0.00049 | −0.00034 |
| SCIDOCS | 4.9 | 0.15804 | 0.15321 | 0.15252 | 0.15332 | −0.00472 | −0.00552 |
| SciFact | 1.1 | 0.68378 | 0.65847 | 0.67167 | 0.66088 | −0.02290 | −0.01211 |
| FiQA | 2.6 | 0.24213 | 0.21047 | 0.21595 | 0.21900 | −0.02313 | −0.02618 |
| Quora | 1.6 | 0.77919 | 0.77559 | 0.48631 | 0.67968 | −0.09951 | −0.29288 |

Fusion vs BM25: mean +0.00224, median −0.00261, worst −0.09951, 3+/5−. Classification of the current 2-arm fusion under the acceptance protocol: **GENUINE NEGATIVE on cross-domain robustness** (dominated by Quora RM3 collapse and SciFact/FiQA RM3 drift).

## C. Failure mechanism (Step 2) — **DIAGNOSED**

New research binding `Index.rm3_diagnostics()` (`submission/cpp/custom_scorer.cpp`, mirrors production RM3 exactly, verified top-10 identical) exposes the full per-query RM3 state. Driven by `scripts/generalization/analyze_rm3_collapse.py` → `runs/generalization/quora.rm3_collapse.json`.

**The Quora RM3 collapse is a term-weighting pathology, not a Dirichlet-smoothing or document-posterior bug.** For every one of the 50 worst Quora RM3 queries the picture is identical:

1. BM25 nDCG@10 = 1.0 (relevant near-paraphrase at rank 1); **PRF2 nDCG@10 = 1.0 too** — PRF2 is unaffected.
2. The `min_support = ceil(0.15·F) = 8`-of-50 support gate + Quora's very short feedback docs (11 tokens) leaves **only 1–2 candidate expansion terms** (`candidate_pool_size` mean 0.8, `M≤3` on 98 % of Quora queries; every other dataset has `M = 15` on **100 %** of queries).
3. RM3's interpolation `P(w|Q') = λ·P(w|Q) + (1−λ)·P(w|R)` followed by the `scale = |Q|/Σ_{t∈Q} w(t)` normalisation puts a **fixed** `|Q|·(1−λ)/λ` units of weight on the expansion distribution — for `λ=0.5` that is exactly `|Q|`, i.e. *the entire original-query mass*. When only 1–2 terms survive, those 1–2 generic terms (`get`, `human`, `online`, `costume`, `determine`) each end up with **2–11× the weight of a single query term** (`max_exp_weight / per-query-term` mean 3.96 on Quora, 8.57 on ArguAna, vs 0.45–0.76 on TREC-COVID/Touché).
4. The weighted-BM25 re-score over the top-500 then ranks any document heavy in the dominant generic term above the true paraphrase → RM3 top-10 shares 0–3 / 10 docs with BM25's, relevant doc gone, nDCG 0.0.

Step-2 answers: (a) document posterior over-concentrates (`fb_pdq[0] ≈ 0.98–0.999`) but the top doc is the *relevant* one, so that is not the cause; (b) yes — RM3 over-rewards paraphrase-cluster vocabulary that survives the support gate; (c) Dirichlet smoothing is fine — the pathological terms have real observed feedback mass; (d) **yes — the effective per-term expansion weight is inversely proportional to the number of surviving candidates `M`, and the `|Q|/omass` rescale makes total expansion mass a fixed fraction of the query regardless of `M`**; (e) query terms are diluted only in aggregate — the real damage is 1 dominant junk term; (f) large feedback depth is not the issue (F grid below); (g) RM3 degradation correlates with **`M` collapse** and with **max-expansion-term dominance**, both query-local and free; (h) it is **term weighting**.

## D. Step 3 — RM3 original-query preservation (`lambda_original` grid)

`scripts/generalization/robust_rm3_experiments.py --experiment lambda_grid` → `runs/generalization/rm3_lambda_grid.json`. Fusion = RRF(PRF2=1.0, RM3(λ)=0.4). One global λ across all 8 datasets.

| λ | mean g vs BM25 | worst g | **TREC gain** | **Quora gain** | cat (Δ≤−0.20, all datasets) |
|---:|---:|---:|---:|---:|---:|
| **0.5 (current)** | −0.0027 | −0.0995 | **+0.0816** | **−0.0995** | 2209 |
| 0.6 | −0.0004 | −0.0698 | +0.0705 | −0.0698 | 1661 |
| 0.7 | +0.0033 | −0.0367 | +0.0697 | −0.0367 | 969 |
| 0.8 | +0.0052 | −0.0238 | +0.0600 | −0.0138 | 460 |
| 0.9 | +0.0059 | −0.0221 | **+0.0578** | **−0.0048** | 246 |

**A flat λ increase generalises the robustness (λ=0.9 nearly fixes Quora, cuts catastrophic queries 9× and improves the mean/worst domain gain) but breaks TREC-COVID: −0.0238 nDCG at λ=0.9 (8× the 0.003 guardrail), and every step above 0.5 already exceeds it.** Classification: **GENUINE IMPROVEMENT on robustness, REJECTED as a flat global change (TREC guardrail).** No single λ satisfies both TREC and Quora.

## E. Step 4 — RM3 feedback-depth grid

`--experiment depth_grid` → `runs/generalization/rm3_depth_grid.json`. F ∈ {5,10,20,40,60}.

| F | mean g vs BM25 | TREC gain | Quora gain | cat (Δ≤−0.20) |
|---:|---:|---:|---:|---:|
| 5 | +0.0050 | +0.0706 | −0.0378 | 1166 |
| 10 | −0.0038 | +0.0690 | −0.0996 | 2419 |
| 20 | −0.0032 | +0.0759 | −0.1008 | 2461 |
| 40 | −0.0035 | +0.0773 | −0.1023 | 2353 |
| **50 (current)** | −0.0027 | +0.0816 | −0.0995 | 2209 |
| 60 | −0.0032 | +0.0775 | −0.0990 | 2225 |

Only a drastic F=5 dents the Quora failure (−0.0378), via the `min_support` interaction, and it still costs TREC −0.011. F=10–60 do nothing for Quora. Classification: **GENUINE NEGATIVE** — feedback depth is not the lever; a fixed global F cannot separate the workloads.

## F. Step 8 — adaptive RM3 (query-local, low-capacity)

The diagnosis gives a **free, query-local, TREC-inert** signal: the number of surviving expansion candidates `M` (and its perplexity-weighted variant / max-term dominance). `M = 15` on 100 % of queries for every dataset except Quora, where it collapses to 1–2. An adaptive `λ_eff = 1 − (1−λ_base)·Trust(M)` (or an equivalent expansion-mass shrink) is **byte-identical on TREC-COVID / Touché / SciFact / FiQA / SCIDOCS / NFCorpus** (M always 15 → Trust 1 → λ_base) while protecting Quora-like collapse. Implementation + full 8-dataset validation next.

## G. Steps 5–7 (anchored feedback docs, hard-negative contrast, depth stability)

Deferred pending the Step-8 adaptive result — if the low-capacity M-adaptive rule clears the acceptance protocol it is preferred (plan §46: "prefer PRF2 + conservatively shrunken/adaptive RM3 + small BM25 safety arm over a complex learned policy").

## I. Systems

Quora + Touché confirm the engine scales: 383k–523k documents build in seconds to tens of seconds, query in ~1–3 ms, peak RSS 0.3–1.4 GiB. No persisted-format or production C++ change. The mmap + `string_view` bounded build (from the Phase-2 endgame) handles the 686 MB Touché corpus at 1.38 GiB peak.

## K. Production decision

**KEEP the frozen 2-arm fusion** until an RM3 robustification candidate (or a small BM25 safety arm) satisfies the full acceptance protocol. Production `submission/` unchanged.
