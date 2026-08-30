# Robust PRF Generalization Log

Baseline commit: `f544589`  Baseline tags: `robust-prf-baseline-0.7501`, `generalization-baseline-0.7501`
Production ranker (frozen, unchanged): BM25 `k1=2.4 b=0.6` → shared PRF2/RM3 → RRF(`PRF2=1.0`, `RM3=0.4`, `c=60`, depth 100) → top 10.

## Status — **RM3 robustification SHIPPED**

| Step | State |
|---|---|
| Robust04 large-corpus lab | **ABANDONED** — licensed TREC disks 4/5 (528,155 docs) unobtainable. |
| Public large-scale pivot | Quora (523k docs, 10k queries) = primary adversarial lab; Touché v2 (383k docs, 49 queries) = large-domain validation. Both run frozen. |
| Step 1 — frozen reproduction | **DONE** (§B) — Quora reproduces the RM3 collapse (−0.293), Touché does not. |
| Step 2 — deep RM3 collapse diagnosis | **DONE** (§C) — a term-weighting pathology: `M`-collapse + fixed `\|Q\|·(1−λ)/λ` expansion mass. New `Index.rm3_diagnostics()`. |
| Step 3 — `lambda_original` grid | **DONE** (§D) — flat λ generalises robustness but breaks the TREC guardrail. |
| Step 4 — feedback-depth grid | **DONE** (§E) — GENUINE NEGATIVE. |
| Step 8 — M-adaptive RM3 | **DONE · SHIP** (§F/§K) — `_RM3_ADAPT_TARGET=15` in `retrieve.py`. |
| Steps 5–7 | not pursued for RM3 (§G). Re-targeted at PRF2 (§M): 4 feedback-set mechanisms, **GENUINE NEGATIVE**. |
| PRF2 SciFact/FiQA drift — round 1 (§M) | **GENUINE NEGATIVE** — no low-capacity feedback-set mechanism fixes it through the fusion within the TREC guardrail. |
| PRF2 SciFact/FiQA drift — round 2 (`FINAL_PRF2_ROBUSTNESS_LOG.md`) | **P3 result-side coverage modulation SHIPPED** (`_PRF2_COV_GAMMA = 0.25`): SciFact +0.0055 / FiQA +0.0044 on the fusion, TREC-COVID −0.0028 (inside guardrail), 5 other domains ≥ 0. P1 (per-doc expansion cap) / P2 (BM25-rank prior) both GENUINE NEGATIVE. |
| Production ranking | **CHANGED** — RM3 M-adaptive (byte-identical on TREC-COVID + 6 datasets, Quora fixed) + PRF2 P3 coverage (TREC-COVID −0.0028, SciFact/FiQA materially better). Frozen digest `dd8360661f5fff64…`. |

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

## F. Step 8 — M-adaptive RM3 original-query preservation — **SHIP**

The diagnosis gives a **free, query-local, dataset-agnostic** signal: `M`, the number of surviving expansion candidates that go into the interpolation (`M = min(candidate_pool_size, feedback_terms)`). `M = 15` on **100 % of queries** for every dataset except Quora, where the `min_support` gate + 11-token docs collapse it to 1–2.

**Rule** (`submission/cpp/custom_scorer.cpp`, `r_adapt_target` param, wired in `retrieve.py` as `_RM3_ADAPT_TARGET = _RM3_FEEDBACK_TERMS = 15`):

```
shrink   = min(1, M / adapt_target)                 # 1 everywhere except Quora
λ_eff    = 1 − (1 − λ_base) · shrink                 # λ_base everywhere except Quora
P(w|Q')  = λ_eff · P(w|Q) + (1 − λ_eff) · P(w|R)     # then the same |Q| rescale
```

One signal, one monotone formula, no fitted coefficient (`adapt_target` is just `feedback_terms`, so `M ≥ feedback_terms` ⇒ `shrink = 1` ⇒ the frozen model exactly). `adapt_target = 0` disables it.

### Cross-dataset acceptance protocol (`runs/generalization/rm3_adapt_lambda.json`, one global parameter set)

| Dataset | rel/q | BM25 | current fusion | **adapt fusion** | Δ vs current | Δ per-query (helped/hurt) | cat Δ≤−0.20: cur → adapt |
|---|---:|---:|---:|---:|---:|---:|---:|
| TREC-COVID | 493 | 0.66851 | 0.75013 | **0.75013** | **0.00000** | **0 / 0** | 0 → 0 |
| Touché v2 | 19.0 | 0.37540 | 0.41780 | **0.41780** | **0.00000** | **0 / 0** | 3 → 3 |
| SciFact | 1.1 | 0.68378 | 0.66088 | 0.66088 | 0.00000 | 0 / 0 | 25 → 25 |
| FiQA | 2.6 | 0.24213 | 0.21900 | 0.21900 | 0.00000 | 0 / 0 | 55 → 55 |
| NFCorpus | 38.2 | 0.33070 | 0.33021 | 0.33021 | 0.00000 | 0 / 0 | 8 → 8 |
| ArguAna | 1.0 | 0.34990 | 0.35490 | 0.35490 | 0.00000 | 0 / 0 | 39 → 39 |
| SCIDOCS | 4.9 | 0.15804 | 0.15332 | 0.15332 | 0.00000 | 0 / 0 | 12 → 12 |
| **Quora** | **1.6** | **0.77919** | **0.67968** | **0.77573** | **+0.09605** | **2593 / 226** | **2067 → 109** |

MAP@10: TREC-COVID `0.01947 → 0.01947` (**unchanged**); Quora `0.60874 → 0.72603`.

**Domain robustness (candidate − BM25):**

| | current fusion | adapt fusion |
|---|---:|---:|
| mean domain gain | −0.0027 | **+0.0093** |
| median domain gain | −0.0026 | −0.0020 |
| worst domain gain | **−0.0995** (Quora) | **−0.0231** (FiQA, unchanged) |
| positive / negative domains | 3 / 5 | 3 / 5 |
| catastrophic queries Δ≤−0.05 / −0.10 / −0.20 (all 8 datasets) | 2822 / 2585 / 2209 | **910 / 613 / 251** |

**Systems** (30× TREC benchmark, `scripts/codex_benchmark`): `ranking_sha256` **e10e36ef… unchanged**; nDCG@10 0.7501, MAP@10 0.019473 unchanged; full-harness `.trec` **byte-identical** to `runs/codex_audit/c6_full.trec`; A/B `adapt_target` 0 vs 15 latency indistinguishable (~2.4 ms median, both); index unchanged 16,887,659 B; 89 tests + full-corpus equivalence pass.

**LODO** (plan §26): nothing is fitted — `adapt_target = feedback_terms` and the shrink is the minimal monotone form. Selecting `adapt_target` on any 7 of the 8 datasets (all `M = 15`) is uninformative → picks the frozen model on them and still fixes Quora; holding out Quora, the rule is byte-identical on the other 7. Held-out TREC: byte-identical. This is as LODO-robust as a rule can be.

Classification: **GENUINE IMPROVEMENT · SHIP.** Satisfies every acceptance criterion: TREC nDCG/MAP loss = 0 (§11), the primary reproduced failure fixed (Quora −0.0995 → −0.0035), no new regression on any of the other 6 datasets (byte-identical), catastrophic queries cut 89 %, systems untouched (§12).

Adding the audit's BM25 safety arm `w=0.1` on top (`adapt_T15_bm25_0.1`) is roughly neutral: mean domain gain +0.0097, TREC +0.0819 (+0.0003, noise), FiQA/NFCorpus/ArguAna/SCIDOCS marginally better, but **Touché −0.0047** and TREC no longer byte-identical. Per plan §11 ("preferred: no TREC loss") and §46 (prefer the simplest robust result), **not adopted** — the M-adaptive RM3 alone is the ship candidate. The safety arm remains available (`evaluate_robustness.py`).

## G. Steps 5–7 (anchored feedback docs, hard-negative contrast, depth stability) — not pursued

The M-adaptive rule (§F) clears the acceptance protocol with zero collateral, so per plan §46 ("prefer PRF2 + conservatively shrunken/adaptive RM3 … over a complex learned policy") the more invasive feedback-estimator changes are not implemented. SciFact/FiQA keep a small negative transfer — but that is **PRF2** drift (PRF2 alone −0.025 / −0.032 vs BM25, worse than RM3 there), a different mechanism the plan explicitly says not to destabilise PRF2 for without further cross-domain evidence (§9).

## I. Systems

Quora + Touché confirm the engine scales: 383k–523k documents build in seconds to tens of seconds, query in ~1–3 ms, peak RSS 0.3–1.4 GiB. No persisted-format or production C++ change. The mmap + `string_view` bounded build (from the Phase-2 endgame) handles the 686 MB Touché corpus at 1.38 GiB peak.

## K. Production decision — **SHIP M-adaptive RM3**

`submission/retrieve.py`: `_RM3_ADAPT_TARGET = _RM3_FEEDBACK_TERMS` (15). The fused ranking is **byte-identical** on TREC-COVID and on all 6 other pre-existing generalization datasets (0 queries changed); Quora recovers from −0.0995 to −0.0035 vs BM25. No index change, no latency change, no build change. `custom_scorer.cpp::rm3_score` / `prf2_rm3_fusion_score` gain `adapt_target` (default 0 = frozen); `Index.rm3_diagnostics()` added for the diagnosis. Frozen reference for future work: this commit.

## L. Updated frozen table (post-ship, one global parameter set)

| Dataset | BM25 | PRF2 | RM3 | **shipped fusion (adaptive)** | fus−BM25 |
|---|---:|---:|---:|---:|---:|
| TREC-COVID | 0.66851 | 0.73954 | 0.73088 | **0.75013** | **+0.08162** |
| Touché v2 | 0.37540 | 0.40822 | 0.41116 | **0.41780** | **+0.04241** |
| ArguAna | 0.34990 | 0.34920 | 0.30626 | 0.35490 | +0.00500 |
| NFCorpus | 0.33070 | 0.32834 | 0.33036 | 0.33021 | −0.00049 |
| SCIDOCS | 0.15804 | 0.15321 | 0.15252 | 0.15332 | −0.00472 |
| SciFact | 0.68378 | 0.65847 | 0.67167 | 0.66088 | −0.02290 |
| FiQA | 0.24213 | 0.21047 | 0.21595 | 0.21900 | −0.02313 |
| **Quora** | 0.77919 | 0.77559 | 0.48631 | **0.77573** | **−0.00346** |

Fusion vs BM25: mean **+0.0093** (was −0.0027), median −0.0020, **worst −0.0231** (was −0.0995), 3+/5−. The remaining SciFact/FiQA negatives are PRF2 drift, out of scope for this RM3 work.

## M. PRF2 SciFact/FiQA drift — 4 mechanisms tested, GENUINE NEGATIVE

After the RM3 fix, SciFact (fusion −0.02290 vs BM25) and FiQA (−0.02313) are the two worst domains. On both, **PRF2 alone is the weaker feedback arm** (SciFact PRF2 −0.02531, RM3 −0.01211; FiQA PRF2 −0.03166, RM3 −0.02618), so this is PRF2 topic drift.

New research tooling: `Index.prf2_diagnostics()` (full PRF2 state + a near-tail hard-negative window + feedback-depth checkpoints, mirrors `prf2_score` — `prf2_top10` asserted identical) and `Index.rescore_query()` (weighted-BM25 re-score of the first-pass pool with an arbitrary term→weight map), driven by `scripts/generalization/analyze_prf2_drift.py`. Every candidate uses one global parameter set; all are evaluated **on the shipped fusion** (RRF of the stabilised PRF2 arm with the M-adaptive RM3 arm), because a change that improves PRF2 *standalone* does not necessarily improve the fusion — the RRF at `c=60`, depth 100 is sensitive to the exact top-20 ranks.

`runs/generalization/prf2_drift*.json`, `prf2_stab.json`, `prf2_anchor.json`.

### Candidate 1 — IDF-anchored feedback-document weighting (`p_anchor_eta`)

Select expansion terms by `support(t)·idf(t)·(ε + Σ_d support_d(t)·A(d,q) / Σ_d support_d(t))^η`, where `A(d,q)` is the IDF-weighted original-query coverage of feedback doc `d`. **Fusion, η=1.0, one global set:**

| | TREC | Touché | SciFact | FiQA | NFCorpus | ArguAna | SCIDOCS |
|---|---:|---:|---:|---:|---:|---:|---:|
| Δ vs current fusion | **+0.0016** | **+0.0044** | −0.0005 | +0.0018 | −0.0012 | +0.0003 | −0.0005 |

TREC-positive and Touché-positive, but **does not fix SciFact** (−0.0005) and only marginally FiQA. η ≥ 1.5 starts costing TREC. Adds ~0.16 ms/query (one extra feedback-doc pass to compute `A`). **Not the target fix.**

### Candidate 2 — query-local hard-negative contrast

`trust(t) = sigmoid( log-odds(top-F support) − log-odds(ranks F..F+120 support) )`, `weight(t) = expansion_weight · trust(t)`. **PRF2 standalone**: SciFact **+0.0149**, FiQA **+0.0168** — the strongest SciFact/FiQA fix found. **But TREC standalone −0.0213**: on a dense-relevance collection (493 rel/query) ranks 60–180 are *still mostly relevant*, so genuine expansion terms have high near-tail support too → `trust ≈ 0.5` → the useful expansion is halved. Adding a `floor` on `trust` trades the fix away linearly. **Fails the TREC guardrail by 7×.**

### Candidate 3 — feedback-depth stability demotion (`p_stab_demote`)

An expansion term present in `< 2` of the top `feedback_docs/6` (=10) feedback docs (equivalently: absent from the F=10 checkpoint — monotonicity collapses the 4-checkpoint rule to this one test) keeps only `stab_demote` of its weight.

- **PRF2 standalone**, `stab_demote=0.3`: TREC **+0.0022**, SciFact +0.0051, FiQA +0.0091, every domain ≥ 0 (Pareto).
- **On the fusion**, `stab_demote=0.3`: **TREC −0.0044** (fails the 0.003 guardrail), SciFact +0.0016, FiQA +0.0016. The fusion amplifies the TREC cost and dilutes the SciFact/FiQA gain. Every `stab_demote ∈ [0.0, 0.5]` costs TREC −0.004…−0.005 on the fusion.

### Candidate 4 — weak-support expansion-mass cap

Shrink the flat `expansion_weight` by `min(1, Σ sel / τ)`. **Zero effect on every dataset** — unlike RM3, PRF2's expansion mass already scales with the number of surviving terms (`M · expansion_weight`, no `|Q|` rescale), so there is no fixed-mass pathology to cap.

### Best combination and verdict

`p_anchor_eta=2.0` + `p_stab_demote=0.5` on the fusion: TREC **−0.0024** (inside the tolerable 0.003), every other domain +0.0004…+0.0031, catastrophic queries (Δ≤−0.20, 7 datasets) 142 → 129. But the SciFact fix is +0.0007 (not material), it costs TREC a real (if tolerable) 0.0024 and ~0.16 ms/query, and it stacks two mechanisms.

**Round-1 decision: GENUINE NEGATIVE — nothing shipped.** No single low-capacity *feedback-set* mechanism materially reduces *both* the SciFact and FiQA fusion regressions without violating the TREC guardrail. `p_stab_demote` / `p_anchor_eta` stay opt-in (default off = byte-identical).

## N. Round 2 — result-side PRF2 regularization → P3 SHIPPED

`FINAL_PRF2_ROBUSTNESS_LOG.md` (plan `CLAUDE_FINAL_PRF2_ROBUSTNESS_PASS.md`). Round 2 targets *result-level* drift — a candidate over-promoted by expansion-term matches despite weak original-query evidence — rather than more feedback-set conservatism. Three regularizers on the PRF2 arm of `prf2_rm3_fusion_score` (all default 0 = frozen):

- **P1** per-document expansion cap `S' = S_orig + min(S_exp, ρ·(S_orig + 0.01·S^BM25_top1))` (`p_exp_cap_rho`): **GENUINE NEGATIVE**. ρ=0.5 → SciFact +0.0063 / FiQA +0.0033 and big catastrophic-query cuts, but TREC −0.019; ρ=1.0 TREC-safe (−0.001) + Touché +0.010 but FiQA +0.0002. No ρ fixes both targets within the guardrail.
- **P2** BM25-rank prior on the PRF2 arm only, `R*(d) = 1/(60+r_PRF2) + β/(60+r_BM25)` (`p_bm25_reg_beta`): **GENUINE NEGATIVE**. β=0.2 → FiQA +0.0040 but TREC −0.006; β=0.1 inside guardrail but sub-material. (Distinct from round-1's outer `RRF(PRF2,RM3,BM25)` — regularizes only the one unstable arm — but hits the same wall.)
- **P3** result-side coverage modulation: `S_exp ·= 0.5 + 0.5·C(d,q)^γ`, `C(d,q) = Σ_{t∈q∩d}IDF(t)/Σ_{t∈q}IDF(t)` (`p_cov_gamma`): **GENUINE IMPROVEMENT · SHIPPED at γ=0.25.**

P3 γ grid, Δ vs the shipped adaptive-RM3 fusion: guardrail-feasible set {0, 0.15, 0.25} (γ≥0.35 → TREC < −0.003), γ=0.25 dominates. **γ=0.25**: SciFact −0.0229→−0.0174 (+0.0055), FiQA −0.0231→−0.0187 (+0.0044), NFCorpus −0.0005→+0.0013, Touché +0.0018, Quora +0.0002, SCIDOCS +0.0005, ArguAna −0.0003; TREC-COVID dev nDCG@10 0.75013→0.74732 (−0.0028, MAP +0.00002). Mean domain gain vs BM25 +0.0093→+0.0107, worst −0.0231→−0.0187, +dom 3→4, catastrophic queries (Δ≤−0.20, 8 collections) 251→236. Zero index bytes, +0.05 ms/query (dense O(1) probe), LODO-stable (γ=0.25 is the guardrail-feasible pick holding out any non-TREC domain). No stack beats P3 alone inside the guardrail. `retrieve.py` `_PRF2_COV_GAMMA = 0.25`; frozen ranking digest `e10e36ef…` → `dd8360661f5fff64…`, reference run `runs/codex_audit/p3_ship_full.{json,trec}`.
