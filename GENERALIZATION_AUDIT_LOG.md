# Cross-Dataset Generalization Audit

Status: **8 collections evaluated frozen (6-dataset audit + Quora 523k + Touché v2 383k). Two generalization fixes shipped: (1) M-adaptive RM3 (§K) — fixes the Quora corrected-RM3 collapse (−0.29 → −0.003 vs BM25), byte-identical on TREC-COVID + 6 datasets; (2) P3 result-side PRF2 coverage modulation (`FINAL_PRF2_ROBUSTNESS_LOG.md`, `_PRF2_COV_GAMMA = 0.25`) — SciFact +0.0055 / FiQA +0.0044, TREC-COVID −0.0028 (inside guardrail). Frozen ranking digest now `dd8360661f5fff64…`.** CQADupStack Android still deferred (5.34 GB upstream archive). Robust04 abandoned (licensed disks 4/5 unobtainable).  
Frozen reference: git `f544589`, tags `generalization-baseline-0.7501` / `robust-prf-baseline-0.7501`  
Production ranker: BM25 (`k1=2.4`, `b=0.6`) -> shared PRF2/RM3 -> two-arm RRF (`PRF2=1.0`, `RM3=0.4`, `c=60`, depth 100)

## Executive finding

The current ranker shows **moderate, material TREC-COVID overfit**. Its engineering transfers extremely well, but its ranking advantage does not. Frozen fusion gains `+0.08162` nDCG@10 over BM25 on TREC-COVID and `+0.04241` on Touché v2, yet loses on SciFact (`-0.02290`), FiQA (`-0.02313`), SCIDOCS (`-0.00472`), marginally on NFCorpus (`-0.00049`), and **catastrophically on Quora (`-0.09951`)**.

The Quora run (§H) **isolates the mechanism**: PRF2 stays within `0.0036` nDCG of BM25, but corrected RM3 loses `0.29288` and destroys 3,790 / 10,000 queries by ≥ 0.20. The fusion loss is almost entirely the RM3 arm dragging through RRF. Touché v2 (§I) — also terse-query, also a large corpus — shows RM3 as the *best* single arm, so query length and corpus size are not the cause. The distinguishing condition is **one near-paraphrase relevant document surrounded by a coherent cluster of similar-but-nonrelevant documents that pseudo-feedback mistakes for the information need**.

This falsifies “feedback is universally safe”, “low relevance density alone causes failure”, and “terse queries cause failure”. The defensible conclusion:

> Feedback is workload-sensitive, and **corrected RM3 specifically can drift to a coherent wrong cluster** when there is no genuine multi-document relevant signal in the feedback set. PRF2 is far more robust to this. Cheap query-level confidence features tested so far do not gate it reliably.

No production ranking code has been changed. The next work targets the RM3 estimator directly (Steps 3–8 of `CODEX_ROBUST04_PRF_GENERALIZATION_PLAN.md`), starting with RM3 original-query preservation and feedback-depth robustness, under the full 8-dataset acceptance protocol with the TREC guardrails.

## A. Reproducibility and dataset profiles

The external data is research-only and ignored from the assignment package. The exporter deterministically uses `title + ". " + text` when a title exists and records source fields, conversion policy, hashes, and descriptive statistics in each dataset's `meta.json`. The local TREC control references the exact assignment corpus/queries/qrels, avoiding a punctuation-induced corpus mismatch in the BEIR export.

| Dataset | Docs | Queries | Mean rel/query | Mean query tokens | Domain / query type |
|---|---:|---:|---:|---:|---|
| TREC-COVID local control | 171,332 | 50 | 493.46 | 10.60 | biomedical topics; dense relevance |
| NFCorpus test | 3,633 | 323 | 38.19 | 3.29 | biomedical/nutrition; short queries |
| SciFact test | 5,183 | 300 | 1.13 | 12.51 | scientific claim/evidence |
| ArguAna | 8,674 | 1,406 | 1.00 | 193.55 | long argumentative counterarguments |
| FiQA test | 57,638 | 648 | 2.63 | 10.94 | finance questions |
| SCIDOCS | 25,657 | 1,000 | 4.93 | 9.44 | scientific citation-related relevance |

## B. Frozen zero-shot transfer

No BM25, PRF2, RM3, or fusion parameter was changed between datasets.

### nDCG@10

| Dataset | BM25 | PRF2 | RM3 | Fusion | Fusion - BM25 |
|---|---:|---:|---:|---:|---:|
| TREC-COVID | 0.66851 | 0.73954 | 0.73088 | **0.75013** | **+0.08162** |
| NFCorpus | **0.33070** | 0.32834 | 0.33036 | 0.33021 | -0.00049 |
| SciFact | **0.68378** | 0.65847 | 0.67167 | 0.66088 | -0.02290 |
| ArguAna | 0.34990 | 0.34920 | 0.30626 | **0.35490** | +0.00500 |
| FiQA | **0.24213** | 0.21047 | 0.21595 | 0.21900 | -0.02313 |
| SCIDOCS | **0.15804** | 0.15321 | 0.15252 | 0.15332 | -0.00472 |

Across these six datasets, current fusion has mean gain `+0.00590`, median gain `-0.00261`, worst gain `-0.02313`, two positive datasets and four negative datasets. The positive mean is dominated by TREC-COVID and therefore hides negative transfer.

### MAP@10

| Dataset | BM25 | PRF2 | RM3 | Fusion | Fusion - BM25 |
|---|---:|---:|---:|---:|---:|
| TREC-COVID | 0.016884 | 0.019221 | 0.018755 | **0.019473** | +0.002589 |
| NFCorpus | 0.122899 | 0.121442 | **0.124411** | 0.122378 | -0.000522 |
| SciFact | **0.632013** | 0.605626 | 0.622575 | 0.607092 | -0.024921 |
| ArguAna | 0.228506 | 0.228255 | 0.194795 | **0.231209** | +0.002703 |
| FiQA | **0.182277** | 0.154734 | 0.164661 | 0.160861 | -0.021416 |
| SCIDOCS | **0.091610** | 0.088240 | 0.089873 | 0.088866 | -0.002744 |

The private-benchmark symptom—excellent latency/memory but weaker nDCG than competing systems—is therefore consistent with ranking transfer failure rather than an implementation bottleneck.

## C. Per-query failure analysis

“Unchanged” includes ties, most commonly queries for which both systems score zero or rank the same relevant documents.

| Dataset | Helped | Hurt | Unchanged | Mean delta | Median delta | Worst query (delta) | Best query (delta) |
|---|---:|---:|---:|---:|---:|---|---|
| TREC-COVID | 33 | 12 | 5 | +0.08162 | +0.05845 | `11` (-0.18520) | `2` (+0.58612) |
| NFCorpus | 79 | 77 | 167 | -0.00049 | 0 | `PLAIN-291` (-0.35895) | `PLAIN-1320` (+0.30801) |
| SciFact | 23 | 49 | 228 | -0.02290 | 0 | `660` (-0.71094) | `577` (+0.56932) |
| ArguAna | 258 | 213 | 935 | +0.00500 | 0 | `test-health-dhghwapgd-pro02a` (-0.35621) | `test-economy-egppphbcb-con01a` (+0.43068) |
| FiQA | 80 | 152 | 416 | -0.02313 | 0 | `6849` (-0.61315) | `1297` (+0.63093) |
| SCIDOCS | 191 | 218 | 591 | -0.00472 | 0 | `0c8a...6530d` (-0.32098) | `3d501...663` (+0.24845) |

The negative averages are not caused by every query becoming slightly worse. They arise from a minority of large feedback failures, especially on SciFact and FiQA. This is exactly the risk profile a fallback policy should target.

## D. Diagnostic features and hypothesis tests

For each query the research harness records analyzer token/IDF statistics, normalized BM25 top-score separation/CV/entropy, PRF2-RM3 top-10/top-50/RBO disagreement, overlap of each feedback arm with BM25, and offline relevance labels. Qrel-derived fields are never used as runtime features.

Pooled correlations across 3,727 queries are only descriptive because datasets have different query counts and relevance structures. None of the cheap qrel-free confidence signals has a strong pooled linear relationship with fusion gain: the largest absolute Pearson coefficient among the tested runtime signals is only about `0.08`. This explains why a single global confidence threshold is unstable.

| Hypothesis | Status | Evidence |
|---|---|---|
| H1 relevance density | **WEAK / PARTIAL** | Dataset-level rel/query vs fusion gain: Pearson `0.960`, Spearman `0.371` across six datasets. TREC is a dominant endpoint; one-rel/query ArguAna still improves. Density is a risk prior, not a runtime decision rule. |
| H2 first-pass precision | **WEAK** | Large failures occur in sparse datasets and qrel-labeled top-feedback quality is associated with the mechanism, but a universal monotonic query-level relationship is not strong enough for a gate. |
| H3 BM25 score confidence | **REJECTED as a standalone gate** | Score-CV/separation correlations are weak. LODO-selected thresholds change feature/direction between folds and do not preserve held-out TREC. |
| H4 feedback disagreement | **REJECTED as a standalone gate** | PRF2/RM3 overlap and RBO correlations are near zero in pooled diagnostics; extreme disagreement alone does not identify help/hurt reliably. |
| H5 correlated drift | **WEAK / SUPPORTED at architecture level** | Adding BM25 to both feedback arms improves every tested dataset relative to current fusion, consistent with correlated feedback drift, but does not eliminate SciFact/FiQA regressions. |
| H6 analyzer/domain | **INCONCLUSIVE** | FiQA's BM25 is much stronger than both feedback arms, so that failure is not primarily an inability to retrieve lexically. `ir_datasets` requires downloading the complete 5.34 GB CQADupStack archive even for Android; the audit directive explicitly says not to front-load multi-GB downloads. |
| H7 query length | **REJECTED as a standalone explanation** | Very short NFCorpus is neutral, 10–13 token SciFact/FiQA are negative, and very long ArguAna is positive. Query length is not sufficient. |
| H8 multi-facet relevance | **INCONCLUSIVE** | No relevant-document term-vector dispersion diagnostic was exposed by the frozen production API; SCIDOCS's negative transfer is suggestive but not proof. |

## E. Robustness experiments

### E1. Conservative BM25 safety arm

Candidate formula: `RRF(PRF2=1.0, RM3=0.4, BM25=w)`, with the already computed first-pass BM25 ranking and `w in {0.1, 0.2, 0.3, 0.5}`. There are no qrel-derived runtime features and no dataset conditionals.

The safest TREC-compatible point is `w=0.1`:

| Dataset | BM25 | Current | Safety w=0.1 | Current-BM25 | Candidate-BM25 | Candidate-Current |
|---|---:|---:|---:|---:|---:|---:|
| TREC-COVID | 0.66851 | 0.75013 | **0.75036** | +0.08162 | +0.08185 | +0.00022 |
| NFCorpus | 0.33070 | 0.33021 | **0.33129** | -0.00049 | +0.00059 | +0.00108 |
| SciFact | **0.68378** | 0.66088 | 0.66170 | -0.02290 | -0.02207 | +0.00083 |
| ArguAna | 0.34990 | 0.35490 | **0.35532** | +0.00500 | +0.00542 | +0.00042 |
| FiQA | **0.24213** | 0.21900 | 0.22273 | -0.02313 | -0.01940 | +0.00373 |
| SCIDOCS | **0.15804** | 0.15332 | 0.15433 | -0.00472 | -0.00371 | +0.00101 |

TREC MAP@10 changes from `0.019473` to `0.019345` (`-0.000128`), inside the `0.0005` guardrail. nDCG improves slightly. Relative to current fusion, `w=0.1` improves nDCG on all six datasets and reduces negative datasets from four to three, but it does not make the worst domains BM25-safe.

LODO selection chooses `w=0.1` when each of the five non-TREC datasets is held out. When TREC is held out, the other datasets select `w=0.5`, which loses `0.01875` TREC nDCG versus current fusion. Thus the small safety arm is directionally robust, but weight selection without a visible TREC control does not satisfy the strongest held-out-domain claim.

Decision: **PROMISING, NOT YET ACCEPTED FOR PRODUCTION**. It is the best low-risk next candidate, but the audit's goal is to prevent negative transfer, not merely make every regression slightly smaller.

### E2. One-threshold confidence-gated feedback

Candidate form: select current fusion or BM25 using one qrel-free feature, one threshold, and dataset-level LODO selection. Threshold candidates came from training-query quantiles; selection optimized mean dataset gain with a worst-domain penalty and enforced the TREC guard whenever TREC was visible.

The all-dataset selected rule uses feedback for low/medium mean-query-IDF values and BM25 otherwise. It exactly preserves all 50 TREC queries and reduces several in-sample losses, but this is not credible generalization evidence: across LODO folds, selected features and directions vary. Most importantly, when TREC is held out, the learned rule sends all 50 TREC queries to BM25 and loses the full `0.08162` nDCG fusion gain.

Decision: **REJECTED**. The gate learns domain proxies rather than a stable notion of feedback trust.

## F. Systems transfer

All zero-shot fusion rankings were deterministic. No persisted format or production C++ changed.

| Dataset | Index bytes | Build s | Fusion mean ms/query | Fusion p95 ms/query |
|---|---:|---:|---:|---:|
| TREC-COVID | 16,887,659 | 5.782 | 2.706 | 3.677 |
| NFCorpus | 578,578 | 0.300 | 1.546 | 2.792 |
| SciFact | 787,018 | 0.232 | 1.096 | 1.352 |
| ArguAna | 1,177,937 | 0.418 | 2.441 | 3.846 |
| FiQA | 4,312,526 | 2.335 | 1.822 | 2.626 |
| SCIDOCS | 3,677,914 | 1.012 | 1.452 | 1.902 |

These are single zero-shot pass timings for cross-dataset profiling, not the 30-repetition acceptance benchmark. They are sufficient to confirm the private report's main point: compact indexing and query speed remain strengths. Peak RSS was not isolated per build/load phase by the current runner and is a remaining measurement limitation; no ranking conclusion relies on it.

The safety-arm experiment is offline over the first-pass BM25 ranking. A production implementation should return that already-computed ranking from the shared C++ PRF2/RM3 call; it must not trigger a second BM25 posting traversal. That design would add no persisted bytes and only a small third-arm RRF merge.

## G. Final conclusion and production decision

Classification: **3. Feedback is intrinsically workload-sensitive; BM25 fallback is the safest general solution.**

More precisely:

1. The current fusion is TREC-COVID-biased, but not catastrophically broken everywhere.
2. Relevance density explains part of the shift, not enough to hard-code or estimate it reliably at runtime.
3. Cheap confidence/disagreement features do not support a trustworthy universal gate yet.
4. A `w=0.1` BM25 safety arm is Pareto-improving versus current fusion on all audited datasets and preserves TREC, but still underperforms plain BM25 on the most adversarial sparse datasets.
5. Therefore the production system remains frozen at `f544589` until either the safety arm passes the remaining technical dataset or a stronger, still-low-capacity gate survives LODO including TREC.

## H. Quora RM3 failure reproduction (primary adversarial test)

Robust04 remains inaccessible (licensed disks 4/5; `ROBUST_PRF_GENERALIZATION_LOG.md`). The pivot to public large adversarial collections is decisive.

Frozen run: git `f544589`, `beir/quora/test`, **522,931 documents**, **10,000 queries**, 15,675 qrels, all binary relevance, mean 1.57 / median 1.0 relevant per query, mean query 9.5 whitespace tokens, mean doc 11.5 tokens (each doc is one short question; the single relevant doc is a near-paraphrase of the query). No parameter changed. Peak process RSS `~298 MiB`; index `8,702,695` bytes; build `1.44 s`; load `0.22 s`; fusion query mean `0.79 ms`, p95 `1.58 ms`; ranking deterministic.

### nDCG@10 / MAP@10

| System | nDCG@10 | MAP@10 | P@10 | MRR | ΔnDCG vs BM25 |
|---|---:|---:|---:|---:|---:|
| BM25 | **0.77919** | **0.72976** | 0.11919 | 0.76944 | 0 |
| PRF2 | 0.77559 | 0.72606 | 0.11881 | — | **-0.00360** |
| corrected RM3 | 0.48631 | 0.44531 | 0.07845 | — | **-0.29288** |
| PRF2 ⊕ RM3 (current fusion) | 0.67968 | 0.60874 | 0.11498 | — | **-0.09951** |
| + BM25 safety `w=0.1` | 0.68770 | — | — | — | -0.09149 |
| + BM25 safety `w=0.2` | 0.69589 | — | — | — | -0.08330 |
| + BM25 safety `w=0.3` | 0.70261 | — | — | — | -0.07658 |
| + BM25 safety `w=0.5` | 0.71361 | — | — | — | -0.06558 |

### Catastrophic-query analysis (`analyze_failure_tail.py`, vs BM25)

| System | helped | hurt | unchanged | Δ≤−0.05 | Δ≤−0.10 | Δ≤−0.20 | p10 Δ | median Δ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| PRF2 | 133 | 336 | 9,531 | 230 | 174 | 114 | 0.00 | 0.00 |
| **RM3** | **179** | **3,926** | **5,895** | **3,912** | **3,885** | **3,790** | **-1.00** | 0.00 |
| fusion | 265 | 2,640 | 7,095 | 2,485 | 2,315 | 2,067 | -0.50 | 0.00 |

**Mechanism isolated.** PRF2 is within ~0.0036 nDCG of BM25 (safe). corrected RM3 loses ~0.293 nDCG and destroys 3,790 of 10,000 queries by ≥ 0.20. The fusion's −0.09951 is almost entirely RM3 drag through the RRF `w=0.4` arm. Increasing the BM25 safety weight helps only marginally (`w=0.1` → +0.008 vs current, still −0.091 vs BM25; `w=0.5` still −0.066): **the safety arm cannot rescue a catastrophically wrong RM3 arm, only dilute it**. The fix must attack RM3 directly.

Classification: **GENUINE NEGATIVE** — a real, reproducible generalization failure of corrected RM3 on extreme-sparse-relevance / near-duplicate-target workloads. The generic RM3 collapse (not a Quora artefact) is the target of Steps 3–8.

## I. Touché v2 — large adversarial validation (feedback still positive)

Frozen run: git `f544589`, `beir/webis-touche2020/v2`, **382,545 documents**, **49 queries** (title only, e.g. *"Should teachers get tenure?"*), 2,214 qrels graded 0/1/2, mean 19.0 / median 19 relevant per query, mean query 6.6 tokens, mean doc 294 tokens (argumentative debate posts). No parameter changed. **Peak process RSS `1.38 GiB`** (686 MB corpus, 4-worker build) — well under the 8 GB evaluator budget. Index `61,320,886` bytes; build `24.4 s`; load `2.0 s`; fusion query mean `2.98 ms`, p95 `4.37 ms`; ranking deterministic.

| System | nDCG@10 | MAP@10 | P@10 | MRR | ΔnDCG vs BM25 |
|---|---:|---:|---:|---:|---:|
| BM25 | 0.37540 | 0.14863 | 0.3612 | 0.6548 | 0 |
| PRF2 | 0.40822 | 0.16325 | 0.3592 | 0.7434 | **+0.03282** |
| corrected RM3 | 0.41116 | 0.16202 | 0.3714 | 0.7354 | **+0.03576** |
| PRF2 ⊕ RM3 (current fusion) | **0.41780** | **0.16853** | 0.3796 | 0.7313 | **+0.04241** |
| + BM25 safety `w=0.1` | 0.41313 | — | — | — | +0.03773 |
| + BM25 safety `w=0.3` | 0.42637 | — | — | — | +0.05098 |

Per-query fusion: helped 33, hurt 15, unchanged 1; Δ≤−0.20 on 3 queries; worst −0.4561. RM3 alone: hurt 19, Δ≤−0.20 on **1** query, worst −0.2048.

**Touché does NOT reproduce the failure.** Terse queries + a large corpus are not sufficient conditions for RM3 collapse: on Touché, RM3 is the single best arm. The distinguishing factor of the Quora failure is therefore not query length or corpus size, but **(a) ~1 relevant document per query that is a near-lexical-paraphrase of the query, and (b) a dense cluster of similar-but-nonrelevant questions dominating the feedback set** — exactly the "coherent but wrong pseudo-relevant cluster" hypothesis. Touché's 19 rel/query with graded judgements and long documents gives feedback a real relevant signal to lock onto.

## J. Updated frozen cross-domain table (8 collections, one global parameter set)

| Dataset | rel/q | BM25 | PRF2 | RM3 | fusion | fus−BM25 | RM3−BM25 |
|---|---:|---:|---:|---:|---:|---:|---:|
| TREC-COVID | 493 | 0.66851 | 0.73954 | 0.73088 | **0.75013** | **+0.08162** | +0.06237 |
| Touché v2 | 19.0 | 0.37540 | 0.40822 | 0.41116 | **0.41780** | **+0.04241** | +0.03576 |
| ArguAna | 1.0 | 0.34990 | 0.34920 | 0.30626 | **0.35490** | +0.00500 | −0.04364 |
| NFCorpus | 38.2 | **0.33070** | 0.32834 | 0.33036 | 0.33021 | −0.00049 | −0.00034 |
| SCIDOCS | 4.9 | **0.15804** | 0.15321 | 0.15252 | 0.15332 | −0.00472 | −0.00552 |
| SciFact | 1.1 | **0.68378** | 0.65847 | 0.67167 | 0.66088 | −0.02290 | −0.01211 |
| FiQA | 2.6 | **0.24213** | 0.21047 | 0.21595 | 0.21900 | −0.02313 | −0.02618 |
| **Quora** | **1.6** | **0.77919** | 0.77559 | **0.48631** | 0.67968 | **−0.09951** | **−0.29288** |

Fusion vs BM25: mean +0.00224, median −0.00261, **worst −0.09951**, 3 positive / 5 negative. RM3 vs BM25: mean −0.03533, worst −0.29288. RM3 helps materially only where feedback has a genuine multi-document relevant signal (TREC-COVID, Touché); everywhere else it is neutral-to-catastrophic.

## K. Shipped fix — M-adaptive RM3 original-query preservation

Full diagnosis, grids, and acceptance protocol in `ROBUST_PRF_GENERALIZATION_LOG.md` §C–§L.

The Quora RM3 collapse is a **term-weighting pathology** (new `Index.rm3_diagnostics()`): the `min_support` gate + short feedback docs leave `M = 1–2` surviving expansion candidates (every other collection keeps all 15 on 100 % of queries), and RM3's `λ`-interpolation + `|Q|` rescale then allocate a fixed `|Q|·(1−λ)/λ` units of expansion mass to those 1–2 generic terms — each ending with 2–11× the weight of a whole query term.

Fix (`submission/cpp/custom_scorer.cpp`, `retrieve.py::_RM3_ADAPT_TARGET = 15`): `λ_eff = 1 − (1−λ_base)·min(1, M / feedback_terms)`. `M ≥ feedback_terms` ⇒ the frozen model exactly.

| | current | **shipped (adaptive)** |
|---|---:|---:|
| TREC-COVID nDCG@10 / MAP@10 | 0.75013 / 0.019473 | **0.75013 / 0.019473** (byte-identical `.trec`) |
| Touché / SciFact / FiQA / NFCorpus / ArguAna / SCIDOCS | — | **byte-identical, 0 queries changed** |
| Quora nDCG@10 vs BM25 | −0.09951 | **−0.00346** |
| mean domain gain vs BM25 | −0.0027 | **+0.0093** |
| worst domain gain | −0.0995 | **−0.0231** (FiQA, unchanged) |
| catastrophic queries (Δ≤−0.20, all 8) | 2209 | **251** |
| index bytes / query latency / build | 16,887,659 / ~2.4 ms / ~5 s | **unchanged** |

### PRF2 SciFact/FiQA drift — investigated, GENUINE NEGATIVE

After the RM3 fix, SciFact (−0.02290) and FiQA (−0.02313) are the worst domains, and on both **PRF2 alone is the weaker feedback arm** — this is PRF2 topic drift, not RM3. New tooling `Index.prf2_diagnostics()` + `Index.rescore_query()` + `scripts/generalization/analyze_prf2_drift.py`. Four low-capacity PRF2-internal mechanisms tested **on the fusion**, one global parameter set (`ROBUST_PRF_GENERALIZATION_LOG.md` §M):

| mechanism | SciFact | FiQA | TREC | verdict |
|---|---:|---:|---:|---|
| IDF-anchored feedback docs (`p_anchor_eta`) | −0.0005 | +0.0018 | **+0.0016** | doesn't fix the targets |
| hard-negative contrast | **+0.0149**\* | **+0.0168**\* | **−0.0213**\* | \*PRF2-standalone; destroys TREC |
| feedback-depth stability (`p_stab_demote`) | +0.0016 | +0.0016 | **−0.0044** | fails TREC guardrail on the fusion |
| weak-support mass cap | 0 | 0 | 0 | no effect (PRF2 has no fixed-mass pathology) |

Dense-relevance TREC-COVID feedback makes every "trust the deep feedback less" heuristic backfire — the same reason a flat RM3 λ failed. Round-1: **nothing shipped**; the two knobs stay opt-in (default off = byte-identical).

### PRF2 SciFact/FiQA drift — round 2 (result-side), P3 SHIPPED

`FINAL_PRF2_ROBUSTNESS_LOG.md` (plan `CLAUDE_FINAL_PRF2_ROBUSTNESS_PASS.md`). Round 2 attacks *result-level* drift — a candidate over-promoted by expansion-term matches despite weak original-query evidence — not feedback-set conservatism. Three result-side regularizers on the PRF2 arm of `prf2_rm3_fusion_score` (all default 0 = frozen):

| mechanism | verdict |
|---|---|
| P1 per-doc expansion cap (`p_exp_cap_rho`) | GENUINE NEGATIVE — ρ=0.5 helps SciFact/FiQA + slashes catastrophic queries but TREC −0.019; ρ=1.0 TREC-safe but doesn't fix FiQA |
| P2 BM25-rank prior on the PRF2 arm only (`p_bm25_reg_beta`) | GENUINE NEGATIVE — same wall (β=0.2 → TREC −0.006; β=0.1 inert) |
| **P3 result-side coverage modulation (`p_cov_gamma`)** | **GENUINE IMPROVEMENT · SHIPPED at γ=0.25** |

P3 scales each candidate's expansion score by `0.5 + 0.5·C(d,q)^0.25`, `C` = IDF-weighted original-query coverage of the doc. Fusion, one global set: **SciFact −0.0229 → −0.0174 (+0.0055), FiQA −0.0231 → −0.0187 (+0.0044)**, NFCorpus flips positive, Touché/Quora/SCIDOCS ≥ 0; TREC-COVID dev nDCG@10 0.75013 → 0.74732 (−0.0028, inside the 0.003 guardrail; MAP +0.00002). Mean domain gain vs BM25 +0.0093 → +0.0107, worst −0.0231 → −0.0187, catastrophic queries (Δ≤−0.20, 8 collections) 251 → 236. Zero index bytes, +0.05 ms/query, LODO-stable. `retrieve.py` `_PRF2_COV_GAMMA = 0.25`; new frozen ranking digest `dd8360661f5fff64…`.

## Artifacts

- `scripts/generalization/export_beir_dataset.py`: deterministic BEIR conversion and fingerprints.
- `scripts/generalization/register_existing_dataset.py`: exact local-control registration.
- `scripts/generalization/run_transfer.py`: frozen zero-shot evaluator.
- `scripts/generalization/evaluate_robustness.py`: safety-arm grid and per-query diagnostics.
- `scripts/generalization/analyze_transfer.py`: transfer aggregation and correlations.
- `scripts/generalization/tune_robust_policy.py`: one-threshold dataset-level LODO gate.
- `runs/generalization/*.zero_shot.json`: full aggregate/per-query frozen results.
- `runs/generalization/*.robustness.json`: policy grid and diagnostic records.
- `runs/generalization/summary.json`: machine-readable aggregate audit.
- `runs/generalization/gated_policy.json`: confidence-gate LODO evidence.

Verification: `87 passed, 1 skipped` (`pytest -q`); `git diff --check` clean; baseline tag present; all research data, reports, scripts, and tests are marked `export-ignore` for the Moodle archive. Production `submission/` files are unchanged.

## Remaining bounded work

- **RM3 robustification** (`ROBUST_PRF_GENERALIZATION_LOG.md`): deep Quora RM3 diagnosis → original-query-preservation grid → feedback-depth robustness → anchored feedback-doc weighting → hard-negative contrast → adaptive RM3 shrinkage. One global parameter set across all 8 datasets; TREC guardrails (nDCG loss ≤ 0.003, MAP loss ≤ 0.0005).
- Complete CQADupStack Android only when the 5.34 GB shared archive is already cached.
- If a robust RM3 (or a small BM25 safety arm) is accepted, expose the existing first-pass BM25 ranking from the shared C++ scorer (no second traversal) and run the 30× TREC latency/RSS regression before production acceptance.
