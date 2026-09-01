# Aditya reconstruction — final campaign

**Started 2026-09-02.** Goal: faithfully test the parts of Aditya's
architecture we have **not** yet reproduced — above all the *upstream
title → feedback* interaction. No hidden submissions during this
campaign. No generic retrieval research. One variable at a time.

Branch: `student-aditya-recon` (from `leadi3-frozen` = `student-aditya-leadbonus` HEAD `4acbf9e`).

---

## Immutable references

### B0 — `student-competition`, tag `crossdataset-score-baseline`

```
hidden nDCG@10 = 0.2128   MAP@10 = 0.1180   index = 10,437,774 B
BM25 k1=1.8 b=0.6 ; RRF(BM25 0.30, PRF2* 1.00, adaptive-RM3 0.65) ; c=60 depth=100
ranking_sha256 (TREC-COVID) = b68f81b36bf00e43ca1e0f1cb568a740a2bbc2e7a5d3a5eb2a0bacad4346d02f
```

### LEADI3 — `leadi3-frozen`, final-only lead bonus (CURRENT BEST OFFLINE)

```
score(d) = B0_RRF(d) + 0.003 * (Σ_{t∈q∩lead(d)} idf(t) / Σ_{t∈q} idf(t))
           ^ applied ONLY after B0's full BM25/PRF2/RM3 fusion
lead: first 12 analysed tokens, top-8 by IDF, C++ capture, forward-rank codec
ranking_sha256 (TREC-COVID) = 9a9e872a3af181b3b00d4a314c2d46b24c34ec473cc9e6d27e627a7ba3109d83
local index = 16,397,770 B (+4.74% vs B0) ; build ~10.2 s ; query median ~2.85 ms ; p95 ~3.69 ms
_LEAD_BONUS = 0 reproduces B0 exactly.
```

Cross-dataset (real `retrieve()`, nDCG@10):

| | TREC | Touché | Cranf | CACM | ArguAna | SCIDOCS | SciFact | FiQA | NFCorpus |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B0        | 0.7409 | 0.4509 | 0.3012 | 0.4796 | 0.3496 | 0.1535 | 0.6775 | 0.2301 | 0.3310 |
| LEADI3    | 0.7422 | 0.4604 | 0.3108 | 0.4768 | 0.3502 | 0.1576 | 0.6648 | 0.2347 | 0.3330 |
| Aditya    | 0.7438 | 0.4533 | 0.3322 | 0.4942 | 0.3425 | 0.1555 | —      | —      | —      |
| Δ LEADI3−B0 | +0.0013 | +0.0095 | +0.0095 | −0.0028 | +0.0006 | +0.0042 | −0.0127 | +0.0046 | +0.0020 |

TREC-COVID dev MAP@10: B0 0.019517 → LEADI3 0.019652.

At/above Aditya on TREC, Touché, SCIDOCS. Open gaps: Cranfield −0.021,
CACM −0.017 (diagnostics, **not** the objective).

### best reconstructed-Aditya candidate — TBD (this campaign)

---

## Aditya's revealed architecture (facts)

- **Analyzer**: lowercase, split non-alphanumeric, Porter, English stopwords,
  question words (what/how/which/who) also stopped.
- **Index**: SPIMI, front-coded dict, gap+vbyte postings, per posting
  {6-bit body tf, 2-bit title tf}, title = first 12 tokens, 1-byte
  log-quantised doc length, no positions, small forward index of top
  TF×IDF terms/doc for feedback.
- **First pass**: BM25+ + additive title/lead bonus.
- **RM3**: first-pass pool ~250; top `fb_docs` pseudo-relevant;
  Dirichlet-smoothed P(w|d); IDF-weighted expansion term selection;
  original+expansion mixture; local rerank of the pool; then a full
  second BM25 pass over the mixed query.
- **Feedback-doc weighting**: `w_i = s_i / Σ_j s_j`, `s_i` = the BM25+ +
  title first-pass score (NOT softmax).

The interaction never faithfully tested: **title signal upstream** → it
perturbs the first-pass ranking → feedback docs → feedback weights →
expansion terms → second-pass retrieval.

---

## Experimental discipline

Each phase: HYPOTHESIS / BASE / ONLY VARIABLE / HELD CONSTANT, then the
full table (TREC nDCG+MAP, Touché, Cranfield, CACM, SciFact, FiQA,
NFCorpus, ArguAna, SCIDOCS, Quora, equal-domain avg, catastrophic count,
ranking hash, persisted bytes, build/load time, query mean/median/p95).

MEASURED FACT / INFERENCE / HYPOTHESIS kept distinct.

---

## PHASE 1 — move the existing lead signal upstream

**HYPOTHESIS.** Aditya's title bonus rides the *first pass*, so it changes
which docs are pseudo-relevant and therefore the whole RM3/PRF2 feedback
pipeline. Applying our existing (identical) IDF lead-coverage term to the
first-pass BM25 score — before feedback-doc selection — will help more, or
differently, than applying it only to the final fused score. Especially
on Cranfield/CACM.

**BASE**: `student-aditya-recon` from `leadi3-frozen`.

**ONLY VARIABLE**: where `w · coverage(d,q)` is added —
`_LEAD_UPSTREAM_W` (first-pass BM25 score, feeding feedback selection +
BM25 arm + RM3 posterior + rescore-pool selection) vs `_LEAD_BONUS`
(final fused score only).

**HELD CONSTANT**: the lead membership sets (frozen LEADI3 top-8), the
coverage function `Σ_{t∈q∩lead(d)} idf(t) / Σ_{t∈q} idf(t)`, all B0
BM25/PRF2/RM3 params, RRF weights, c, depth, analyzer, index bytes.

### Which components consume the modified first pass

`prf2_rm3_fusion_score` computes ONE first-pass BM25 feedback set
(`feedback_set`, `initial`). The upstream bonus is added to every
`scratch[doc]` there, before `partial_sort`, so `initial` (and everything
derived from it) changes:

- **BM25 arm** = depth-k prefix of `initial` — YES
- **RM3 posterior P(d|q)** = softmax over `initial[i].second` — YES
- **PRF2 feedback docs** = `initial[0..F_p)` — YES
- **RM3 feedback docs** = `initial[0..F_r)` — YES
- **shared rescore pool** = `initial[0..rescore_pool)` — YES (selection;
  the pool docs are then re-scored by the expansion query *without* the
  bonus — first-pass only, matching "title bonus is the first pass")

The final RM3/PRF2 expansion rescore and the RRF fusion math are
untouched.

### Systems

- **P1-A** control: `_LEAD_UPSTREAM_W=0`, `_LEAD_BONUS=0.003` → must
  reproduce hash `9a9e872…`.
- **P1-B** upstream-only: `_LEAD_UPSTREAM_W=w`, `_LEAD_BONUS=0`, small
  weight sweep (BM25 score scale ≠ RRF scale — inspect the BM25 score
  distribution first, do NOT reuse 0.003).
- **P1-C** both: best safe `w` + `_LEAD_BONUS=0.003`.

### Acceptance

TREC ≥ ~0.738, Touché ≥ ~0.450, keep FiQA/SCIDOCS/NFCorpus gains if
possible, SciFact not materially worse than −0.0127, any Cranfield/CACM
improvement is especially interesting. If upstream is clearly negative,
reject and keep final-only LEADI3.

### Results

_(pending)_

---

## PHASE 2 — true 2-bit title TF          _(gated on Phase 1)_
## PHASE 3 — BM25+ in the title-aware pipeline   _(gated)_
## PHASE 4 — raw vs softmax feedback weighting after the correct first pass  _(gated)_
## PHASE 5 — Aditya-style score-level BM25/RM3 mixing   _(gated)_
## PHASE 6 — analyzer deltas (query stopwords)   _(lowest priority)_

---

## Final recommendation

_(pending — ranked among B0 / LEADI3 / best reconstructed candidate, with
an explicit call for the single remaining hidden probe)_
