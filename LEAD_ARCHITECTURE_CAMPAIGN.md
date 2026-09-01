# lead-architecture study — final campaign

**Started 2026-09-02.** Goal: faithfully test the parts of the top public entry's
architecture we have **not** yet reproduced — above all the *upstream
title → feedback* interaction. No hidden submissions during this
campaign. No generic retrieval research. One variable at a time.

Branch: `student-lead-arch` (from `leadi3-frozen` = `student-lead-bonus` HEAD `4acbf9e`).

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
| the top public entry    | 0.7438 | 0.4533 | 0.3322 | 0.4942 | 0.3425 | 0.1555 | —      | —      | —      |
| Δ LEADI3−B0 | +0.0013 | +0.0095 | +0.0095 | −0.0028 | +0.0006 | +0.0042 | −0.0127 | +0.0046 | +0.0020 |

TREC-COVID dev MAP@10: B0 0.019517 → LEADI3 0.019652.

At/above the top public entry on TREC, Touché, SCIDOCS. Open gaps: Cranfield −0.021,
CACM −0.017 (diagnostics, **not** the objective).

### best reconstructed lead-arch candidate — TBD (this campaign)

---

## the top public entry's revealed architecture (facts)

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

**HYPOTHESIS.** the top public entry's title bonus rides the *first pass*, so it changes
which docs are pseudo-relevant and therefore the whole RM3/PRF2 feedback
pipeline. Applying our existing (identical) IDF lead-coverage term to the
first-pass BM25 score — before feedback-doc selection — will help more, or
differently, than applying it only to the final fused score. Especially
on Cranfield/CACM.

**BASE**: `student-lead-arch` from `leadi3-frozen`.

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

Harness: `scripts/quality/lead_recon.py` — real production `retrieve()`,
index reloaded per config, 9 collections (quora has no LEADI3 lead.bin →
inert, run only on finalists). `eqavg` = mean nDCG@10 over the 7 BEIR
collections (TREC/Touché/SciFact/FiQA/NFCorpus/ArguAna/SCIDOCS); `proxy`
= PW-weighted (`noprf2.PW`); `cat20` = queries Δ≤−0.20 vs B0.
_LEAD_WINDOW=12, top-8, frozen LEADI3 lead sets throughout.

**P1-A control** (`_LEAD_UPSTREAM_W=0`, `_LEAD_BONUS=0.003`): ranking hash
`9a9e872…`, reproduces the frozen LEADI3 fingerprint exactly (Δ vs B0
identical to §refs). MEASURED FACT: the infra is byte-safe.

**P1-B — upstream-only** (`_LEAD_BONUS=0`), first-pass BM25 score
distribution first (median over 40 q): top1 22–34, r10 13–25, r50 8–20,
r250 4–15, so coverage∈[0,1] · w with w∈{0.5,1,2,4,8} spans "nudge a tail
doc a few ranks" to "near-dominating for a full-coverage doc".

| Δ nDCG@10 vs B0 | TREC | Touché | SciFact | FiQA | NFC | ArguAna | SCIDOCS | Cranf | CACM | eqavg | proxy | cat20 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **P1-A** final-only | +0.0013 | **+0.0095** | −0.0127 | +0.0046 | +0.0020 | +0.0006 | +0.0042 | **+0.0095** | −0.0028 | **+0.0012** | +0.0018 | 31 |
| P1-B u0.5 | **−0.0072** | −0.0023 | −0.0026 | −0.0001 | 0.0 | 0.0 | +0.0007 | +0.0001 | −0.0040 | −0.0015 | −0.0019 | 5 |
| P1-B u1.0 | −0.0064 | −0.0025 | −0.0042 | −0.0003 | +0.0005 | −0.0003 | +0.0013 | +0.0053 | −0.0059 | −0.0015 | −0.0020 | 10 |
| P1-B u2.0 | +0.0044 | **−0.0098** | −0.0049 | −0.0005 | −0.0006 | −0.0004 | +0.0012 | +0.0042 | −0.0058 | −0.0013 | −0.0021 | 15 |
| P1-B u4.0 | +0.0044 | **−0.0132** | −0.0030 | +0.0004 | 0.0 | −0.0002 | +0.0021 | +0.0031 | +0.0021 | −0.0012 | −0.0022 | 19 |
| P1-B u8.0 | −0.0086 | −0.0091 | −0.0078 | +0.0023 | +0.0012 | +0.0005 | +0.0021 | **+0.0078** | −0.0013 | −0.0025 | −0.0037 | 27 |

fingerprint dist to the top public entry: B0 0.0600, P1-A **0.0574**, every P1-B
0.064–0.073.

**MEASURED FACT — P1-B (upstream-only) is a net negative at every weight.**
- eqavg and proxy are *below B0* for all w (P1-A is above both).
- **Touché is hurt monotonically** by upstream placement (−0.002 → −0.013),
  the exact mirror of P1-A where Touché is the biggest gain (+0.0095).
- No weight holds both public guardrails: u0.5/u1.0 fail TREC (0.734);
  u2.0/u4.0 pass TREC but fail Touché (0.441/0.438 ≪ 0.450).
- The only consistent positive is Cranfield (+0.003…+0.008 at w≥1) — and
  it's smaller than P1-A's +0.0095, on a zero-weight diagnostic.
- cat20 is *lower* than P1-A (5–27 vs 31): upstream perturbs less
  catastrophically, it just doesn't help.

**INFERENCE.** In B0's *plain-Okapi-BM25 + softmax-RM3* first pass, letting
the title signal choose feedback docs pulls title-keyword-matching docs
into the pseudo-relevant pool at the expense of genuine body-relevant
docs. Touché — where PRF/RM3 expansion does the most work — is hit
hardest. P1-A works precisely *because* it is a gentle final nudge that
leaves B0's tuned feedback pipeline untouched. This does **not** by itself
settle Phases 3–4: the top public entry's first pass is BM25+ **and** raw-score feedback
weighting, a differently-shaped distribution; the isolated test here is
title-upstream into *our* pipeline, not his.

**P1-C — upstream + final** (`_LEAD_UPSTREAM_W=w`, `_LEAD_BONUS=0.003`),
Δ nDCG@10 vs B0 (9 collections, quora omitted):

| | TREC | Touché | SciFact | FiQA | NFC | ArguAna | SCIDOCS | Cranf | CACM | eqavg(B0=.4191) | cat20 | the top public entry-dist |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **P1-A** | +0.0013 | **+0.0095** | −0.0127 | +0.0046 | +0.0020 | +0.0006 | +0.0042 | +0.0095 | −0.0028 | **0.4204** | 31 | 0.0574 |
| P1-C u0.5+f | −0.0026 | +0.0078 | −0.0123 | +0.0045 | +0.0012 | +0.0006 | +0.0039 | +0.0096 | −0.0037 | 0.4195 | 32 | 0.0601 |
| P1-C u1.0+f | −0.0022 | +0.0030 | −0.0140 | +0.0041 | +0.0024 | +0.0003 | +0.0047 | **+0.0124** | −0.0029 | 0.4188 | 37 | **0.0518** |
| P1-C u2.0+f | **+0.0068** | +0.0002 | −0.0131 | +0.0052 | −0.0002 | +0.0003 | +0.0054 | +0.0114 | −0.0068 | 0.4197 | 37 | 0.0577 |

**MEASURED FACT — P1-C does not beat P1-A on the aggregate.** Every P1-C
config has a lower equal-domain average than P1-A (0.4188–0.4197 vs
0.4204) and a higher catastrophic count (32–37 vs 31). The upstream
component **consistently erodes the Touché gain** (P1-A +0.0095 →
+0.0078 / +0.0030 / +0.0002 as w grows) — the same mechanism as P1-B.

**INFERENCE, worth carrying forward.** `u1.0+f` is the closest any
system has come to the top public entry's public fingerprint (0.0518 vs P1-A 0.0574,
B0 0.0600) — Touché 0.4539 (his 0.4533) and Cranfield 0.3136 (closes
40% of the gap). `u2.0+f` gives TREC +0.0068 with Cranfield +0.0114. So
the upstream title signal genuinely pulls our ranker toward the top public entry's
*classic-collection* behaviour — it just costs Touché **in our
BM25/softmax-RM3 pipeline**. This is exactly the Phase 3/4 hypothesis:
the top public entry's first pass (BM25+ **and** raw-score `w_i = s_i/Σs_j` feedback
weighting) is differently shaped and may absorb the upstream title signal
without the Touché cost.

### PHASE 1 VERDICT

- **Ship decision: keep final-only LEADI3.** Upstream lead placement is a
  net negative in B0's pipeline, alone and combined.
- **Research decision: proceed to Phases 2–4.** Phase 1 shows the
  upstream title→feedback interaction is *real and large*, and moves us
  toward the top public entry's fingerprint; the open question is whether BM25+ /
  raw-weighting change its sign. The infra (`LeadUpstream`,
  `set_lead_terms`, `_LEAD_UPSTREAM_W`) carries into Phases 3–4.
- Immutable references unchanged: B0, LEADI3 (`leadi3-frozen`),
  best-new = none yet.

---

## PHASE 2 — true 2-bit title TF

**HYPOTHESIS.** the top public entry stores title *tf* (2-bit), not just membership.
Weighting each lead term's contribution to the (final-position, where it
works) bonus by its saturated first-12-token tf — `min(tf, 3)` — instead
of a flat 1 may sharpen the signal (a query term that is genuinely the
document's topic tends to repeat in the lead).

**BASE**: `leadi3-frozen` final-only bonus (P1-A).
**ONLY VARIABLE**: lead-term weight in the coverage numerator —
`idf(t)·1` (membership, LEADI3) vs `idf(t)·g(min(tf_lead(t,d), 3))` for a
tiny grid of `g` (e.g. g(x)=x, g(x)=1+ln x, g(x)=sqrt(x)).
**HELD CONSTANT**: top-8 lead selection, window 12, final-only placement,
`_LEAD_BONUS` scale swept narrowly, all B0 params.

Tested first with harness-injected tf (no persisted-format change) —
`capture_lead_tokens` already returns the token list, so tf is a
`Counter` over the first 12 tokens. `retrieve._LEAD_TF` / `_LEAD_TF_G`
research hooks; `g(1)==1` so tf==1 docs are byte-identical to LEADI3.

**Repeated lead terms are common, not sparse**: 36% of TREC-COVID docs,
55% of Touché, 30% of FiQA, 67% of SCIDOCS have ≥1 lead term with tf≥2.

**P2, Δ nDCG@10 vs B0** (final-position, `_LEAD_BONUS` as noted):

| | TREC | Touché | SciFact | FiQA | NFC | ArguAna | SCIDOCS | Cranf | CACM | eqavg | MAP_eq | cat20 | Ad-dist |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **P1-A** membership | +0.0013 | +0.0095 | −0.0127 | +0.0046 | +0.0020 | +0.0006 | +0.0042 | +0.0095 | −0.0028 | 0.4204 | 0.2052 | 31 | 0.0574 |
| P2 g=x (linear) | +0.0040 | **−0.0041** | −0.0134 | +0.0004 | +0.0017 | +0.0003 | +0.0070 | +0.0104 | −0.0063 | 0.4185 | 0.2035 | 44 | 0.0612 |
| P2 g=1+ln x | +0.0019 | +0.0015 | −0.0126 | +0.0034 | +0.0016 | 0.0 | +0.0061 | +0.0099 | −0.0052 | 0.4193 | 0.2046 | 39 | **0.0539** |
| **P2 g=√x** b=.003 | +0.0024 | **+0.0124** | −0.0129 | **+0.0057** | +0.0013 | +0.0004 | +0.0052 | +0.0097 | **−0.0016** | **0.4211** | **0.2057** | 33 | 0.0585 |
| P2 g=1+.5(x−1) | +0.0018 | +0.0096 | −0.0130 | +0.0049 | +0.0012 | +0.0003 | +0.0056 | +0.0103 | −0.0032 | 0.4205 | 0.2052 | 34 | 0.0578 |
| P2 g=x b=.004 | +0.0057 | **−0.0157** | −0.0189 | −0.0025 | +0.0016 | +0.0009 | +0.0076 | +0.0089 | −0.0070 | 0.4160 | 0.2011 | 62 | 0.0780 |
| P2 g=x b=.002 | −0.0015 | +0.0022 | −0.0113 | +0.0025 | +0.0006 | +0.0002 | +0.0052 | +0.0075 | −0.0046 | 0.4187 | 0.2049 | 31 | 0.0577 |

**MEASURED FACT — saturated title-tf with a GENTLE sub-linear weighting
is a small real gain over membership; a strong weighting is a loss.**
- `g=√(min(tf,3))` at the same `_LEAD_BONUS=0.003`: eqavg 0.4211 (+0.0007
  over P1-A, +0.0020 over B0), Touché **0.4633 — above the top public entry's 0.4533**,
  FiQA best, CACM regression halved (−0.0016 vs −0.0028), MAP_eq back to
  B0 (0.2057 vs P1-A 0.2052), cat20 33 ≈ P1-A.
- `g=x` (linear) *hurts* Touché (−0.0041) — over-weights generic repeats.
- SciFact stays −0.013 regardless (the tf signal doesn't touch that loss).

**INFERENCE.** A query term that repeats in the first 12 tokens is a
weak-but-genuine "this is the document's topic" signal; √-damped it
sharpens the lead bonus without letting a spammy repeat dominate. This is
the one place binary membership was measurably "too coarse" (the Phase 2
gate). Refining `g` around √x and the bonus scale next (`p2b`); if the
gain survives, persist a 2-bit tf per lead term (LEADI4).

### Results — p2b (g refinement), Δ nDCG@10 vs B0

| | TREC | Touché | SciFact | FiQA | NFC | ArguAna | SCIDOCS | Cranf | CACM | eqavg | MAP_eq | cat20 | Ad-dist |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| P1-A membership | +0.0013 | +0.0095 | −0.0127 | +0.0046 | +0.0020 | +0.0006 | +0.0042 | +0.0095 | −0.0028 | 0.4204 | 0.2052 | 31 | 0.0574 |
| P2 √x | +0.0024 | **+0.0124** | −0.0129 | +0.0057 | +0.0013 | +0.0004 | +0.0052 | +0.0097 | **−0.0016** | **0.4211** | **0.2057** | 33 | 0.0585 |
| P2 x^0.4 | +0.0031 | +0.0113 | −0.0125 | +0.0057 | +0.0010 | +0.0004 | +0.0050 | +0.0093 | **−0.0002** | 0.4210 | 0.2056 | 33 | **0.0558** |
| P2 x^0.6 | +0.0018 | +0.0100 | −0.0130 | +0.0049 | +0.0015 | +0.0003 | +0.0053 | **+0.0107** | −0.0033 | 0.4206 | 0.2052 | 34 | 0.0576 |
| P2 1+½ln x | +0.0031 | +0.0112 | −0.0125 | **+0.0058** | +0.0009 | +0.0004 | +0.0052 | +0.0101 | −0.0017 | **0.4211** | **0.2057** | 33 | 0.0567 |
| **P2 min(2)^½** | +0.0022 | +0.0119 | −0.0129 | +0.0058 | +0.0012 | +0.0004 | +0.0056 | +0.0096 | −0.0016 | **0.4211** | **0.2057** | 33 | 0.0588 |
| P2 √x b=.0025 | +0.0008 | +0.0080 | −0.0115 | +0.0055 | +0.0003 | +0.0004 | +0.0047 | +0.0084 | −0.0001 | 0.4202 | 0.2054 | **28** | 0.0552 |
| P2 √x b=.0035 | +0.0029 | +0.0003 | −0.0141 | +0.0049 | +0.0020 | +0.0004 | +0.0057 | **+0.0123** | −0.0004 | 0.4193 | 0.2043 | 35 | **0.0470** |

**MEASURED FACT.**
- Five gentle g's (√x, x^0.4, x^0.6, 1+½ln x, **min(2)^½**) all land
  eqavg 0.4206–0.4211 at `_LEAD_BONUS = 0.003` — a **+0.0006…+0.0007 over
  P1-A / +0.0015…+0.0020 over B0** gain, with **MAP restored to B0's
  0.2057** (P1-A 0.2052), CACM regression cut to −0.0016 (P1-A −0.0028),
  Touché ≥ the top public entry, FiQA/SCIDOCS up, cat20 ≈ P1-A, SciFact unchanged.
- **`min(2)^½` is tied for best** — i.e. the useful signal is the 1-bit
  "does this lead term repeat in the first 12 tokens", not tf=2-vs-3.
- Linear `g=x` and `b≥0.0035` over-weight repeats and lose Touché.
- `√x b=.0035` gives the best fingerprint match (0.0470) at the cost of
  Touché — a diagnostic point, not a candidate.

**PHASE 2 VERDICT: title-tf (as a √-damped 1-bit repeat flag, bonus
0.003) is a small real improvement over membership — persist it.** Store
2 bits/lead-term (LEADI4; `min(tf,3)` — keeps the option open) but score
with `min(tf,2)^½`. New best-offline candidate:
`_LEAD_BONUS=0.003, _LEAD_TF_MODE=repeat_sqrt2`.

### LEADI4 persisted candidate — real build (MEASURED FACT)

`_LEAD_TF_MODE = "repeat_sqrt2"` (g = 1 if tf<2 else √2), TREC-COVID:

```
nDCG@10        0.74085 (B0) -> 0.74219 (LEADI3) -> 0.74310 (LEADI4 rsqrt2)
MAP@10         0.019517     -> 0.019652        -> 0.019685
ranking_sha256 9cf557b79b793fef679bca264699130fcc0c021e77efffd9a3ac995d626ef2ad  (deterministic)
index.pack     16,397,770 (+4.74%) -> 16,492,122 (+5.34%)   [lead.bin +94 KB in-pack, LEADI4]
build          10.7 s   query median 3.0 ms   p95 4.5 ms
```

`_LEAD_TF_MODE = None` on the same code path -> hash `9a9e872…` +
`16,397,770 B` **exact** (LEADI4 is a strict superset of LEADI3).

Persisted LEADI4 == research-injected tf: **byte-identical nDCG/MAP on all
9 collections** (`p2persist`), so the sweep numbers transfer.

**New best offline candidate: `student-lead-arch` `_LEAD_BONUS=0.003,
_LEAD_TF_MODE=repeat_sqrt2`** — eqavg 0.4211 (+0.0020 vs B0, +0.0007 vs
LEADI3), MAP_eq 0.2057 (= B0, > LEADI3), Touché 0.4628 (> the top public entry), CACM
regression halved, cat20 33. The gain is small; p95 latency 4.5 ms is
close to the ~4 ms preference (watch it). Immutable refs: B0,
`leadi3-frozen`, **best-new = recon HEAD `266fa87`**.

---

## PHASE 3 — BM25+ + upstream title as the first pass feeding feedback

**HYPOTHESIS.** P1 showed title-upstream costs Touché *in B0's plain-Okapi
first pass*. the top public entry's first pass is **BM25+** (flat `δ·idf` lower bound
per matched term). BM25+ lifts short/tail docs; combined with the
upstream title bonus it may seat a better feedback set (title-relevant
*and* not length-penalised) and remove the Touché cost.

**BASE**: `student-lead-arch`. **ONLY VARIABLE**: `bmp_delta` on the
first-pass BM25 that feeds feedback selection (`feedback_set` only — the
final RM3/PRF2 expansion rescore stays plain BM25), δ ∈ {0.25, 0.5, 1.0},
crossed with the least-bad P1 upstream weights (u1.0, u2.0) and the P1-A
final bonus. **HELD CONSTANT**: everything else (F/M/λ/μ, RRF, analyzer).

Note the earlier forensics "Phase D" put δ on first pass *and* both
rescore passes *and* the BM25 anchor with **no** title signal and it was
monotone-negative — this is the narrower, title-paired test the brief
asks for, not a repeat.

C++: `prf2_rm3_fusion_score` gains `double bmp_delta` → threaded only into
the `feedback_set` call (the `plus_delta` plumbing already exists from the
forensics commit; δ==0 is bit-identical).

### Results — Δ nDCG@10 vs B0 (ref candidate = P2_rsqrt2, eqavg 0.4211)

| | TREC | Touché | SciFact | FiQA | NFC | ArguAna | SCIDOCS | Cranf | CACM | eqavg | MAP_eq | cat20 | Ad-dist |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **P2_rsqrt2** | +0.0022 | +0.0119 | −0.0129 | +0.0058 | +0.0012 | +0.0004 | +0.0056 | +0.0096 | −0.0016 | **0.4211** | 0.2057 | 33 | 0.0588 |
| P3 δ=0.25 | −0.0107 | +0.0113 | −0.0156 | +0.0033 | +0.0010 | −0.0029 | +0.0055 | +0.0089 | −0.0066 | 0.4179 | 0.2047 | 58 | 0.0734 |
| P3 δ=0.5 | −0.0130 | +0.0138 | −0.0146 | +0.0007 | −0.0005 | −0.0021 | +0.0049 | +0.0098 | −0.0099 | 0.4175 | 0.2046 | 64 | 0.0809 |
| P3 δ=1.0 | **−0.0293** | +0.0119 | −0.0139 | +0.0010 | +0.0002 | −0.0032 | +0.0039 | **+0.0128** | −0.0024 | 0.4149 | 0.2042 | 70 | 0.0826 |
| P3 δ=0.5 (no tf) | −0.0150 | +0.0116 | −0.0123 | +0.0025 | +0.0003 | −0.0021 | +0.0037 | +0.0090 | −0.0086 | 0.4174 | 0.2049 | 58 | 0.0788 |
| P3 δ=0.5 + u1.0 | −0.0146 | +0.0067 | −0.0109 | +0.0025 | +0.0010 | −0.0019 | +0.0049 | +0.0081 | −0.0054 | 0.4173 | 0.2049 | 62 | 0.0728 |
| P3 δ=0.5 + u2.0 | −0.0062 | +0.0061 | −0.0140 | +0.0017 | −0.0009 | −0.0017 | +0.0048 | +0.0115 | −0.0030 | 0.4176 | 0.2045 | 60 | 0.0579 |
| P3 δ=1.0 + u1.0 | −0.0271 | +0.0071 | −0.0162 | +0.0017 | −0.0012 | −0.0033 | +0.0039 | **+0.0133** | +0.0001 | 0.4140 | 0.2033 | 71 | 0.0726 |

**MEASURED FACT — BM25+ on the feedback-selection first pass is monotone
net-negative, and the upstream-title pairing does NOT rescue it.**
- Every δ has eqavg below B0 (0.4191) and far below P2_rsqrt2 (0.4211):
  0.4140–0.4179.
- **TREC collapses** −0.011 / −0.013 / −0.029 at δ = 0.25/0.5/1.0 —
  identical shape to the earlier forensics "Phase D"; the title pairing
  (the brief's hypothesis) changes nothing.
- **cat20 explodes 33 → 58–71.** ArguAna −0.002…−0.003, NFCorpus ~flat.
- Only Cranfield (+0.003…+0.005 at δ≥0.5) and Touché (marginal) gain —
  both smaller than P2_rsqrt2 already delivers, at a ruinous TREC cost.

**INFERENCE.** The flat length-independent floor BM25+ adds pulls short
title-keyword docs into the pseudo-relevant pool at the expense of
TREC-COVID's dense long biomedical docs. Our Okapi-BM25 + softmax-RM3
feedback machinery is tuned around a score *shape* BM25+ breaks; the top public entry's
pipeline is co-designed around BM25+ (and raw weighting) so it does not
see this cost.

**PHASE 3 VERDICT: BM25+ rejected, permanently (per the brief).**

## PHASE 4 — raw vs softmax feedback weighting after the correct first pass

**HYPOTHESIS (the campaign's core).** the reference system weights feedback docs by
`w_i = s_i / Σ_j s_j` (raw first-pass score), NOT softmax. Earlier tests
of raw weighting were on an *incomplete* first pass; the only allowed
retest is on the best Phase-3 first pass (BM25(+) + upstream title). Raw
weighting may only behave when the score distribution has the top public entry's
ingredients.

**BASE**: best Phase 3 config. **ONLY VARIABLE**: RM3 feedback-doc
posterior — current softmax `exp((s_i-s_max)/temp)` vs
`max(s_i,0)/Σ max(s_j,0)`. **HELD CONSTANT**: F, M, λ, μ, δ, upstream w,
everything. (`r_rank_weight` already switches the posterior; add a raw
mode, or reuse `rm3_lab posterior_mode 3` semantics inside the fusion.)

**BASE**: `student-lead-arch`. **ONLY VARIABLE**: RM3 feedback-doc
posterior — softmax `exp((s_i−s_max)/temp)` (frozen) vs raw
`max(s_i,0)/Σ max(s_j,0)` (`_RM3_RAW_POSTERIOR`). **HELD CONSTANT**: F, M,
λ, μ, δ, upstream w, the P2 tf bonus, everything. Crossed with the P1/P3
"the top public entry ingredients" (upstream title u∈{0,1,2}, δ∈{0,0.5}) so raw
weighting is tested where the score distribution has his structure.

### Results — Δ nDCG@10 vs B0 (ref candidate = P2_rsqrt2)

| | TREC | Touché | SciFact | FiQA | NFC | ArguAna | SCIDOCS | Cranf | CACM | eqavg | MAP_eq | cat20 | Ad-dist |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **P2_rsqrt2** | +0.0022 | +0.0119 | −0.0129 | +0.0058 | +0.0012 | +0.0004 | +0.0056 | +0.0096 | −0.0016 | **0.4211** | **0.2057** | 33 | 0.0588 |
| P4 raw | −0.0001 | +0.0095 | −0.0192 | +0.0012 | −0.0001 | **−0.0336** | +0.0038 | +0.0013 | −0.0122 | 0.4135 | 0.1998 | **171** | 0.0948 |
| P4 raw + u1.0 | −0.0141 | +0.0054 | −0.0194 | +0.0010 | −0.0010 | −0.0339 | +0.0046 | +0.0018 | −0.0099 | 0.4109 | 0.1992 | 174 | 0.1029 |
| P4 raw + u2.0 | −0.0024 | −0.0057 | −0.0188 | −0.0011 | −0.0024 | −0.0338 | +0.0031 | +0.0015 | −0.0128 | 0.4103 | 0.1982 | 178 | 0.0982 |
| P4 raw + δ.5 | −0.0117 | **+0.0221** | −0.0174 | −0.0014 | −0.0003 | −0.0356 | +0.0030 | +0.0011 | −0.0159 | 0.4132 | 0.2006 | 185 | 0.1243 |
| P4 raw + δ.5 + u1 | −0.0123 | +0.0158 | −0.0171 | −0.0017 | +0.0005 | −0.0356 | +0.0027 | +0.0003 | −0.0112 | 0.4122 | 0.2001 | 185 | 0.1143 |
| P4 raw + δ.5 + u2 | −0.0067 | +0.0117 | −0.0168 | −0.0025 | −0.0022 | −0.0358 | +0.0028 | +0.0010 | −0.0138 | 0.4120 | 0.1998 | 184 | 0.1068 |

**MEASURED FACT — raw feedback-doc weighting is a decisive net negative at
EVERY combination — the campaign's core hypothesis, tested faithfully on
the title-aware first pass, fails.**
- eqavg 0.4103–0.4135 (B0 0.4191, P2_rsqrt2 0.4211); MAP_eq → ~0.199.
- **ArguAna craters −0.034** (matches the v2 forensics "ArguAna −0.10"):
  raw weighting concentrates the RM3 posterior on the top 1–2 feedback
  docs, fatal where relevance is spread.
- **cat20 explodes 33 → 171–185** — 5×, the worst of the whole campaign.
- SciFact −0.017…−0.019 (worse than P2's −0.013).
- The one upside — `raw + δ.5` Touché **0.4730 (+0.0221)**, the highest
  Touché of anything tested — comes with cat20 185 and eqavg 0.4132.
- **the top public entry fingerprint distance 0.095–0.124 — 2× *worse* than B0's
  0.060.** Raw weighting moves us AWAY from his public numbers, not
  toward them.

**INFERENCE (confirms the corrected v2 forensics, now on the fullest
reconstruction).** `w_i = s_i/Σ_j s_j` works *for the top public entry* because his
pipeline (BM25+ first pass, top-250 local rerank, full second pass) is
built end-to-end around it. Our BM25/softmax-RM3 feedback model is tuned
around softmax; raw weighting breaks it regardless of what upstream
ingredients (BM25+, title) we add.

**PHASE 4 VERDICT: raw feedback-doc weighting rejected, decisively.**

## PHASE 5 — the top public entry-style score-level BM25/RM3 mixing

**GATE (from the brief): "Only if Phases 1–4 produce a credible
title-aware first-pass system."**

**GATE NOT MET.** Phase 1 (upstream lead), Phase 3 (BM25+) and Phase 4
(raw weighting) are each net-negative in our pipeline, and every
combination of them is worse than `P2_rsqrt2` on the equal-domain average
and much worse on the catastrophic-query count. There is no title-aware
first-pass system to anchor a score-level BM25/RM3 mix onto.

**PHASE 5 VERDICT: not run.** A score-level mix (replacing B0's rank-level
RRF) would be a broad ranking-architecture change with no title-aware
first pass motivating it — exactly the "restart a broad ranking search"
the brief forbids. B0's RRF stays.

## PHASE 6 — analyzer delta (query stopwords)

**MEASURED FACT: no-op.** the top public entry stops question words
(what/how/which/who). Our analyzer's NLTK-style stopword list
(`submission/cpp/analyzer.cpp` `stopword_set()`) **already contains**
`what, when, where, which, while, who, whom, why, how` — and
`remove_stopwords=True` is applied identically on the index and query
side. So this analyzer delta is already present in B0; **0 evaluation
queries would change.** The only remaining analyzer difference (the top public entry
retains single letters and the token `don`; we drop single letters) is
untested — no signal it would help, and the brief bars a corpus rebuild
without a proven ranking hypothesis.

**PHASE 6 VERDICT: nothing to do.**

---

## CAMPAIGN SYNTHESIS

| phase | mechanism | verdict |
|---|---|---|
| 1 | lead signal **upstream** (into feedback-doc selection) | **net negative** — erodes the Touché gain; alone and combined with the final bonus. Moves toward the top public entry's *fingerprint* but not his *quality*. |
| 2 | **title tf** (√-damped, final position) | **small win** — the only genuine improvement. `repeat_sqrt2` → LEADI4. |
| 3 | **BM25+** on the feedback first pass | **net negative, monotone** — TREC −0.011…−0.029, cat20 33→70. Title pairing does not rescue it. Rejected permanently. |
| 4 | **raw feedback weighting** `w_i = s_i/Σs_j` (the core hypothesis) | **net negative, decisive** — eqavg −0.007, ArguAna −0.034, cat20 33→180. Rejected. |
| 5 | score-level BM25/RM3 mixing | **not run** — gate (a credible title-aware first pass) not met. |
| 6 | query stopwords (what/how/which/who) | **no-op** — already in B0's analyzer. |

**One-line finding.** Every the top public entry architecture element we had not
reproduced — upstream title, BM25+, raw feedback weighting — **hurts our
BM25 / PRF2 / softmax-RM3 pipeline**, in isolation and in every
combination, because his pipeline is co-designed around all three at once
and ours is tuned around Okapi + softmax. The title *signal* itself
(final-position IDF lead-coverage) is real, and Phase 2's saturated-tf
sharpens it by ~+0.0007 equal-domain nDCG. **LEADI3/LEADI4 is the
ceiling for this engine.** The Cranfield/CACM fingerprint gaps
(§Objective) are a property of the top public entry's whole stack, not a single
transplantable component.

## Final cross-dataset comparison (real `retrieve()`, nDCG@10)

| | TREC | Touché | SciFact | FiQA | NFC | Argu | SCID | Cranf | CACM | eqavg | MAP_eq | dev MAP@10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **B0** | 0.7409 | 0.4509 | 0.6775 | 0.2301 | 0.3310 | 0.3496 | 0.1535 | 0.3012 | 0.4796 | 0.4191 | 0.2057 | 0.019517 |
| **LEADI3** (leadi3-frozen) | 0.7422 | 0.4604 | 0.6648 | 0.2347 | 0.3330 | 0.3502 | 0.1576 | 0.3108 | 0.4768 | 0.4204 | 0.2052 | 0.019652 |
| **LEADI4** rsqrt2 (recon) | 0.7431 | 0.4628 | 0.6646 | 0.2359 | 0.3322 | 0.3499 | 0.1590 | 0.3108 | 0.4780 | **0.4211** | **0.2057** | **0.019685** |
| the top public entry (public) | 0.7438 | 0.4533 | — | — | — | 0.3425 | 0.1555 | 0.3322 | 0.4942 | — | — | — |

## Costs (clean-room, TREC-COVID)

| | dev nDCG@10 | index.pack | build | q median | q p95 | probe zip | hash |
|---|---:|---:|---:|---:|---:|---|---|
| B0 | 0.74085 | 15,655,767 | 5.5 s | 2.3–2.9 ms | ~3.3 ms | `2023CS10076.zip` | b68f81b3 |
| LEADI3 | 0.74219 | 16,397,770 (+4.74%) | ~10.8 s | 2.8 ms | 3.7 ms | `..._leadD_probe.zip` | 9a9e872a |
| LEADI4 | 0.74310 | 16,492,122 (+5.34%) | ~11–13 s | 3.0 ms | **4.1 ms** | `..._leadi4_probe.zip` | 9cf557b7 |

Est. hidden index: B0 10.44 MB → LEADI3 ~10.93 → LEADI4 ~10.99 (both
~1.3 MB **smaller** than the top public entry's 12.25). Size-score cost vs B0: LEADI3
≈ −0.0019, LEADI4 ≈ −0.0022.

## FINAL RECOMMENDATION — the single remaining hidden probe

**The campaign found no material improvement over LEADI3.** LEADI4's
+0.0009 dev nDCG / +0.0007 equal-domain is the entire yield of a 6-phase
reconstruction. The two lead candidates are near-identical in expected
total score.

Ranked:

1. **LEADI4 `repeat_sqrt2` (recon HEAD `580b30e`, `2023CS10076_leadi4_probe.zip`)**
   — best measured quality on every axis that matters: dev nDCG 0.74310
   (+0.00225 vs B0), dev MAP 0.019685 (+0.000168), Touché 0.4628 (**above
   the top public entry**, and Touché is the canon's closest structural proxy for the
   hidden set), equal-domain MAP **restored to B0** (LEADI3 has a −0.0005
   regression there), CACM regression halved. Cost: +5.34% index (vs
   +4.74%), p95 4.1 ms (vs 3.7 — marginally over the ~4 ms preference,
   from the `_lead_bonus` tf lookup; optimisable to ~LEADI3 latency in
   C++ if wanted). Clean-room verified, deterministic, 87/87 in-zip.
2. **LEADI3 (`leadi3-frozen`, `2023CS10076_leadD_probe.zip`)** — the
   conservative pick: smaller (+4.74%), faster (p95 3.7 ms), already the
   frozen reference, dev nDCG 0.74219. The −0.0005 equal-domain MAP dip
   is its only blemish.
3. **B0** — fallback only. Do **not** spend the probe on it (no upside).

**Recommendation: probe LEADI4 `repeat_sqrt2`** — it strictly dominates
LEADI3 on quality (all 9 collections' aggregate, MAP, Touché) and the
extra +0.6% index / +0.4 ms p95 are within the noise of the size/
efficiency components. If the p95 > 4 ms is judged disqualifying, fall
back to **LEADI3** (also a clean +EV probe over B0). Either way, the
campaign's structural conclusion stands: nothing else in the top public entry's
architecture transfers to this engine.

## Immutable references (unchanged)

```
B0        student-competition           hidden 0.2128 / 0.1180 / 10.44 MB   DO NOT MODIFY
LEADI3    tag leadi3-frozen (4acbf9e)   hash 9a9e872a   probe ..._leadD_probe.zip
LEADI4    student-lead-arch HEAD     hash 9cf557b7   probe ..._leadi4_probe.zip
```

No hidden submission was made during this campaign.
