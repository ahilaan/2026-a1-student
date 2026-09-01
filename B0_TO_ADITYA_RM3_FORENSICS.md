# B0 → Aditya RM3 forensics

Reset to **B0 / `student-competition`** as the experimental base (branch
`student-aditya-rm3` from `9638d66`). H1's shallow-RM3 assumptions (F=7,
μ=300, λ=0.68, b_final=0.48) are **not** carried forward. No PRF2 is ever
reintroduced. No Bo1/DFR/LTR, no analyzer change.

Research vehicle: `custom_scorer.cpp::rm3_lab` (off the production path —
B0's `ranking_sha256 b68f81b36bf00e43…` is **unchanged** by its presence,
verified after every rebuild). Two knobs were added for this pass:
`posterior_mode == 3` (raw first-pass-score-proportional feedback-doc
weighting, Aditya's `w_i = max(s_i,0)/Σ max(s_j,0)`) and `fb_terms_per_doc`
(Phase C: each feedback doc contributes only its top-N tf·idf terms).

Classic held-out collections added (`data/generalization/{cranfield,cacm}`,
`scripts/generalization/prep_{cranfield,cacm}.py`): **Cranfield** (1400
docs / 225 q, ir_datasets; −1 judgments remapped to 0; `text` field used
verbatim — it already carries title+abstract) and **CACM** (3204 docs /
64 q, Glasgow SMART tarball; title + abstract; binary qrels). Weight 0 in
the proxy — held-out signal only.

---

## Phase 0 — baselines (no tuning)

B0 ranking hash reproduced: `b68f81b36bf00e43ca1e0f1cb568a740a2bbc2e7a5d3a5eb2a0bacad4346d02f`,
TREC-COVID dev nDCG@10 0.74085 — matches the frozen submission exactly.

### Public fingerprint — Aditya (#1) vs B0 vs H1 (nDCG@10)

| Dataset | Aditya | B0 | H1 | closest to Aditya |
|---|---:|---:|---:|---|
| TREC-COVID | 0.7438 | **0.7409** | 0.6924 | **B0** (−0.003) |
| Touché | 0.4533 | **0.4509** | 0.4388 | **B0** (−0.002) |
| Cranfield | 0.3322 | 0.3012 | **0.3206** | **H1** (−0.012) |
| CACM | 0.4942 | 0.4796 | **0.4853** | **H1** (−0.009) |
| ArguAna | 0.3425 | **0.3496** | 0.3918 | **B0** (+0.007) |
| SCIDOCS | 0.1555 | **0.1535** | 0.1592 | **B0** (−0.002) |

Other collections (no Aditya number): B0 / H1 — SciFact 0.6775 / 0.6868,
FiQA 0.2301 / 0.2439, NFCorpus 0.3310 / 0.3476, Quora 0.7801 / 0.7720.
8-dataset BEIR proxy 0.4457 / 0.4438; equal-domain 0.4642 / 0.4666;
MAP@10 0.2713 / 0.2771.

**Read:** B0 already sits within 0.003 of Aditya on the four BEIR/ad-hoc
fingerprint datasets (TREC, Touché, SCIDOCS, ArguAna) — its public
behaviour is *not* the problem. The only visible daylight is on the two
classic collections (Cranfield −0.031, CACM −0.015), and there **H1 is
closer to Aditya than B0**, i.e. the less-peaky / shallower RM3 regime
tracks the classic ad-hoc collections better. That is the one behavioural
thread worth pulling.

---

## Phase A — clean PRF2 removal (B0's RM3 regime unchanged)

`PA` = B0's RM3 arm **alone** — first-pass BM25 (k1 1.8, b 0.6) → RM3
F=50, M=15, λ=0.5, μ=1000, softmax P(d|q) (temp 1.0), idf-lift 0.5,
min_support 0.15, adapt_target 15, pooled (top-500) second pass. No PRF2
arm, no BM25 arm, no outer RRF. `rm3_lab` with these params reproduces
the fusion's RM3 return **bit-for-bit on all 10 collections** (`PA_armR`
≡ `PA_lab`) — the vehicle is faithful.

| | TREC | Touché | SciFact | FiQA | NFCorp | ArguAna | SCIDOCS | Quora | Cranf | CACM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 | 0.7409 | 0.4509 | 0.6775 | 0.2301 | 0.3310 | 0.3496 | 0.1535 | 0.7801 | 0.3012 | 0.4796 |
| **PA** | 0.7351 | 0.4244 | 0.6696 | 0.2203 | 0.3303 | 0.3015 | 0.1523 | 0.7801 | 0.2849 | 0.4088 |
| Δ vs B0 | −0.006 | **−0.027** | −0.008 | −0.010 | −0.001 | **−0.048** | −0.001 | ±0 | −0.016 | **−0.071** |

proxy8 0.4457 → 0.4342 (−0.011); equal-domain 0.4642 → 0.4517 (−0.013);
MAP@10 0.2713 → 0.2650; catastrophic (Δ≤−0.20 vs B0) 0 → 341;
top-10 overlap vs B0 0.756.

**Finding:** removing PRF2 holds TREC (−0.006) and Quora (±0) but
**breaks the Touché guardrail immediately** (0.4244 < 0.445) and costs
ArguAna −0.048 and CACM −0.071. The PRF2 (and BM25) arms in B0's fusion
are doing specific, load-bearing work on Touché / ArguAna / CACM that the
RM3 arm does not replicate. Any no-PRF2 candidate starts from this hole.

---

## Phase B — feedback-document posterior weighting (RM3 params fixed at Phase A)

The one confirmed structural difference vs Aditya: B0 uses
`P(d|q) ∝ exp(S_BM25(d))` (softmax, temp 1); Aditya uses
`w_i = s_i / Σ s_j` (raw first-pass score, no exponentiation).

| P(d\|q) | TREC | Touché | SciFact | FiQA | ArguAna | SCIDOCS | Cranf | CACM | proxy8 | eqdom8 | sparse5 | cat20 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **softmax t=1 (B0 / PA)** | **0.7351** | 0.4244 | **0.6696** | **0.2203** | **0.3015** | **0.1523** | **0.2849** | **0.4088** | **0.4342** | **0.4517** | **0.3348** | **341** |
| raw score (mode 3) | 0.7041 | 0.4323 | 0.6588 | 0.2084 | 0.2380 | 0.1437 | 0.2571 | 0.3929 | 0.4233 | 0.4366 | 0.3153 | 561 |
| rank 1/(60+r) | 0.7141 | 0.4311 | 0.6575 | 0.2076 | 0.2318 | 0.1434 | 0.2559 | 0.3908 | 0.4239 | 0.4366 | 0.3135 | 584 |
| uniform | 0.7018 | 0.4316 | 0.6553 | 0.2070 | 0.2296 | 0.1431 | 0.2549 | 0.3943 | 0.4216 | 0.4345 | 0.3125 | 592 |

*(BEIR-8 aggregates; Quora ≈ 0.780 for every mode.)*

**Decisive negative.** Softmax (the current mode) is best on TREC and on
**every** sparse / classic collection, and has by far the fewest
catastrophic queries. Raw-score / rank / uniform each buy only a marginal
Touché uptick (+0.006–0.008) and pay for it with TREC −0.03, ArguAna
−0.06, Cranfield −0.03, CACM −0.02 and ~1.7× the catastrophic queries.
The hypothesis was that softmax "over-peakiness" causes hidden drift —
**it is the reverse**: at F=50 the peaky posterior concentrates the
relevance model on the one or two strongest feedback documents, and that
concentration is what protects TREC and the sparse collections. Flatten
it and weak feedback docs pollute P(w|R).

Two controlled follow-ups (posterior shape only, no F/M/λ/μ retune):

- **softmax temperature** t ∈ {2,3,5,10} at F=50: monotonically worse on
  every axis except a small Touché gain at t=10 (0.4324) — same story,
  softer = worse.
- **shallower feedback** (softmax, F=25 / F=15): `sm_F25` slightly
  *improves* on Phase A almost everywhere (proxy 0.4342→0.4342, sparse5
  0.3348→0.3378, SCIDOCS +0.001, CACM 0.4088→0.4235, cat20 341→282) at
  TREC 0.7279 / Touché 0.4190. This is an F effect, not a posterior
  effect — noted, not pursued (F is out of Phase B scope, and Touché
  still misses the guardrail).

Per the stop rules — *"hard reject any variant that causes a large
Touché/TREC collapse resembling H1"* and *"if a phase fails to improve ≥2
meaningful datasets without hurting TREC/Touché materially, reject it"* —
**Phase B is rejected. The softmax posterior stays.**

---

## Phase C — feedback-vocabulary restriction (top-N tf·idf terms / doc)

Phase B did not surface a better posterior mode, so this was run on the
softmax base as an orthogonal drift-suppression test rather than a
follow-on. Each pseudo-relevant document contributes only its top-N terms
by `tf · max(idf,0)`; N ∈ {16, 32, 64}; nothing else changed.

| | TREC | Touché | SciFact | FiQA | NFCorp | ArguAna | SCIDOCS | Cranf | CACM | eqdom8 | sparse5 | cat20 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PA (no restriction) | 0.7351 | 0.4244 | 0.6696 | 0.2203 | 0.3303 | 0.3015 | 0.1523 | 0.2849 | 0.4088 | 0.4048 | 0.3348 | 285 |
| **N=16** | 0.6869 | 0.3986 | 0.6759 | **0.2354** | 0.3307 | **0.3132** | 0.1530 | **0.3036** | **0.4760** | 0.3991 | **0.3416** | **251** |
| N=32 | 0.7114 | 0.4011 | 0.6762 | 0.2174 | 0.3313 | 0.3135 | 0.1483 | 0.2864 | 0.4558 | 0.3999 | 0.3373 | 315 |
| N=64 | 0.6965 | 0.4102 | 0.6543 | 0.2145 | 0.3323 | 0.3056 | 0.1481 | 0.2890 | 0.3913 | 0.3945 | 0.3310 | 380 |
| N=16, F=25 | 0.6892 | 0.4140 | **0.6873** | 0.2248 | 0.3368 | 0.2797 | 0.1515 | **0.3102** | 0.4743 | 0.3976 | 0.3360 | 389 |

*(7-dataset aggregates; §C ran without Quora.)*

**Rejected — mirror image of Phase B.** N=16 makes the classic collections
behave almost exactly like B0/Aditya (Cranfield 0.3036 ≈ B0 0.3012, CACM
0.4760 ≈ B0 0.4796), lifts FiQA/ArguAna, and cuts catastrophic queries to
251 — but **collapses TREC to 0.6869 (−0.05) and Touché to 0.3986
(−0.05)**, worse on both than H1. The mechanism is not drift suppression:
on TREC-COVID's ~180-token abstracts, "top-16 tf·idf terms" discards most
of the topical vocabulary RM3 needs; on CACM's ~53-token docs it barely
restricts anything, so those stay B0-like. It optimises exactly the
collections that don't need help at the expense of the two guardrail
collections — an explicit stop-rule violation.

---

## Phases D / E — not reached

Gate: *"Only if Phase B identifies a sensible posterior mode"* (D) and
*"Only after Phases B/C are understood"* / *"only if still useful"* (E).
Phase B's answer was "keep softmax"; Phase C was a clean negative. Neither
BM25+ first-pass (D) nor a lead/title bonus (E) has a causal path to the
Touché/CACM/ArguAna gap, which Phases A–C localised to the **PRF2 arm**,
not the RM3 first pass or feedback model. Running them would be the
"another giant unconstrained sweep" the brief forbids. `bm25plus_score`
already exists in the C++ if a future pass wants Phase D.

---

## Best candidate

**None clears the selection bar.** Required: TREC ≥ 0.73, Touché ≥ 0.445,
no material SCIDOCS/FiQA/SciFact/NFCorpus regression, sane catastrophic
count. Every no-PRF2 RM3 configuration reached here:

| candidate | TREC | Touché | SciFact | FiQA | NFCorp | ArguAna | SCIDOCS | Quora | Cranf | CACM | eqdom8 | noTREC8 | sparse5 | MAP8 | cat20 | lat med |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **B0** (frozen) | 0.7409 | 0.4509 | 0.6775 | 0.2301 | 0.3310 | 0.3496 | 0.1535 | 0.7801 | 0.3012 | 0.4796 | 0.4642 | 0.4247 | 0.3483 | 0.2713 | 0 | ~2.5 ms |
| H1 (prior campaign) | 0.6924 | 0.4388 | 0.6868 | 0.2439 | 0.3476 | 0.3918 | 0.1592 | 0.7720 | 0.3206 | 0.4853 | 0.4666 | 0.4343 | 0.3658 | 0.2771 | 414 | ~3.1 ms |
| PA (B0 RM3 alone) | 0.7351 | **0.4244** | 0.6696 | 0.2203 | 0.3303 | 0.3015 | 0.1523 | 0.7801 | 0.2849 | 0.4088 | 0.4517 | 0.4112 | 0.3348 | 0.2650 | 341 | ~2.1 ms |
| B raw-score | 0.7041 | 0.4323 | 0.6588 | 0.2084 | 0.3276 | 0.2380 | 0.1437 | 0.7803 | 0.2571 | 0.3929 | 0.4366 | 0.3984 | 0.3153 | 0.2556 | 561 | ~2.1 ms |
| C N=16 | 0.6869 | 0.3986 | 0.6759 | 0.2354 | 0.3307 | 0.3132 | 0.1530 | — | 0.3036 | 0.4760 | — | — | 0.3416 | — | 251 | ~2.1 ms |
| sm_F25 (F effect) | 0.7279 | 0.4190 | 0.6733 | 0.2219 | 0.3337 | 0.3064 | 0.1537 | — | 0.2851 | 0.4235 | 0.4051¹ | 0.3513¹ | 0.3378 | — | 282 | ~2.0 ms |

¹ 7-dataset. **Latency and index size are non-issues** — every RM3-only
variant is a single `rm3_lab` call, ~2.0–2.1 ms median / <2.8 ms p95
(faster than B0's fusion), and the persisted index is untouched
(15,655,767 B, k1/b are query-time).

- `PA` (the *only* clean causal no-PRF2 baseline): **Touché 0.4244 fails
  the ≥0.445 guardrail**, CACM −0.071, ArguAna −0.048.
- Nothing in posterior-weighting space (B) or feedback-vocab space (C)
  recovers Touché without a matching TREC collapse.
- `sm_F25` is the least-bad RM3-only point (TREC 0.728, better
  catastrophic profile than PA) but still Touché 0.419.

## Behavioural proximity to Aditya

Split verdict, no single winner: **B0 is closest to Aditya on 4 of 6
fingerprint datasets** (TREC, Touché, ArguAna, SCIDOCS — all within
0.007); **H1 is closest on the 2 classic collections** (Cranfield, CACM).
The forensic pass found **no RM3-side structural change that moves B0
toward Aditya on the classics without moving it away on TREC/Touché** —
the two are anti-correlated across every lever tested (posterior
sharpness, feedback depth, per-doc vocabulary). The hidden-generalisation
gap (0.213 hidden vs a public fingerprint that matches Aditya to ±0.003)
is therefore **not attributable to the softmax posterior or the RM3
feedback model** — the one concrete hypothesis in the brief is falsified.
Given hidden nDCG ≈ 0.213 is far below even Cranfield/CACM (0.30–0.48),
the hidden collection is very unlikely to be classic-ad-hoc-like, which is
the only regime where H1's profile would help.

---

## Recommendation — the single remaining hidden submission

**Submit B0 (`student-competition`, `2023CS10076.zip`) unchanged.**

The forensics did its job as a *causal* investigation and returned a
negative: the brief's structural hypothesis (raw-score feedback weighting
fixes hidden generalisation) is falsified — it degrades TREC and every
sparse/classic collection and nearly doubles catastrophic queries.
Removing PRF2 at all drops Touché below the guardrail, and no RM3-only
reconfiguration recovers it. There is **no candidate that is both
guardrail-legal and a credible hidden-generalisation improvement over
B0**, so spending the last hidden submission on any of them is
−EV against simply keeping the version that already scored 0.213 / ~7th.

If the team nonetheless wants a non-B0 gamble, the only defensible one is
**H1** — not any Phase A/B/C variant — purely because it is the sole
candidate measurably closer to Aditya on the held-out classic collections
(Cranfield +0.019, CACM +0.006 vs B0); but it gives up TREC (−0.049) and
Touché (−0.012), the hidden set is probably not classic-like, and H1 was
already assessed weak. Treat this as a low-confidence option, not a
recommendation.

No production merge. `student-competition` / `student-generalized`
untouched. No probe zip is created — there is no selected candidate.
