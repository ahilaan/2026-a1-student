# B0 → the top public entry RM3 forensics

Reset to **B0 / `student-competition`** as the offline development base
(branch `student-lead-rm3` from `9638d66`). H1's shallow-RM3 assumptions
(F=7, μ=300, λ=0.68, b_final=0.48) are **not** carried forward. No
Bo1/DFR/LTR, no analyzer change.

Research vehicle: `custom_scorer.cpp::rm3_lab` (off the production path —
B0's `ranking_sha256 b68f81b36bf00e43…` is **unchanged** after every
rebuild, and the fusion byte-identity test still passes). Knobs added:
`posterior_mode == 3` (raw first-pass-score-proportional feedback weighting,
`w_i = max(s_i,0)/Σ max(s_j,0)`), `fb_terms_per_doc` (top-N tf·idf terms per
feedback doc), `bmp_delta` (BM25+, threaded through `accumulate_bm25` →
`feedback_set` → the final weighted pass; `== 0` is bit-identical to
Okapi BM25). Harness: `scripts/quality/lead_forensics.py` (kinds `B0` /
`armR` / `br` = 2-arm BM25(+)⊕RM3 RRF / `lab`) and
`lead_titlebonus.py` (Phase E lead-bonus probe).

Classic held-out collections added (gitignored; rebuild via
`scripts/generalization/prep_{cranfield,cacm}.py`): **Cranfield** (1400
docs / 225 q, ir_datasets; −1 judgments → 0; `text` used verbatim, it
already carries title+abstract) and **CACM** (3204 docs / 64 q — 52 with
qrels; Glasgow SMART tarball; title + abstract; binary qrels). Quora
(10k q) is ≈ 0.77–0.78 for every candidate below and is omitted from the
per-run tables.

> **Methodological correction (v2).** The v1 report tested "remove PRF2"
> as **RM3 alone**, which drops two stabilisers at once — the PRF2\* arm
> *and* B0's original-query BM25 arm. It also tested raw-score feedback
> weighting on the *ordinary* BM25 first pass, before BM25+ existed, and
> skipped BM25+/title as "no causal path" when they are plainly upstream
> of the feedback model. And it argued the hidden set is "not classic-like"
> from absolute nDCG across collections, which is invalid. This version
> keeps the original-query BM25 anchor, builds BM25+ first, applies
> raw-score weighting **downstream** of it, and tests the lead/title bonus.
> None of the v1 *conclusions about individual mechanisms* changed sign —
> but the picture is more nuanced, and the "submit B0 unchanged"
> recommendation is withdrawn.

---

## Phase 0 — fingerprint (no tuning)

B0 ranking hash reproduced exactly (`b68f81b3…`, TREC-COVID dev nDCG@10
0.74085).

| Dataset | top public entry | B0 | H1 | closest |
|---|---:|---:|---:|---|
| TREC-COVID | 0.7438 | **0.7409** | 0.6924 | B0 (−0.003) |
| Touché | 0.4533 | **0.4509** | 0.4388 | B0 (−0.002) |
| Cranfield | 0.3322 | 0.3012 | **0.3206** | H1 (−0.012) |
| CACM | 0.4942 | 0.4796 | **0.4853** | H1 (−0.009) |
| ArguAna | 0.3425 | **0.3496** | 0.3918 | B0 (+0.007) |
| SCIDOCS | 0.1555 | **0.1535** | 0.1592 | B0 (−0.002) |

B0 matches the top public entry to ≤ 0.003 on the four BEIR fingerprint datasets. The
only daylight is the two classic collections — **Cranfield +0.031, CACM
+0.015** — and there H1 (less-peaky RM3) is closer. Those gaps are ~2× his
whole TREC/Touché edge; something in his ranker is doing work on the
classics that our stack does not.

## Phase A′ — remove PRF2, **keep the original-query BM25 anchor**

`RRF(BM25 arm @ wb, RM3 arm @ wr)`, c=60, depth=100. RM3 arm = B0's regime
(F=50, M=15, λ=0.5, μ=1000, softmax, pool-500) — verified bit-identical to
the fusion's RM3 return. `armR` = the v1 "RM3 alone" for contrast.

| candidate | TREC | Touché | SciFact | FiQA | NFCorp | ArguAna | SCIDOCS | Cranf | CACM | BEIR-7 eq | cat20 | ov10 B0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **B0** | 0.7409 | 0.4509 | 0.6775 | 0.2301 | 0.3310 | 0.3496 | 0.1535 | 0.3012 | 0.4796 | 0.4191 | 0 | 0.98 |
| armR (RM3 alone, v1) | 0.7351 | 0.4244 | 0.6696 | 0.2203 | 0.3303 | 0.3015 | 0.1523 | 0.2849 | 0.4088 | 0.4048 | **285** | 0.73 |
| BM25 0.30 ⊕ RM3 0.65 | 0.7148 | 0.4098 | 0.6775 | 0.2326 | 0.3331 | 0.3324 | 0.1537 | 0.2933 | 0.4341 | 0.4084 | 119 | 0.81 |
| BM25 0.65 ⊕ RM3 0.65 | 0.7093 | 0.4020 | 0.6799 | 0.2369 | 0.3291 | **0.3427** | **0.1565** | **0.3013** | **0.4572** | 0.4081 | **77** | 0.83 |
| BM25 0.20 ⊕ RM3 1.00 | 0.7281 | 0.4221 | 0.6720 | 0.2250 | 0.3312 | 0.3196 | 0.1527 | 0.2905 | 0.4232 | 0.4072 | 199 | 0.78 |

**The BM25 anchor is a real stabiliser, exactly as expected** — adding it
back cuts catastrophic queries 285 → 77–199 and restores ArguAna /
SCIDOCS / Cranfield / SciFact to ≈ B0. **But** the anchor is *plain*
BM25, which is itself weak on TREC-COVID (~0.66) and Touché (~0.38), so
fusing it in *pulls TREC and Touché down further*: at equal weights
TREC 0.709 / Touché 0.402; even a light anchor (0.20) gives 0.728 / 0.422.
No `(wb, wr)` holds TREC ≥ 0.73 **and** Touché ≥ 0.445. B0's PRF2\* arm is
the only component that lifts TREC *and* Touché *and* leaves the sparse
collections intact — RM3 and BM25 each do at most two of the three.

## Phase D — BM25+ first pass (feeds both arms)

`bmp_delta` δ on the RM3 feedback-set retrieval, the RM3 final pass, and
the BM25 anchor. `RRF(BM25+ 0.30, RM3 0.65)`, softmax RM3, full 2nd pass.

| δ | TREC | Touché | SciFact | FiQA | NFCorp | ArguAna | SCIDOCS | Cranf | CACM | BEIR-7 eq | cat20 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 (Phase A′) | 0.7148 | 0.4098 | 0.6775 | 0.2326 | 0.3331 | 0.3324 | 0.1537 | 0.2933 | 0.4341 | 0.4084 | 119 |
| 0.25 | 0.6989 | 0.4127 | 0.6743 | 0.2320 | **0.3430** | 0.3162 | 0.1511 | 0.2828 | 0.4316 | 0.4040 | 193 |
| 0.50 | 0.6780 | 0.4155 | 0.6671 | 0.2310 | 0.3397 | 0.3054 | 0.1504 | 0.2795 | 0.4229 | 0.3982 | 246 |
| 1.00 | 0.6596 | 0.4264 | 0.6727 | 0.2243 | 0.3355 | 0.2879 | 0.1447 | 0.2721 | 0.3988 | 0.3930 | 344 |

**BM25+ is a net negative at every δ**, monotonically. It lifts NFCorpus
(+0.010 at δ=0.25) and nudges Touché, but costs TREC (−0.016 to −0.055),
ArguAna, SCIDOCS, Cranfield and the catastrophic count. The flat
length-independent floor BM25+ adds helps short-doc collections a little
and long-doc / dense-relevance collections (TREC-COVID especially) a lot
less — a wash at best, a loss in aggregate.

## Phase B′ — raw-score feedback weighting, **downstream of BM25+**

`RRF(BM25+ arm, RM3 arm)`, RM3 `posterior_mode = 3` (`w_i = s_i/Σs_j`),
δ on both arms.

| config | TREC | Touché | SciFact | FiQA | NFCorp | ArguAna | SCIDOCS | Cranf | CACM | BEIR-7 eq | cat20 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| δ0.5 softmax | 0.6780 | 0.4155 | 0.6671 | 0.2310 | 0.3397 | 0.3054 | 0.1504 | 0.2795 | 0.4229 | 0.3982 | 246 |
| **δ0.5 raw-score** | 0.6670 | **0.4495** | 0.6574 | 0.2156 | 0.3365 | 0.2471 | 0.1434 | 0.2669 | 0.4133 | 0.3881 | 473 |
| δ1.0 raw-score | 0.6148 | **0.4509** | 0.6530 | 0.2088 | 0.3317 | 0.2285 | 0.1371 | 0.2570 | 0.4003 | 0.3750 | 570 |
| δ0.5 raw, anchor 0.20 | 0.6592 | **0.4533** | 0.6550 | 0.2071 | 0.3343 | 0.2288 | 0.1408 | 0.2571 | 0.4007 | 0.3827 | 561 |
| δ0.5 raw, F=20, pool-250 | 0.6651 | 0.4408 | 0.6628 | 0.2155 | 0.3322 | 0.2583 | 0.1443 | 0.2723 | 0.4194 | 0.3884 | 435 |

**The v1 "falsified" claim was too strong — corrected:** once BM25+ is in
the pipeline, raw-score feedback weighting **does recover Touché to
0.449–0.453 (≈ B0)**, which no softmax-RM3 configuration ever managed.
The v1 test (raw weights on the ordinary BM25 first pass) was not
equivalent to the top public entry's (raw weights on BM25+ + title scores). **However**
the recovery is bought at a ruinous price everywhere else: TREC −0.07 to
−0.13, ArguAna −0.10, SCIDOCS/Cranfield/CACM all down, and 473–570
catastrophic queries — the worst of the entire campaign. Raw-score + BM25+
is a *different operating point* (argument-retrieval-tilted), not a strict
improvement. The ~250-pool rerank structure (tested at F=20 and F=50) is
**inert** — pooled vs full 2nd pass differ by < 0.001 on every collection.

## Phase E — lead / title bonus (bounded probe)

the reference system adds an additive bonus for query terms in a document's lead window
(~first 12 analysed tokens). Probe (no new persisted structure yet):
rerank a candidate's top-100 by `RRF(candidate @ 1.0, sort-by-lead-match @
w_title)`, where lead-match `T(d) = Σ_{t ∈ q ∩ lead(d)} idf(t)`.

**On B0** (W=12):

| w_title | TREC | Touché | SciFact | FiQA | NFCorp | ArguAna | SCIDOCS | Cranf | CACM | BEIR-7 eq |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.7409 | 0.4509 | 0.6775 | 0.2301 | 0.3310 | 0.3496 | 0.1535 | 0.3012 | 0.4796 | 0.4191 |
| 0.05 | 0.7398 | 0.4547 | 0.6682 | 0.2326 | 0.3304 | 0.3488 | 0.1549 | 0.3035 | 0.4802 | 0.4185 |
| 0.10 | 0.7393 | **0.4588** | 0.6560 | 0.2307 | 0.3316 | **0.3527** | **0.1560** | **0.3059** | **0.4813** | 0.4179 |
| 0.20 | 0.7370 | 0.4572 | 0.6412 | 0.2332 | 0.3302 | 0.3532 | 0.1588 | **0.3125** | **0.4906** | 0.4158 |

**Direction is consistent across every candidate tested** (B0, armR,
BM25⊕RM3, BM25+⊕RM3, raw-score): the lead bonus **helps Touché, Cranfield,
CACM, ArguAna, SCIDOCS and (mildly) FiQA, and hurts SciFact** —
monotonically in w_title. On B0 at w=0.10 the SciFact cost is −0.021 and
roughly cancels the sum of the six gains; **BEIR-7 equal-domain drifts
slightly *down* at every w**. At w=0.20 CACM reaches 0.491 (≈ the top public entry's
0.494) and Cranfield 0.313 (half the gap closed) — but SciFact is −0.036.

The RRF-blend probe reads as a **Touché / classic ↔ SciFact trade-off
knob** — but that was the wrong insertion point. The blend re-ranks the
*final* top-100 as a full extra arm; the top public entry's bonus is a small *additive*
term on the first-pass score. Implemented that way (below), the signal is
net-positive.

### Phase E, real: additive first-pass bonus (`submission/lead_index.py`)

`build_index()` writes a per-doc set of the top-8 (by IDF) analysed
term-ids in the first 12 tokens (`lead.bin`, delta-varint, folded into
`index.pack`). `retrieve()` adds
`_LEAD_BONUS · (Σ_{t∈q∩lead(d)} idf(t) / Σ_{t∈q} idf(t))` to the fused RRF
score — a normalised [0,1] nudge. `_LEAD_BONUS = 0` writes no `lead.bin`
and is byte-identical to B0.

Real `retrieve()`, 9 collections, `_LEAD_BONUS = 0.003` vs B0:

| | TREC | Touché | SciFact | FiQA | NFCorp | ArguAna | SCIDOCS | Cranf | CACM | BEIR-7 eq | MAP@10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 | 0.7409 | 0.4509 | 0.6775 | 0.2301 | 0.3310 | 0.3496 | 0.1535 | 0.3012 | 0.4796 | 0.4191 | 0.2057 |
| +bonus 0.003 | **0.7422** | **0.4604** | 0.6648 | **0.2347** | **0.3330** | 0.3502 | **0.1576** | **0.3108** | 0.4768 | **0.4204** | 0.2052 |
| Δ | +0.0013 | **+0.0095** | −0.0127 | +0.0046 | +0.0020 | +0.0006 | +0.0042 | **+0.0095** | −0.0028 | **+0.0013** | −0.0005 |

TREC-COVID dev (the public primary, `scripts/codex_benchmark.py`, real
build): nDCG@10 0.74085 → **0.74219 (+0.00134)**, MAP@10 0.019517 →
**0.019652 (+0.000135)** — both up. Fingerprint distance to the top public entry
0.0600 → 0.0574 (0.0492 at bonus 0.005). Both public guardrails hold and
improve (TREC 0.742, Touché 0.460).

**Costs (measured, real CORD-19 corpus):** `index.pack` 15,655,767 →
20,031,567 B = **+28.0 %**; build 5.5 → ~18 s (Python re-analyses the
first 512 chars of every doc — a C++ `build_from_path` lead-capture would
remove this); **query latency neutral** (~2.7 ms median); ranking
`9a9e872a3af181b3b00d4a314c2d46b24c34ec473cc9e6d27e627a7ba3109d83`;
deterministic; 95 tests pass. Capping to 4 lead ids/doc cuts the index
cost to +19 % but **erases the Touché gain** (−0.004 not +0.010) — the
benefit needs the full lead-term set, so +28 % is the real price.

---

## Synthesis

The corrected campaign confirms the v1 mechanism-level findings and adds
the interaction picture:

| lever | effect (tested with interaction) | verdict |
|---|---|---|
| remove PRF2, keep BM25 anchor | catastrophic-query stabiliser (285→77), sparse/classic ≈ B0, but plain-BM25 anchor drags TREC 0.71 / Touché 0.40 | **can't hold both guardrails** |
| BM25+ (δ 0.25–1.0) | +NFCorpus, −TREC/−ArguAna/−Cranfield, monotone | **net negative** |
| raw-score weighting (post-BM25+) | **recovers Touché to ≈ B0**; TREC −0.07..−0.13, ArguAna −0.10, cat 473–570 | **different operating point, not an improvement** |
| lead / title bonus — RRF blend (final rerank) | +Touché/+Cranfield/…, −SciFact; net ≈ 0 | wrong insertion point |
| **lead / title bonus — additive first-pass (real)** | **BEIR-7 eq +0.0013, Touché +0.0095, Cranfield +0.0095, TREC +0.0013, MAP −0.0005; SciFact −0.0127** | **net positive, guardrail-legal; +28 % index** |
| ~250-pool rerank structure | < 0.001 on every collection | **inert** |

**B0's PRF2\* arm is structurally load-bearing** — the single component
that lifts TREC-COVID *and* Touché *and* spares sparse/classic. Every
*no-PRF2* substitute from the top public entry's parts trades one for another. The
lead/title bonus is different: it sits *on top of* B0 (PRF2 kept) and is
the one the top public entry mechanism our engine genuinely lacked — implemented as a
gentle additive first-pass nudge it is a small **net** improvement, not a
trade-off knob.

## Recommendation — probe **B0 + lead/title bonus (`_LEAD_BONUS = 0.003`)**

Shipped on branch `student-lead-bonus`
(`9a9e872a3af181b3b00d4a314c2d46b24c34ec473cc9e6d27e627a7ba3109d83`),
probe ZIP `col764_a1/tmp2/2023CS10076_leadbonus_probe.zip` (clean-room
build-verified). `_LEAD_BONUS = 0` on the branch is byte-identical B0.

- **The first genuine improvement over B0 in the campaign.** TREC-COVID
  dev nDCG@10 +0.00134 and MAP@10 +0.000135 (both up on the public
  primary); across 9 collections Touché +0.0095, Cranfield +0.0095
  (closes ~31 % of the gap to the top public entry), FiQA/SCIDOCS/NFCorpus up, ArguAna
  flat; BEIR-7 equal-domain +0.0013. Both guardrails hold and improve.
- **One material loss:** SciFact −0.0127 (−1.9 % relative). CACM ≈ flat.
- **Efficiency cost is real:** `index.pack` **+28 %** (15.66 → 20.03 MB)
  and build **+~12 s** (Python re-analyse; a C++ `build_from_path`
  lead-capture removes the build hit but not the bytes). Query latency
  neutral. If the leaderboard weights index size / build time into the
  rank, this may be a wash or worse there; if the rank is nDCG-primary
  (as the spec states) with efficiency reported separately, it is a
  clean +EV probe.

**Fallbacks:** `_LEAD_BONUS = 0` (= B0 exactly) if the index cost is
disqualifying; H1 for a pure classic-collections gamble (−0.049 TREC).
Do **not** probe any no-PRF2 candidate — none is guardrail-legal.

No production merge. `student-competition` / `student-generalized`
untouched. `col764_a1/tmp2/2023CS10076.zip` (= B0) untouched.
