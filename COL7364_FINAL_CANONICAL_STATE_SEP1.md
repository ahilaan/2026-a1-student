# COL7364/764 Assignment 1 — Canonical Project State for Fresh Claude Chat
**Date:** 2026-09-01  
**Purpose:** This file is the single source of truth for the final leaderboard push.  
**Important:** Do not inherit conclusions from older chats unless they are explicitly listed here as **MEASURED FACT**. A number of previous recommendations were based on stale assumptions or experiments that did not isolate the intended variable.

---

# 0. Read this first

We have **exactly one hidden leaderboard probe/submission left**.

The already-tested B0 submission is a known fallback. Therefore:

- **Do not spend the remaining probe on B0 unchanged.**
- **Do not submit an experimental branch merely to obtain diagnostic information unless it has a credible chance of beating B0.**
- The remaining probe should be used only on a candidate with a positive expected final score after considering:
  - hidden nDCG@10,
  - MAP@10,
  - index-size score,
  - efficiency modifier.

The current task is **not** to restart a broad ranking search. We finally have one real, reproducible quality improvement over B0: a lead/title signal. The immediate question is whether that signal can be implemented with a sufficiently small persisted-size/build-time cost to justify the last hidden probe.

**UPDATE 2026-09-02 (commit `5ed6b52`):** the §19 storage pass is done.
The lead signal now costs **+4.74% index** (not +28%) and **~10.8 s
build** (not ~18 s), ranking byte-identical (hash `9a9e872…`, clean-room
verified). Estimated hidden index ~10.93 MB — ~1.3 MB *smaller* than
the top public entry. Size-score cost dropped from ~−0.0116 to ~−0.0019, so the
candidate's net EV is now plausibly positive (§14-new). The one
remaining soft cost is +5.3 s build time (efficiency component). See
§10.1 / §13-new / §14-new / §19-STATUS.

---

# 1. Assignment constraints and scoring

## 1.1 Environment / rules

Submission must implement from-scratch sparse retrieval.

Relevant constraints:

- No Lucene/Elasticsearch/Pyserini/etc. as the actual submission engine.
- No pretrained language models / dense embeddings.
- C/C++ extensions are allowed.
- `build_index(corpus_path, index_dir)` and `load_index(index_dir)` / `retrieve()` run in separate processes.
- Machine: Ubuntu 24.04, Python 3.12.x, 4 CPU cores, 8 GB RAM.
- Persisted on-disk bytes matter.
- Required Boolean/VSM/BM25 paths must remain independently correct.
- Competition `retrieve()` may use a custom scorer/blend.

## 1.2 Leaderboard score

Official rank-component weights:

```text
nDCG@10          70%
MAP@10           10%
efficiency       ±10%
persisted index  10%
```

Index-size component:

- full size marks at `<= 0.5 × class median`;
- zero at `>= 2 × class median`;
- linear between those points.

Most recent approximate class median used in our analysis:

```text
median ≈ 16.85 MB
median/2 ≈ 8.43 MB
```

Thus, while in the linear region:

```text
1.0 MB saved ≈ +0.00396 total leaderboard score
```

Equivalently, because nDCG carries 0.70 weight:

```text
+0.00396 total score ≈ +0.00566 nDCG worth of score
```

This is only an approximate score-economics calculation because the class median can move and efficiency is separately graded.

---

# 2. Current leaderboard facts

Latest relevant snapshot:

| Rank | Student | nDCG@10 | MAP@10 | Index bytes | Efficiency | Dev score |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Top public entry | **0.2286** | **0.1254** | **12,245,865** | **+0.09** | **0.9647** |
| 2 | Ambar Gogia | 0.2276 | 0.1276 | 16,480,663 | +0.06 | 0.9159 |
| 3 | Gandem Nitin | 0.2260 | 0.1270 | 11,257,918 | +0.07 | 0.9122 |
| 4 | Ayush Singhal | 0.2272 | 0.1251 | 16,147,208 | +0.08 | 0.9068 |
| 5 | Palaash Goel | 0.2256 | 0.1268 | 16,772,499 | +0.09 | 0.8891 |
| 6 | Abhinav J | 0.2164 | 0.1197 | 15,276,946 | +0.08 | 0.8119 |
| 7 | **our B0** | **0.2128** | **0.1180** | **10,437,774** | **+0.08** | **0.7820** |

Key gaps:

```text
B0 → top-entry hidden nDCG gap = 0.0158
B0 already has a smaller index than the top public entry.
Quality, not memory, is the primary reason for the rank gap.
```

However, the lead/title candidate adds substantial persisted bytes, so size economics again matter.

---

# 3. Canonical B0: the known fallback

## 3.1 What B0 means

**B0 = the exact `student-competition` system that produced the current hidden leaderboard result (~7th, nDCG 0.2128).**

Do not confuse B0 with older `phase2`, `student-generalized`, H1, or any earlier PRF-only branch.

Canonical B0 retrieval:

```text
BM25 k1=1.8, b=0.6

RRF(
    BM25          weight 0.30,
    PRF2*         weight 1.00,
    adaptive RM3  weight 0.65
)

RRF c=60
depth=100
```

PRF2* includes P3 original-query-coverage modulation with gamma ≈ 0.25.

B0 RM3-era parameters from the no-PRF2 audit reference row:

```text
first BM25: k1=1.8, b=0.6
F=50
M=15
lambda=0.5
Dirichlet mu=1000
idf-lift=0.5
adaptive-M target=15
final BM25 k1=1.8, b=0.6
```

## 3.2 Canonical B0 engineering numbers

Local canonical TREC control:

```text
ranking_sha256:
b68f81b36bf00e43ca1e0f1cb568a740a2bbc2e7a5d3a5eb2a0bacad4346d02f

TREC-COVID nDCG@10 = 0.74085
TREC-COVID MAP@10  = 0.019517

persisted local index = 15,655,767 bytes
build ≈ 5.3 s
load ≈ 0.8 s
query ≈ 2.3–2.9 ms
```

Hidden evaluator:

```text
nDCG@10 = 0.2128
MAP@10  = 0.1180
index    = 10,437,774 bytes
eff      = +0.08
```

Validated archive/fallback:

```text
2023CS10076.zip / 2023CS10076(7).zip
```

Never overwrite the validated B0 fallback.

---

# 4. B0 public cross-dataset fingerprint

Canonical B0 nDCG@10:

| Dataset | B0 |
|---|---:|
| TREC-COVID | **0.7409** |
| Touché | **0.4509** |
| Quora | **0.7801** |
| SciFact | **0.6775** |
| FiQA | **0.2301** |
| NFCorpus | **0.3310** |
| ArguAna | **0.3496** |
| SCIDOCS | **0.1535** |

Important interpretation:

B0 is **already extremely close to the top public entry** on several public datasets, despite a huge hidden nDCG gap. Therefore merely matching the top public entry's public TREC/Touché numbers cannot by itself explain the hidden leaderboard difference.

---

# 5. the top public entry: only facts explicitly revealed by him

Treat the following as **MEASURED / USER-SUPPLIED FACT**, not speculation.

## 5.1 top-entry public results

| Dataset | the top public entry nDCG@10 | the top public entry MAP@10 |
|---|---:|---:|
| TREC-COVID | **0.7438** | 0.0197 |
| Touché | **0.4533** | 0.1448 |
| Cranfield | **0.3322** | **0.2910** |
| CACM | **0.4942** | **0.2628** |
| ArguAna | **0.3425** | **0.2208** |
| SCIDOCS | **0.1555** | **0.0901** |

Other reported engineering facts include:

```text
TREC index ≈ 17,466,081 B
Touché index ≈ 45,301,041 B
```

The hidden leaderboard shows:

```text
top-entry hidden index = 12,245,865 B
top-entry hidden nDCG  = 0.2286
```

## 5.2 the top public entry's described pipeline

### Analysis

- lowercase;
- split on non-alphanumerics;
- Porter stemming;
- English stopwords;
- question words such as `what/how/which/who` are stopped;
- single letters and `don` retained.

### Index

- SPIMI inverted index;
- front-coded dictionary;
- gap + vbyte compressed postings;
- each posting packs:
  - 6-bit body tf;
  - 2-bit title tf;
- title/lead = first 12 tokens;
- one log-quantized byte for doc length;
- no positions;
- small forward index containing top TF×IDF terms per doc for feedback;
- layout files gzip-compressed on disk and inflated/mmapped at load.

### First pass

**BM25+ + additive title/lead bonus**

- RSJ IDF;
- Okapi BM25;
- BM25+ delta lower-bound term;
- additive title bonus when query term hits lead/title window;
- term-at-a-time dense accumulator;
- `nth_element` + sort;
- tie: score descending, doc_id ascending.

### RM3

- first pass pool typically top 250;
- top `fb_docs` treated as pseudo-relevant;
- Dirichlet-smoothed `P(w|R)` with collection language model and `mu`;
- IDF-weighted expansion term selection;
- original query mixed with expansion using `alpha`;
- local rerank of first-pass pool;
- then a full second BM25 pass over the mixed query so expansion can retrieve docs outside top 250.

### Feedback-document weighting

the top entrant explicitly clarified that feedback-document weights are based on normalized **raw first-pass score**, conceptually:

```text
w_i = s_i / sum_j s_j
```

where `s_i` is his BM25+ + title/lead score.

This matters because earlier we incorrectly treated raw-score weighting as independently equivalent to changing only the posterior in our ordinary-BM25 RM3. It is not equivalent to the top public entry's whole pipeline.

---

# 6. Robust04 hypothesis: useful but UNCONFIRMED

We suspect the hidden evaluator may be Robust04-like, but this has **never been confirmed**.

Public Robust04 facts used in our analysis:

```text
~528k documents
249 evaluated topics
short title queries (~3 analyzed terms is a reasonable literature figure)
~69.9 relevant documents/query on average
traditional ad-hoc newswire retrieval
```

The 50 "hard" topics are not sparse one-relevant-document tasks; they still have many relevant documents.

Among our available proxies, **Touché is structurally the closest overall** because it combines:

- large corpus (~382k docs),
- short topical queries,
- multiple relevant documents/query,
- traditional ad-hoc retrieval flavor.

NFCorpus has similar short-query / multi-relevance geometry but is tiny.
TREC-COVID is multi-relevance but extremely dense and biomedical.
ArguAna/Quora/SciFact are much less Robust04-like.

**Do not turn "hidden may be Robust04-like" into "hidden is Robust04".**

---

# 7. H1: important experiment, NOT the current base

## 7.1 H1 configuration

H1 branch represented a no-PRF2, aggressively retuned RM3 regime:

```text
first BM25: k1=1.8, b=0.6
feedback docs F=7
feedback terms M=10
lambda=0.68
Dirichlet mu=300
idf-lift=0.5
adaptive-M target=15
final BM25: k1=1.8, b=0.48
pure second-pass RM3 ranking
full-corpus second pass
depth=100
```

Hash:

```text
4792bb2845b5f83f09c534197c3555fdccea7b133be5d22f8c68943def06c55b
```

## 7.2 H1 results

Approx nDCG@10:

| Dataset | B0 | H1 | H1 − B0 |
|---|---:|---:|---:|
| TREC | 0.7409 | **0.6924** | **−0.0485** |
| Touché | 0.4509 | **0.4388** | **−0.0121** |
| SciFact | 0.6775 | 0.6868 | +0.0093 |
| FiQA | 0.2301 | 0.2439 | +0.0138 |
| NFCorpus | 0.3310 | 0.3476 | +0.0166 |
| ArguAna | 0.3496 | 0.3918 | +0.0422 |
| SCIDOCS | 0.1535 | 0.1592 | +0.0057 |

H1 equal-domain and sparse-heavy aggregates looked good, but it paid a severe TREC/Touché cost.

## 7.3 Classic datasets

Later measured:

| Dataset | the top public entry | B0 | H1 |
|---|---:|---:|---:|
| Cranfield | **0.3322** | 0.3012 | **0.3206** |
| CACM | **0.4942** | 0.4796 | **0.4853** |

H1 is closer to the top public entry on Cranfield/CACM, but this did not justify H1 as final candidate because its TREC/Touché regressions are large.

## 7.4 Interpretation

H1 is **not** "B0 minus PRF2".
It simultaneously changed feedback depth, mu, interpolation, final b, and architecture.

Do not use H1 as the starting point for new work.
Development was correctly reset to B0.

---

# 8. First lead-bonus forensics campaign: what was learned and what was wrong

The first campaign attempted to remove PRF2 and test RM3 changes.

Important measured results:

### B0-era RM3 alone

Approx:

```text
TREC   0.7351
Touché 0.4244
```

This was a poor Touché operating point.

### Posterior ablation

Approx:

| P(d|q) | TREC | Touché | ArguAna | CACM | catastrophic |
|---|---:|---:|---:|---:|---:|
| softmax | **0.7351** | 0.4244 | **0.3015** | **0.4088** | **341** |
| raw score | 0.7041 | 0.4323 | 0.2380 | 0.3929 | 561 |
| rank | 0.7141 | 0.4311 | 0.2318 | 0.3908 | 584 |
| uniform | 0.7018 | 0.4316 | 0.2296 | 0.3943 | 592 |

Softmax was better in our existing RM3 setting.

### Top-N TF×IDF feedback vocabulary

A top-16 style restriction recovered some classic behavior but collapsed TREC/Touché badly and was rejected.

### Methodological mistake in v1

The first campaign concluded too strongly that:

```text
raw-score hypothesis falsified
PRF2 load-bearing
skip BM25+/title
```

That was not a valid causal conclusion because:

1. "remove PRF2" was effectively tested as RM3 alone, while the top public entry's architecture contains a strong first-pass BM25+/title anchor;
2. raw-score weighting was tested downstream of our ordinary BM25, not downstream of title-aware BM25+ + title scoring;
3. BM25+ and title are upstream of feedback-doc selection and therefore absolutely can alter RM3 behavior;
4. the absolute hidden nDCG scale cannot be compared directly to Cranfield/CACM to infer task similarity.

This prompted a corrected campaign.

---

# 9. Corrected the top public entry campaign v2

Branch:

```text
student-lead-rm3
commit 65d2e48
```

B0 production ranking remained untouched.

## 9.1 Phase A′ — BM25 anchor retained

The BM25 anchor was a real stabilizer:

```text
catastrophic queries roughly 285 -> 77
```

but plain BM25 itself was weak on TREC/Touché, so fusing it pulled those down.

Examples:

```text
equal BM25/RM3-ish weights:
TREC   ≈ 0.709
Touché ≈ 0.402

light BM25 anchor 0.20:
TREC   ≈ 0.728
Touché ≈ 0.422
```

No tested `(wb, wr)` combination simultaneously met the TREC and Touché guardrails.

## 9.2 Phase B′ — raw score after BM25+

Once BM25+ existed upstream, normalized raw-score feedback weighting changed behavior materially:

- Touché recovered to roughly **0.449–0.453**, around B0;
- but TREC lost ~0.07–0.13;
- ArguAna lost ~0.10;
- catastrophic queries roughly 473–570.

Thus "raw score is simply bad" was too strong, but it was still not a winning operating point for our engine.

## 9.3 BM25+

BM25+ delta sweep was net negative at every tested delta, monotonic.

Rejected as a standalone improvement.

## 9.4 Lead/title directional signal

The lead/title bonus was the important discovery.

Directional/RRF-style tests consistently moved:

```text
Touché     up
Cranfield  up
CACM       up in the directional experiments
ArguAna    up
SCIDOCS    up
FiQA       up
SciFact    down
```

Pool-250 structure itself was nearly inert (<0.001).

This motivated implementing a real persisted lead signal on top of B0.

---

# 10. CURRENT LEAD/TITLE CANDIDATE — most important section

This is the current frontier.

**UPDATE 2026-09-02 (commit `5ed6b52`): the §19 storage pass is DONE.**
The lead sets and the ranking hash are unchanged; only the on-disk codec
and the capture path changed (LEADI3 + C++ capture). All the quality
numbers in §11/§12 still hold exactly (re-verified, real `retrieve()`,
all 9 collections, deltas ±0.0000). The size/build numbers in §13/§14
are superseded by §13-new / §14-new below.

Branch:

```text
student-lead-bonus   HEAD 5ed6b52
```

Probe zip:

```text
col764_a1/tmp2/2023CS10076_leadD_probe.zip      (LEADI3, clean-room verified)
col764_a1/tmp2/2023CS10076_leadbonus_probe.zip  (LEADI2, superseded)
```

Clean-room verified (git archive HEAD → fresh extract → compile from
source → graded benchmark): hash `9a9e872…`, nDCG@10 0.7421864,
MAP@10 0.0196523, deterministic, index.pack 16,397,770 B (+4.74% vs B0),
build 10.8 s, query latency median 2.80 ms.

Tests:

```text
95 tests pass  (repo)
87/87 in-zip tests pass
```

Ranking hash (unchanged from LEADI2):

```text
9a9e872a3af181b3b00d4a314c2d46b24c34ec473cc9e6d27e627a7ba3109d83
```

## 10.1 Exact implementation

### `submission/lead_index.py` + `submission/cpp/` (LEADI3, commit `5ed6b52`)

Build (`build_index`, only when `_LEAD_BONUS != 0`):

1. `Index.capture_lead_tokens(corpus_path, 12)` — C++ re-streams the
   corpus and returns, per doc (internal-id order), the first 12 analysed
   tokens of that doc's first 512 Unicode codepoints. Exactly
   `analyze(text[:512])[:12]`, threaded, no Python `json.loads` +
   re-tokenise. The 512-cp cap is **not** inert (touche-v2: 49 docs,
   fiqa: 4) so it is replicated codepoint-accurately in C++.
2. `lead_index.lead_sets()` — dedup (first-occurrence), resolve to term
   ids, drop OOV, keep the **top 8 by IDF** (stable, ties → dedup order).
   Byte-identical selection to LEADI2.
3. `lead_index.encode()` (LEADI3) — per doc, each lead term is stored as
   its **rank within the doc's own forward-term list** (ids ascending),
   delta-varint. The forward index is rebuilt at load anyway
   (`ensure_forward_index`), every lead term is one of the doc's terms,
   and a rank is a small int (mean ~35). A lead token that the 512-cap
   truncated to something not in the doc's forward list is escaped as
   `F + term_id`. Raw (no gzip); `index_pack` LZMA-compresses it.
4. folded into `index.pack`.

Load (`load_index`): `lead_index.decode()` inverts step 3 —
`{doc_id → frozenset(term_id)}`, the exact LEADI2 structure the
`_lead_bonus()` scorer already consumed (that scorer is **unchanged**).

Result: **same lead term-id sets, same rankings, same hash**; TREC-COVID
`lead.bin` 4.38 MB → 0.74 MB (LZMA in pack), `index.pack` +4.74% not +28%,
build 18 s → 10.8 s.

### `retrieve.py`

Current setting:

```text
_LEAD_BONUS = 0.003
```

For document `d` and analyzed query `q`, compute:

```text
coverage(d,q)
=
sum_{t in q ∩ lead(d)} idf(t)
/
sum_{t in q} idf(t)
```

which lies approximately in `[0,1]`.

Then add:

```text
final_score(d)
=
B0_fused_RRF_score(d)
+
0.003 * coverage(d,q)
```

Important:

**This is a final lead-aware reranking bonus over B0's fused RRF output.**

It is **not the same mechanism as the top public entry's first-pass title TF bonus**.

the top public entry's title bonus changes first-pass scores and can therefore change PRF/RM3 feedback docs.
Our current candidate leaves B0's BM25/PRF2/RM3 candidate generation intact and adds a final normalized lead-coverage feature.

This distinction must not be forgotten.

### Exact-disable guarantee

With:

```text
_LEAD_BONUS = 0
```

the system is byte/ranking identical to B0 and writes no `lead.bin`
(`capture_lead_tokens` is not called, no C++ lead work runs).

---

# 11. Lead candidate quality results

Measured real `retrieve()` results:

| Dataset / metric | B0 | B0 + lead | Delta |
|---|---:|---:|---:|
| **TREC-COVID nDCG@10** | 0.74085 | **0.74219** | **+0.00134** |
| **TREC-COVID MAP@10** | 0.019517 | **0.019652** | **+0.000135** |
| **Touché** | 0.4509 | **0.4604** | **+0.0095** |
| **Cranfield** | 0.3012 | **0.3108** | **+0.0095** |
| **FiQA** | 0.2301 | **0.2347** | **+0.0046** |
| **SCIDOCS** | 0.1535 | **0.1576** | **+0.0042** |
| **NFCorpus** | 0.3310 | **0.3330** | **+0.0020** |
| **ArguAna** | 0.3496 | **0.3502** | ~flat |
| **SciFact** | 0.6775 | **0.6648** | **−0.0127** |
| **CACM** | 0.4796 | **0.4768** | ~−0.0028 |
| **BEIR-7 equal-domain** | 0.4191 | **0.4204** | **+0.0013** |
| fingerprint distance to the top public entry | 0.0600 | **0.0574** | −0.0026 |

This is the **first genuine broad quality improvement over B0 in the final campaign**:

- TREC improves;
- Touché improves materially;
- Cranfield improves materially;
- FiQA improves;
- SCIDOCS improves;
- NFCorpus improves;
- ArguAna essentially unchanged;
- SciFact is the one clear material loss;
- CACM is slightly worse.

Do not describe this as "we matched the top entry."
We did not.

---

# 12. How close the lead candidate is to the top public entry

Common fingerprint:

| Dataset | the top public entry | B0 | Lead candidate | Lead − the top public entry |
|---|---:|---:|---:|---:|
| TREC | 0.7438 | 0.7409 | **0.7422** | −0.0016 |
| Touché | 0.4533 | 0.4509 | **0.4604** | +0.0071 |
| Cranfield | 0.3322 | 0.3012 | **0.3108** | −0.0214 |
| CACM | 0.4942 | 0.4796 | **0.4768** | −0.0174 |
| ArguAna | 0.3425 | 0.3496 | **0.3502** | +0.0077 |
| SCIDOCS | 0.1555 | 0.1535 | **0.1576** | +0.0021 |

Interpretation:

- We are essentially in the top public entry's neighborhood on TREC, Touché and SCIDOCS.
- Cranfield closes about 31% of the original gap.
- CACM does not close; it worsens slightly.
- The aggregate fingerprint distance only improves modestly (~4% relative).
- Therefore the lead feature is promising because it **improves B0 broadly**, not because it proves we have reverse-engineered the top public entry.

---

# 13. Lead candidate engineering cost

## 13-new. LEADI3 (commit `5ed6b52`, clean-room measured) — CURRENT

Canonical local CORD-19/TREC control:

```text
B0 index:            15,655,767 B
lead index:          16,397,770 B      (+4.74 %)
  lead.bin in pack:     742,003 B      (LZMA; raw LEADI3 ~1.48 MB)

B0 build:            ~5.5 s
lead build:          ~10.8 s

query latency:       ~2.8 ms median   (neutral vs B0 — _lead_bonus() unchanged)
```

Lead build overhead ≈ 5 s splits: C++ capture ~1.8 s (threaded), Python
`lead_sets` + `encode` ~2.6 s, forward-index pass ~0.2 s. Folding
`lead_sets`/`encode` into C++ would recover ~2.5 s more (adds
tie-break/dedup parity surface — deferred; not needed for the size win).

`lead.bin` shrinks ~6× vs LEADI2 across 9 collections (0.11×–0.31× raw):
LEADI3 stores each lead term as a forward-term **rank** (small int),
delta-varint, LZMA — not a raw delta-varint term id + gzip. The lead
term-id sets, and therefore every ranking, are byte-identical.

**Do not reduce top-8 → top-4** — under LEADI2 that erased the Touché
gain (growth +19 % but Touché −0.004 not +0.010). Untested under LEADI3.

## 13-old. LEADI2 (commit `5290656`) — SUPERSEDED

```text
lead index: 20,031,567 B   (+28 %, +4,375,800 B lead.bin, delta-varint + gzip)
lead build: ~18 s          (Python json.loads + re-tokenise over the corpus)
```

---

# 14. Hidden-size estimate and score economics

Fact:

```text
B0 hidden index = 10,437,774 B
```

The lead candidate has not yet been run on the hidden evaluator.

## 14-new. LEADI3 (commit `5ed6b52`) — CURRENT

Local size multiplier:

```text
16,397,770 / 15,655,767 ≈ 1.0474
```

Predicted hidden size (estimate, not measured):

```text
10,437,774 × 1.0474 ≈ 10.93 MB      (+~0.49 MB vs B0 hidden)
```

Compared with the top public entry:

```text
top-entry hidden index   ≈ 12.25 MB
predicted LEADI3 hidden ≈ 10.93 MB   → ~1.3 MB SMALLER than the top public entry
```

Approx size-score cost (slope 0.00396 total score / MB):

```text
0.49 × 0.00396 ≈ 0.0019 total leaderboard score      (was ≈ 0.0116 for LEADI2)
```

## Net score economics (LEADI3, all else vs B0)

```text
size:        −0.0019
quality:     +0.0009 (equal-domain proxy +0.0013 nDCG × 0.70)
         ..  +0.0067 (Touché proxy +0.0095 nDCG × 0.70 — closest structural match, §6)
MAP@10:      −0.00005 (−0.0005 × 0.10)
efficiency:  build 5.5 s → 10.8 s local (+5.3 s; LEADI2 was +12.6 s).
             query latency neutral. Small negative, hard to quantify.

net EV ≈ −0.001 (equal-domain-like hidden) .. +0.005 (Touché/ad-hoc-like hidden)
        vs LEADI2's ≈ −0.005 .. −0.011 (size penalty dominated)
```

LEADI3 flips the candidate from "size penalty probably eats the gain" to
"net-positive under the most likely hidden-structure hypothesis, both
public guardrails improving". The residual build-time cost is the main
open efficiency risk (§19-remaining).

## 14-old. LEADI2 — SUPERSEDED

Multiplier 20,031,567 / 15,655,767 ≈ 1.2795 → hidden ≈ 13.36 MB
(+2.92 MB, ~1.1 MB *larger* than the top public entry), size-score loss ≈ 0.0116,
needing ~0.0165 nDCG to offset. This is why the §19 storage pass was
run.

---

# 15. What has been conclusively rejected / deprioritized

Do not reopen these without a new causal reason.

## Ranking/model directions already explored

- Bo1 / DFR / DPH / PL2 variants: no net win.
- BM25L / BM25+ as standalone replacements: no net win in our tested regimes.
- Linear reranker / coordinate-ascent combinations: rejected.
- SDM / proximity: rejected.
- near-duplicate suppression: rejected.
- acronym expansion / compound analyzer: rejected.
- raw/rank/uniform RM3 posterior as simple replacements under old RM3: rejected.
- top-N TF×IDF feedback vocabulary restriction under old RM3: rejected.
- PRF2 light hedge on H1: too little quality gain for latency.
- broad no-PRF2 H1 regime: interesting generalization trade, but TREC/Touché too weak.

## Memory work already done for B0

B0's persisted index has already undergone a dedicated compression pass:

- compressed `index.pack`;
- terms metadata high-compression;
- postings high-compression;
- docid table compact;
- local TREC persisted index reduced to 15,655,767 B;
- hidden index measured at 10,437,774 B;
- ranking unchanged.

Do not reopen generic B0 compression unless it directly helps store the **new lead signal** more compactly.

---

# 16. Previous reasoning mistakes to avoid

This section is intentionally explicit because long chats caused stale assumptions to survive.

## Mistake 1: hypothesis -> fact drift

Bad:

```text
hidden may be Robust04-like
therefore hidden is Robust04
```

Correct:

```text
Robust04 is one plausible structural model.
Use it as evidence, never as ground truth.
```

## Mistake 2: "remove PRF2" -> "RM3 alone"

This failed to preserve all of the stabilizing machinery of the system being emulated.

Always state exactly what is removed and what is held constant.

## Mistake 3: declaring raw-score posterior "falsified" too broadly

Raw score under ordinary BM25 is not equivalent to raw score under BM25+ + title.
The corrected campaign showed this interaction mattered.

## Mistake 4: claiming BM25+/title had "no causal path" to RM3

False. They are upstream:

```text
first-pass scores
-> feedback docs
-> feedback weights
-> relevance model
-> expansion
```

## Mistake 5: comparing absolute nDCG values across datasets

Example of invalid reasoning:

```text
hidden nDCG is 0.213 but CACM is 0.49,
therefore hidden is not classic-like
```

Different collections have different qrels and difficulty; absolute nDCG scales are not comparable that way.

## Mistake 6: treating the current lead bonus as identical to the top public entry's title mechanism

It is not.

Our current signal:

```text
final B0 fused RRF score
+ normalized query/lead IDF coverage bonus
```

the top public entry:

```text
title tf contributes to first-pass BM25+/title score
-> affects feedback/ranking pipeline
```

## Mistake 7: wasting the last hidden probe on B0

B0 is already measured and is the fallback.
A repeated B0 submission gives no new information and no upside.

---

# 17. Required methodology for all remaining work

Every proposed experiment must begin with these four lines:

```text
HYPOTHESIS:
EXACT BASE COMMIT/BRANCH:
ONLY VARIABLE CHANGED:
WHAT IS HELD CONSTANT:
```

Then report:

```text
ranking hash
TREC nDCG/MAP
Touché
Cranfield
CACM
SciFact
FiQA
NFCorpus
ArguAna
SCIDOCS
Quora if applicable
index bytes
build time
load time
mean/median/p95 query latency
tests
clean-room result
```

Any conclusion must distinguish:

```text
MEASURED FACT
INFERENCE
HYPOTHESIS
```

Do not collapse them together.

---

# 18. Current decision frontier

There are currently only two serious final states:

## Fallback

```text
B0 / student-competition
hidden nDCG = 0.2128
hidden MAP  = 0.1180
hidden index = 10,437,774 B
```

Known and safe.

## Candidate (LEADI3, commit `5ed6b52`, clean-room verified)

```text
student-lead-bonus
lead top-8 IDF terms in first 12 tokens, bonus weight 0.003
ranking hash = 9a9e872...   (unchanged)
index.pack   = 16,397,770 B  (+4.74% vs B0; est. hidden ~10.93 MB, ~1.3 MB < the top public entry)
build        = 10.8 s        (B0 ~5.5 s)
query        = ~2.8 ms       (neutral)
probe zip    = col764_a1/tmp2/2023CS10076_leadD_probe.zip
```

Quality is genuinely better on most public datasets (§11). After the §19
storage pass the size penalty is now small (~−0.0019 total score) and the
net EV is plausibly positive (§14-new). Remaining concern: +5.3 s build
time (efficiency component).

---

# 19. Storage pass — STATUS (updated 2026-09-02, commit `5ed6b52`)

**Do not restart ranking research.**

Original task: *preserve the exact lead-candidate ranking semantics and
hash while cutting its persisted-byte and build-time overhead.*

## A. Eliminate Python re-analysis build overhead — DONE (partial)

`Index.capture_lead_tokens` (C++, threaded) replaces the Python
`json.loads` + re-tokenise pass. Build 18 s → 10.8 s. Same lead sets,
same rankings, same `9a9e872…` hash (clean-room verified end-to-end).
**Remaining ~5.3 s vs B0**: Python `lead_sets` + `encode` (~2.6 s) + a
forward-index pass (~0.2 s) + the unavoidable C++ capture tokenise
(~1.8 s). A full C++ port of `lead_sets`/`encode` recovers ~2.5 s but
adds IDF-tie-break / dedup parity surface — **deferred** (do it only if
the build-time efficiency hit proves to matter on the hidden run).

## B. Audit lead storage representation — DONE

Audited (all ranking-identical, measured on TREC-COVID, LZMA):
- current LEADI2 (doc-major, term-id delta-varint + gzip): 4.38 MB
- [B] doc-major, implicit internal doc-id, term-id deltas: 2.46 MB
- [C] term-major, implicit doc-id, doc-id gap deltas: 1.86 MB
- **[D] doc-major, rank-within-forward-terms index: 0.74 MB** ← SHIPPED (LEADI3)

[D] wins because a forward-term rank is a small int (mean ~35), the
forward index is free at load, and lead ⊆ forward always (0 exceptions
across 9 collections; the rare 512-cap-truncated token is escaped).
1-bit-per-posting in the main index was rejected: ~0.9 MB, changes the
core format, hurts postings.bin compression, and would change semantics
(all lead terms, not top-8).

## C. Score economics — DONE

See §13-new / §14-new. LEADI3: +4.74% local, ~+0.49 MB hidden,
size-score ~−0.0019, hash/nDCG byte-identical.

## D. Quality-for-size Pareto — NOT NEEDED

Exact-semantics compression did not bottom out ([D] is ~6× smaller than
LEADI2 at zero ranking change), so no Pareto trade was taken. top-6 /
top-4 under LEADI3 remain untested and would be the first Pareto lever
if more size is ever needed.

## What's left before the probe

1. Decide whether the residual +5.3 s build time is acceptable, or do
   the deferred C++ `lead_sets`/`encode` port (A).
2. Re-confirm the §11 quality table on the LEADI3 lead.bin (done — real
   `retrieve()`, 9 collections, ±0.0000 vs canonical).
3. Then §20 guardrail checklist against `2023CS10076_leadD_probe.zip`.

---

# 20. Guardrails for the last hidden probe

A candidate should not be submitted merely because it beats B0 on TREC dev.

We care about expected hidden **total score**.

At minimum, before using the final probe, require:

1. clean-room validated submission zip;
2. deterministic ranking;
3. no large TREC regression;
4. Touché at least around B0, preferably higher;
5. no catastrophic broad cross-domain failure;
6. quantified index-size penalty;
7. quantified build/query efficiency cost;
8. a clear reason why expected hidden quality gain plausibly exceeds the systems penalty.

Current lead candidate quality profile is promising enough to continue engineering.
It is **not yet automatically the correct final probe** at +28% local index growth and ~3× build time.

---

# 21. Useful numerical checkpoints

## B0 vs lead

```text
TREC:
0.74085 -> 0.74219

Touché:
0.4509 -> 0.4604

Cranfield:
0.3012 -> 0.3108

FiQA:
0.2301 -> 0.2347

SCIDOCS:
0.1535 -> 0.1576

NFCorpus:
0.3310 -> 0.3330

ArguAna:
0.3496 -> 0.3502

SciFact:
0.6775 -> 0.6648

CACM:
0.4796 -> 0.4768
```

## Local systems (LEADI3, commit `5ed6b52`)

```text
B0 index:      15,655,767 B
lead index:    16,397,770 B     (+4.74 %; lead.bin 742,003 B in-pack, LZMA)

B0 build:      ~5.5 s
lead build:    ~10.8 s

lead query:    ~2.8 ms median   (neutral)

[superseded LEADI2: lead index 20,031,567 B / +28 % / build ~18 s]
```

## Hidden/leaderboard

```text
B0 hidden:
nDCG 0.2128
MAP  0.1180
index 10,437,774 B

the top public entry:
nDCG 0.2286
MAP  0.1254
index 12,245,865 B
```

---

# 22. Branch / artifact map

Keep these separate.

```text
student-competition
    canonical B0
    known hidden score
    DO NOT MODIFY

student-lead-rm3
    corrected the top public entry structural forensics
    commit mentioned in latest v2 report: 65d2e48

student-lead-bonus
    current lead/title candidate — current frontier
    HEAD 5ed6b52 (LEADI3 + C++ capture); 5290656 = LEADI2 (superseded)

H1 branch / rm3-only probe
    historical experiment
    NOT current base
```

Archives:

```text
B0:
2023CS10076.zip / 2023CS10076(7).zip

H1:
2023CS10076_H1_rm3only_probe.zip

rejected light PRF2 hedge:
2023CS10076_hedge_wp010_probe.zip

current lead candidate (LEADI3, clean-room verified, HEAD 5ed6b52):
col764_a1/tmp2/2023CS10076_leadD_probe.zip

superseded lead candidate (LEADI2):
col764_a1/tmp2/2023CS10076_leadbonus_probe.zip
```

Exact final submission filename, when actually submitting, must be:

```text
2023CS10076.zip
```

---

# 23. Final instruction to the fresh Claude instance

Do not assume the prior Claude was correct simply because a result is written in a log.

Use this hierarchy:

```text
1. reproducible measured result
2. source code / exact experiment definition
3. user-supplied competitor fact
4. inference
5. hypothesis
```

Before recommending any new branch or submission, answer:

```text
What exact causal hypothesis are we testing?
Does the experiment isolate it?
What is the public quality delta?
What is the persisted-byte delta?
What is the efficiency delta?
What is the estimated total leaderboard-score delta?
Why is this worth the one remaining hidden probe?
```

The project is no longer in "search everywhere" mode.

It is in:

```text
B0 is safe.
Lead signal is the first real broad improvement.
Now make that signal cheap enough to justify the last probe.
```

That is the current canonical state.
