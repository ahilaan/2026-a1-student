# COL 7364/764 Assignment 1 — Robust04 Reproduction + PRF Robustification Plan

> **Audience:** Codex High mode working directly on the current first-place branch.
>
> **Primary goal:** reproduce the observed cross-dataset degradation on a large, realistic sparse-retrieval collection, then make the **PRF2 + corrected RM3** ranking stack robust to lower-relevance-density / harder ad-hoc retrieval **without giving up the TREC-COVID quality peak or the production-grade size/latency/build-time advantages**.
>
> **This is not a Robust04 tuning exercise.** Robust04 is being used as a *large adversarial laboratory* for a failure mode already observed on SciFact, FiQA, SCIDOCS, and the private leaderboard. Any final change must remain dataset-agnostic and must survive cross-dataset validation.

---

# 0. Read this before touching code

The existing cross-dataset audit has already established:

```text
TREC-COVID:
    BM25   0.66851
    fusion 0.75013
    delta +0.08162 nDCG@10

NFCorpus:
    delta -0.00049

SciFact:
    delta -0.02290

ArguAna:
    delta +0.00500

FiQA:
    delta -0.02313

SCIDOCS:
    delta -0.00472
```

The failure is therefore real, but **low relevance density alone is not a sufficient explanation**. ArguAna has ~1 relevant document/query and still improves slightly.

The current most defensible hypothesis is:

> PRF works when the first-pass feedback set contains a stable, query-relevant lexical signal. It fails when the top-ranked nonrelevant documents form a coherent cluster that pseudo-feedback confidently mistakes for the information need.

The previous audit also found:

```text
simple BM25-score confidence gate       -> unreliable
PRF2/RM3 disagreement alone             -> unreliable
query length alone                       -> unreliable
dataset relevance density                -> useful risk prior, not runtime signal
BM25 safety arm w=0.1                    -> Pareto-improves all six audited datasets
```

The best existing safety candidate is:

```text
RRF(PRF2=1.0, RM3=0.4, BM25=0.1)
```

It:

- slightly improves TREC-COVID nDCG;
- remains inside the TREC MAP guardrail;
- improves every audited dataset relative to the current two-arm fusion;
- reduces but does not eliminate SciFact/FiQA negative transfer.

Do **not** restart the old generalization audit. Build from it.

---

# 1. Current production baseline

Freeze the exact branch before this work.

Expected current system:

```text
BM25:
    k1 = 2.4
    b  = 0.6

feedback:
    PRF2
    corrected RM3

fusion:
    PRF2 weight = 1.0
    RM3 weight  = 0.4
    RRF c       = 60
    depth       = 100

TREC-COVID:
    nDCG@10 ≈ 0.7501
    MAP@10  ≈ 0.0195

systems:
    persisted index ≈ 16.89 MB
    query mean ≈ 2.2–2.7 ms depending benchmark harness/run
    build ≈ 5–6 s
```

Create a tag before any changes:

```bash
git tag robust-prf-baseline-0.7501
```

Record:

```text
git commit
test count
ranking SHA256
TREC run SHA256
nDCG@10
MAP@10
P@10
index bytes
build seconds
load seconds
query mean
query median
query p95
build peak RSS
loaded RSS
```

No accepted change may silently alter these without a logged reason.

---

# 2. Why Robust04 is the right next adversarial corpus

Use **the entire Robust04 corpus**, not a document sample.

Preferred `ir_datasets` collection:

```text
disks45/nocr/trec-robust-2004
```

The old alias:

```text
trec-robust04
```

is deprecated because the newer `disks45/nocr/...` parser is better.

Known collection profile:

```text
documents: 528,155
type:      newswire / news articles
queries:   250 TREC topics
usable topics with relevance: 249
qrels:     deep judgments
mean relevant/topic: ~69.9
minimum relevant/topic: 3
maximum relevant/topic: 448
raw text: roughly 1.9 GB in the original TREC collection
```

The collection is much larger than TREC-COVID in document count and has dramatically fewer relevant documents per topic.

It also contains deliberately difficult Robust-track topics.

This makes it useful for **both**:

1. ranking robustness;
2. systems scaling.

### Data access constraint

Robust04 documents are copyrighted TREC disks 4/5 data.

Do not scrape or download them from unofficial sources.

Use an institutionally permitted copy / NIST agreement and place/link it where `ir_datasets` expects it.

If the documents are unavailable locally, report the access blocker rather than substituting a random corpus and calling it Robust04.

---

# 3. IMPORTANT: do not sample the corpus

Index:

```text
all 528,155 documents
```

for every Robust04 experiment.

Sampling documents changes:

```text
DF
IDF
average document length
collection term frequency
feedback contamination
posting-list density
candidate distribution
compression behavior
query latency
```

which would make the experiment much less representative.

It is fine to use topic folds for parameter selection.

It is **not** fine to sample the document collection.

---

# 4. Robust04 query protocol

Robust04 topics have:

```text
title
description
narrative
```

The assignment engine accepts a single query string.

## Primary evaluation: title only

Use:

```text
query = title
```

for the main experiment.

Reason:

- title queries are the standard terse ad-hoc setting;
- they create a realistic query-ambiguity / vocabulary-mismatch challenge;
- the predefined Robust04 folds are commonly described as title-query folds;
- adding description/narrative can hide PRF failure by supplying much more relevance language.

## Secondary sensitivity run

After the entire title-query experiment is frozen, optionally report:

```text
title + description
```

as a sensitivity analysis.

Do **not** select production parameters using whichever query formulation makes the system look best.

Do not use narrative in the main experiment.

---

# 5. Robust04 topic protocol

Use all available official topics for the overall result.

Because one of the original 250 topics has no relevant document, report:

```text
all 249 evaluable topics
```

where appropriate.

Also use the predefined Robust04 folds:

```text
fold1
fold2
fold3
fold4
fold5
```

Each fold uses the **same full 528k-document corpus** and approximately 50 topics.

These are topic-validation splits, not corpus samples.

Record:

```text
overall 249-topic result
fold1
fold2
fold3
fold4
fold5
```

If the canonical Robust04 "hard 50" topic list can be obtained reliably from the official collection metadata/source, report it as an additional stress slice.

Do not tune specifically to the hard-50 slice.

---

# 6. Evaluation metric contract

Use the assignment's own metric implementation wherever possible:

```text
harness/metrics.py
```

because the goal is to understand behavior under the course scoring semantics.

For Robust04:

```text
relevance > 0 => relevant for MAP/P@k
graded relevance => preserve for nDCG
```

Also optionally verify one frozen run using `trec_eval` for sanity, but do not mix metric definitions when comparing engine variants.

Record at least:

```text
nDCG@10
MAP@10
P@10
MRR@10
```

---

# 7. PHASE A — reproduce the degradation before optimizing anything

This phase is mandatory.

Do **not** modify production ranking code before the frozen table exists.

Run, with exact current parameters:

```text
1. BM25
2. PRF2
3. corrected RM3
4. current PRF2 ⊕ RM3 fusion
5. existing offline BM25-safety candidate:
       RRF(PRF2=1.0, RM3=0.4, BM25=0.1)
```

No parameter retuning.

Required table:

| System | nDCG@10 | MAP@10 | P@10 | ΔnDCG vs BM25 |
|---|---:|---:|---:|---:|
| BM25 | | | | 0 |
| PRF2 | | | | |
| RM3 | | | | |
| PRF2⊕RM3 | | | | |
| + BM25 safety arm | | | | |

Then report the same five rows for every Robust04 fold.

---

# 8. What counts as reproducing the failure?

The exact hidden leaderboard numbers are **not** the target.

Do not try to make Robust04 nDCG equal `0.1990`.

The hypothesis is reproduced if the qualitative mechanism appears:

```text
current fusion materially underperforms BM25
OR
PRF2/RM3 show substantial topic-level catastrophic regressions
OR
feedback advantage is much smaller / less stable than on TREC-COVID
```

A useful strong signal would be:

```text
Fusion - BM25 <= -0.01 nDCG@10
```

on the full Robust04 topic set.

But do not force this threshold.

If fusion is positive on Robust04, report that clearly. It would mean Robust04 is not reproducing the hidden-like failure as strongly as expected.

Still inspect the hard-topic slice and per-topic tail.

---

# 9. Per-topic Robust04 failure report

For BM25 vs current fusion, report:

```text
helped
hurt
unchanged
mean delta
median delta
10th percentile delta
worst 20 topics
best 20 topics
```

For each badly hurt topic log:

```text
query text
analyzed query terms
query term df/idf
BM25 top 10
PRF2 top 10
RM3 top 10
fusion top 10
relevance labels offline
feedback docs
PRF2 expansion terms
RM3 expansion terms
original-query weighted coverage per feedback doc
```

The goal is to understand whether the failure resembles:

```text
wrong coherent feedback cluster
too-deep feedback set
one expansion term dominates
query facet collapse
feedback arms drift together
```

---

# 10. The core research objective

We are **not** trying to produce:

```text
TREC-COVID config
Robust04 config
SciFact config
FiQA config
```

We want a **single dataset-agnostic engine**.

The desired architecture is:

```text
original query
      ↓
BM25 first pass
      ↓
estimate how trustworthy pseudo-feedback is
      ↓
robust PRF2 + robust RM3
      ↓
BM25 safety signal retained
      ↓
rank fusion
```

The engine should learn to be conservative **from query-local evidence**, not from dataset identity.

---

# 11. Why the previous confidence gate was insufficient

The previous audit tested features such as:

```text
mean query IDF
BM25 score separation
score CV / entropy
PRF2-RM3 disagreement
query length
```

No single feature generalized reliably.

Do not rerun the same one-threshold experiment.

The next changes should target the PRF mechanism **directly**.

The strongest directions below are deliberately designed around feedback contamination.

---

# 12. Change G1 — ship-candidate BM25 safety arm

This is the lowest-risk change and should be implemented first after Robust04 reproduction.

Current final fusion:

\[
R(d)
=
\frac{1.0}{c+r_{PRF2}(d)}
+
\frac{0.4}{c+r_{RM3}(d)}
\]

Candidate:

\[
R(d)
=
\frac{1.0}{c+r_{PRF2}(d)}
+
\frac{0.4}{c+r_{RM3}(d)}
+
\frac{w_B}{c+r_{BM25}(d)}
\]

Start with the already-supported:

```text
w_B = 0.1
```

Do not immediately sweep 50 weights.

Test:

```text
0.05
0.10
0.15
0.20
```

only if Robust04 shows that 0.1 is insufficient.

### Why this is attractive

- BM25 cannot suffer PRF query drift.
- The first-pass BM25 ranking already exists.
- No extra posting traversal should be necessary.
- No persisted bytes.
- Near-zero merge cost.
- Previous audit: w=0.1 improved all six datasets and slightly improved TREC nDCG.

### Implementation requirement

The shared C++ scorer should return/reuse the already-computed first-pass BM25 ranking.

Do **not** run BM25 a second time.

### Acceptance

A safety arm is acceptable only if:

```text
TREC nDCG loss <= 0.003
TREC MAP loss  <= 0.0005
```

and Robust04 / sparse-domain negative transfer improves.

---

# 13. Change G2 — original-query-anchored feedback-document weighting

Problem:

A high-ranked document can enter the feedback set because it matches only one strong/generic query term, then inject unrelated vocabulary.

For each feedback document define an **IDF-weighted original-query coverage**:

\[
A(d,q)
=
\frac{
\sum_{t \in q \cap d} IDF(t)
}{
\sum_{t \in q} IDF(t)
}
\]

Range:

```text
0 ... 1
```

Modify feedback-document weight smoothly:

\[
w'(d)
=
w_{existing}(d)
\cdot
(\epsilon + A(d,q))^\eta
\]

Test only:

```text
eta ∈ {0.5, 1.0}
epsilon small
```

Do not use a hard coverage threshold initially.

### PRF2 integration

Where PRF2 currently accumulates term evidence from a feedback doc, multiply the doc contribution by the anchor weight.

### RM3 integration

Multiply the existing feedback-document posterior / rank weight by the anchor factor and renormalize.

### Why this may generalize

This does not assume:

```text
few relevant docs
many relevant docs
biomedical
newswire
```

It only says:

> A document that preserves more of the original information need is safer evidence for expansion.

### Important caveat

Vocabulary mismatch is the reason feedback exists.

Therefore do **not** require 100% original-query coverage.

Use smooth weighting.

---

# 14. Change G3 — contrastive pseudo-feedback using hard negatives

Current PRF asks:

> Which terms are common in top feedback docs?

A robust version should also ask:

> Are these terms actually distinctive of the top feedback set, or are they common throughout the entire plausible-but-nonrelevant candidate region?

Use:

```text
positive set P = top feedback docs
hard-negative set H = lower-ranked BM25 candidates
```

Suggested starting sets:

```text
P = ranks 1..40 or 1..60
H = ranks 61..160
```

The exact ranges must remain small in the initial experiment.

The first-pass accumulator already exists; selecting top ~160/200 should not require another posting scan.

For candidate expansion term `t`:

```text
r = # positive docs containing t
R = |P|

h = # hard-negative docs containing t
H = |H|
```

Compute a smoothed local log-odds contrast:

\[
C(t)
=
\log
\frac{r+\alpha}{R-r+\alpha}
-
\log
\frac{h+\alpha}{H-h+\alpha}
\]

with a fixed small smoothing constant such as:

```text
alpha = 0.5
```

Then either:

```text
filter C(t) <= 0
```

or more conservatively:

```text
trust(t) = sigmoid(C(t))
new_weight(t) = old_weight(t) * trust(t)
```

Start with soft weighting.

### Why this differs from the previously rejected KL expansion

The previous KL experiment used a broad/background term-selection model.

This uses a **query-local hard-negative background**:

```text
documents BM25 thought were plausible
but ranked below the feedback set
```

That directly attacks coherent nonrelevant clusters.

### Systems cost

Potential cost:

```text
forward scans for ~100 additional docs
```

Measure it.

Use the CSR forward index.

No persisted bytes should be required.

---

# 15. Change G4 — multi-depth feedback stability

Fixed:

```text
F = 60
```

was tuned on TREC-COVID, where deep pseudo-feedback is unusually safe.

Instead of immediately choosing a new global F, use the **same one-pass feedback scan** to examine multiple prefixes:

```text
F = 10
F = 20
F = 40
F = 60
```

At each checkpoint build lightweight feedback term statistics.

No extra index traversal should be required.

For each expansion model record:

```text
top-M term set
normalized term weights
```

Define stability between depths using:

```text
weighted Jaccard
top-M overlap
or Jensen-Shannon divergence for normalized RM3 models
```

A term is particularly trustworthy if it:

```text
appears in strong positions at multiple feedback depths
```

rather than appearing only after noisy deeper documents are added.

---

# 16. Change G5 — stable-term PRF instead of fixed-depth PRF

Use the multi-depth statistics above to form a robust expansion.

For each candidate term `t`, let:

```text
w10(t)
w20(t)
w40(t)
w60(t)
```

be normalized feedback weights.

Possible conservative aggregators:

### Median weight

\[
w_{stable}(t)
=
median(w_{10},w_{20},w_{40},w_{60})
\]

### Persistence count

```text
keep t only if it appears in top M* at >= 2 checkpoints
```

### Lower-envelope weighting

```text
w_stable(t) = second-smallest positive checkpoint weight
```

Start with median / persistence.

Do not use the minimum; it can remove legitimate terms absent from F=10 due to low sample size.

### Why this helps

A noise term introduced by lower-ranked documents should be less stable across feedback depth.

A genuinely central term should tend to persist.

### Efficiency

All statistics come from one forward scan.

Only one final posting-based retrieval should occur.

---

# 17. Change G6 — adaptive feedback depth from stability, not dataset identity

Only after G4 diagnostics show a reliable relationship.

Possible policy:

```text
scan feedback docs incrementally
build models at F=10,20,40,60

if model stabilizes strongly by F=20:
    stop / use F=20

if model continues changing:
    do NOT automatically use F=60
    either:
        use stable-term aggregate
        or reduce feedback strength
        or increase BM25 safety weight
```

Do not say:

```text
Robust04 -> F=20
TREC-COVID -> F=60
```

That is exactly what this project is trying to avoid.

---

# 18. Change G7 — expansion-mass / dominance cap

Catastrophic PRF failures often occur when a few expansion terms dominate the original query.

For each feedback arm compute:

```text
original query total weight
expansion total weight
largest expansion-term weight
```

Add an optional generic limiter:

```text
max expansion mass relative to original query
max individual expansion-term fraction
```

Example conceptual constraints:

\[
\sum w_{expansion}
\le
\rho \sum w_{original}
\]

and:

\[
w_t
\le
\tau \sum w_{expansion}
\]

Do not choose aggressive caps initially.

Run diagnostics first and see whether bad Robust04/SciFact/FiQA queries exhibit much higher dominance than helped TREC queries.

Only then test a tiny grid.

---

# 19. Change G8 — counterfactual original-query retention

Instead of trying to predict retrieval quality from query features, measure what feedback **actually did**.

For the final feedback result top 10, compute an original-query anchor score.

Possible cheap signal:

```text
weighted original-query coverage of each returned doc
```

or reuse the original BM25 score for candidate docs.

Define:

\[
Retention
=
\frac{
mean_{d \in top10_{feedback}} originalEvidence(d)
}{
mean_{d \in top10_{BM25}} originalEvidence(d)
}
\]

If feedback produces a top 10 whose original-query evidence collapses, it may have drifted.

Do not hard-gate on this immediately.

First test whether low retention predicts negative feedback delta across:

```text
TREC-COVID
Robust04
SciFact
FiQA
NFCorpus
ArguAna
SCIDOCS
```

If stable, it becomes a candidate feedback-trust feature.

---

# 20. Change G9 — correlated-drift detector

Previous result:

```text
PRF2/RM3 disagreement alone -> not predictive
```

Do not retry it.

The more specific dangerous case is:

```text
PRF2 agrees strongly with RM3
BUT
both depart strongly from BM25
```

That means both feedback models may have locked onto the same wrong pseudo-relevant cluster.

Use a shallow top-k overlap signal.

Example:

```text
A = overlap(PRF2 top20, RM3 top20) / 20

B1 = overlap(PRF2 top20, BM25 top20) / 20
B2 = overlap(RM3 top20, BM25 top20) / 20

D = A * (1 - (B1+B2)/2)
```

High `D`:

```text
feedback arms agree with each other
feedback arms disagree with original retrieval
```

First use this only as a diagnostic.

If it predicts failure across domains, make BM25 safety weight increase smoothly with `D`.

---

# 21. Change G10 — adaptive BM25 safety weight

Only if a reliable trust/drift signal emerges.

Instead of:

```text
BM25 weight = 0.1 always
```

use:

```text
BM25 weight =
    0.1 + bounded extra protection
```

For example conceptually:

\[
w_B
=
0.1 + \gamma(1-Trust)
\]

with a cap.

The purpose is not to choose between:

```text
BM25
feedback
```

as a hard binary gate.

Hard gating already failed.

The purpose is **smooth shrinkage toward BM25 when feedback looks risky**.

This is much less brittle.

Keep at most:

```text
one trust feature
one slope
one cap
```

unless cross-dataset evidence strongly justifies more.

---

# 22. Recommended implementation sequence

Do **not** implement G1–G10 simultaneously.

The sequence should be:

```text
A. Robust04 frozen reproduction
B. G1 BM25 safety arm
C. G2 anchored feedback-doc weighting
D. G3 hard-negative contrastive term trust
E. G4/G5 multi-depth stable feedback
F. only then investigate G8/G9 adaptive shrinkage
G. use G6/G7 only if diagnostics show need
```

At every step, measure marginal contribution relative to the strongest already-accepted candidate.

---

# 23. Why G2/G3/G5 are the highest-value PRF changes

They attack three distinct contamination mechanisms.

## G2: bad feedback documents

```text
top-ranked doc barely represents original query
```

→ anchor document contributions.

## G3: misleading feedback terms

```text
term is common in top docs but also common in plausible nonrelevant tail
```

→ contrast against hard negatives.

## G5: depth-sensitive noise

```text
term appears only after lower-ranked documents are admitted
```

→ require stability across feedback depths.

These changes modify the **feedback estimator itself**, rather than trying to guess dataset type.

That is the central objective.

---

# 24. Candidate robust PRF architecture

A plausible end-state, only if experiments support each component:

```text
analyze query
      ↓
one BM25 first pass
      ↓
retain BM25 ranking as safety arm
      ↓
scan top ~160 docs once through CSR forward index
      ↓
compute:
    original-query anchor per doc
    positive feedback statistics
    hard-negative statistics
    prefix stats F=10/20/40/60
      ↓
PRF2:
    anchored doc support
    × hard-negative term trust
    × depth stability
      ↓
RM3:
    anchored doc posterior
    × hard-negative term trust
    × depth stability
      ↓
one shared final candidate re-score
      ↓
RRF:
    PRF2
    RM3
    small BM25 safety arm
      ↓
optional smooth extra BM25 protection
only if a cross-domain trust signal survives
```

This still remains a sparse classical retrieval engine.

No embeddings.
No pretrained model.
No external search library.

---

# 25. Cross-dataset validation — do not overfit to Robust04

Robust04 is the new adversarial development environment, but it cannot become the new TREC-COVID.

Maintain the existing external suite:

```text
TREC-COVID
NFCorpus
SciFact
ArguAna
FiQA
SCIDOCS
Robust04
```

Optional later:

```text
CQADupStack technical subset
Touché
```

Every candidate must be evaluated with **one global parameter set**.

No dataset-specific parameters.

---

# 26. Two-level validation protocol

## Level 1 — Robust04 topic folds

Use Robust04 fold1–fold5 to check:

```text
is the effect broad across topics?
or driven by one strange subset?
```

For a parameterized candidate:

```text
select on 4 folds
evaluate on held-out fold
rotate 5 times
```

This protects against topic-level Robust04 overfit.

## Level 2 — dataset-level holdout

Treat each dataset as one domain.

For each candidate family, perform leave-one-dataset-out reasoning:

```text
select/justify parameters on other domains
evaluate held-out domain
```

The strongest evidence is when:

```text
a parameter/policy selected without Robust04 still improves Robust04
```

and:

```text
a policy selected without TREC still preserves much of the TREC gain
```

Do not pool all queries across datasets into one random CV split.

That would leak domain information.

---

# 27. Robust objective

For dataset `D`:

\[
g_D
=
nDCG@10(candidate,D)
-
nDCG@10(BM25,D)
\]

Report:

```text
mean g_D
median g_D
worst g_D
# positive domains
# negative domains
```

Also compare against the current fusion:

\[
h_D
=
nDCG@10(candidate,D)
-
nDCG@10(currentFusion,D)
\]

The candidate should improve **worst-domain regret**, not just average score.

---

# 28. TREC-COVID protection

TREC-COVID is still competitively important.

Hard guardrails:

```text
preferred:
    no nDCG loss

acceptable maximum:
    nDCG@10 loss <= 0.003
    MAP@10 loss  <= 0.0005
```

Given the current safety arm already slightly improves TREC nDCG, there is no reason to casually spend TREC performance.

A candidate that improves Robust04 by +0.03 but loses TREC by -0.02 is **not** a robust solution.

It is a new overfit.

---

# 29. Systems protection

The current engineering advantage is a major reason the system is first.

Generalization work must preserve it.

## Persisted index

Robust PRF features should be query-time/load-time statistics.

Target:

```text
TREC persisted index unchanged at ~16.9 MB
```

Do not add positions or another persisted forward structure.

## Query latency

Current TREC target:

```text
~2.2–2.7 ms mean
```

Acceptance:

```text
preferred <= 2.5 ms under the canonical 30× bench
review if > 2.7 ms
reject major regressions unless quality gain is exceptional
```

For Robust04, report relative overhead:

```text
candidate_ms / frozen_ms
```

rather than comparing absolute milliseconds to TREC.

## Build time

Ranking-only changes should not materially affect build time.

## Load time

May reconstruct derived statistics because load is not the main graded timing path, but keep memory safe.

---

# 30. Robust04 is also a mandatory memory-scaling test

The full Robust04 source is roughly 1.9 GB of text and contains 528k documents.

This may expose a risk in the current deterministic parallel build:

```text
whole-file corpus read
+
worker-local structures
+
stemming memo
```

The assignment evaluator has only 8 GB RAM.

Measure peak RSS explicitly.

Required:

```text
/usr/bin/time -v <build command>
```

or an equivalent reliable peak-RSS measurement.

Record:

```text
Maximum resident set size
build time
index size
```

---

# 31. If whole-file build memory is too high

Do not sacrifice parallel build speed immediately.

Replace:

```text
read complete corpus into one giant mutable string
```

with a bounded design.

Preferred Linux design:

```text
mmap corpus read-only
find newline boundaries
give each worker a byte range
worker parses only complete lines in its range
```

Benefits:

```text
no second 1.9GB heap copy
OS paging handles input
threads share mapped pages
deterministic byte ranges
```

Provide a portable fallback for non-POSIX development if needed.

The evaluation platform is Ubuntu, so POSIX mmap is acceptable if implemented carefully.

Do not use `-march=native` or CPU-specific intrinsics.

---

# 32. Stemming-cache memory audit

Build-time stem memoization produced a huge TREC speedup.

On a large heterogeneous news corpus, the number of unique surface forms may be much larger.

Record:

```text
cache entries
cache bytes / estimate
hit rate
miss rate
```

If it grows without bound and materially raises peak RSS, test a bounded policy.

Possible simple policy:

```text
cache up to N entries
then stop inserting new rare forms
continue reading existing entries
```

This preserves most benefit from common words without implementing an expensive LRU.

Only change this if Robust04 peak RSS shows a real problem.

---

# 33. Query-latency scaling audit on 528k docs

Record for:

```text
BM25
PRF2
RM3
current fusion
robust candidate
```

at least:

```text
mean
median
p95
max
```

The current dense accumulator beat MaxScore on 171k TREC-COVID.

Do **not** assume that remains true on 528k news documents.

If Robust04 query latency becomes problematic:

1. profile first;
2. inspect sum of posting-list lengths per query;
3. benchmark existing MaxScore `engine=1` on Robust04.

Do not ship a pruning engine merely because the corpus is larger.

Ranking equality / floating-order behavior still matters.

---

# 34. Optional engine selection for scale — only if measurements justify it

If:

```text
dense accumulator wins short/cheap queries
MaxScore wins very expensive high-DF queries
```

a query-local systems selector may be considered using a **cost estimate**, not dataset identity.

Possible cost proxy:

\[
Cost(q)
=
\sum_{t \in weightedQuery} DF(t)
\]

or:

```text
sum posting lengths
number of weighted terms
```

Then:

```text
cheap query -> dense accumulator
expensive query -> exact pruning engine
```

But only implement if:

```text
ranking equivalence is resolved
AND
p95 latency materially improves
```

This is lower priority than PRF robustness.

---

# 35. Robust04 compression result is diagnostic, not a new optimization target

Record:

```text
raw corpus bytes
persisted index bytes
bytes/doc
bytes/posting
vocabulary size
posting count
```

Do not spend time trying to make Robust04 index as small as TREC-COVID.

Different corpora naturally produce different index sizes.

The important questions are:

```text
does the codec remain compact?
does save/load remain deterministic?
does memory stay under budget?
```

---

# 36. Concrete experiment matrix

Do not execute a giant Cartesian product.

Use staged A/B experiments.

## Baselines

```text
B0 = BM25
B1 = current PRF2
B2 = current corrected RM3
B3 = current PRF2⊕RM3
B4 = B3 + BM25 safety 0.1
```

## Feedback-doc anchoring

```text
A1 = eta 0.5
A2 = eta 1.0
```

Always compare to B4 once B4 is accepted.

## Hard-negative contrast

Initial:

```text
positive = top 60
negative = ranks 61..160
soft contrast weighting
```

If promising, vary only one dimension:

```text
positive 40 vs 60
```

Do not immediately vary 10 parameters.

## Multi-depth stability

Fixed checkpoints:

```text
10,20,40,60
```

Try:

```text
median stable weight
persistence >= 2 checkpoints
```

## Adaptive safety

Only after diagnostics:

```text
fixed BM25 0.1
vs
0.1 + one bounded drift feature
```

---

# 37. Required ablation table

For every accepted candidate:

| Component | TREC ΔnDCG | Robust04 ΔnDCG | SciFact Δ | FiQA Δ | median domain Δ | worst domain Δ | query ms Δ | bytes Δ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BM25 safety | | | | | | | | |
| anchor docs | | | | | | | | |
| hard-neg contrast | | | | | | | | |
| depth stability | | | | | | | | |
| adaptive safety | | | | | | | | |

Marginal contribution matters.

Do not keep a feature because it helped before stronger features were added.

---

# 38. Catastrophic-query metric

Mean nDCG can hide the exact failure we are trying to solve.

For each domain report:

```text
# topics with delta <= -0.05
# topics with delta <= -0.10
# topics with delta <= -0.20
worst delta
10th percentile delta
```

A robust candidate should substantially reduce catastrophic PRF failures.

This may be more important than gaining +0.002 mean nDCG.

---

# 39. A useful robustness score

For each candidate, compute:

```text
mean domain gain vs BM25
median domain gain vs BM25
worst domain gain vs BM25
catastrophic query count
TREC regression
```

Do not collapse everything to one magic scalar during development.

If a scalar is needed for automated search, use a robust objective with an explicit worst-domain penalty, for example:

\[
J
=
mean_D(g_D)
+
0.5 \cdot min_D(g_D)
\]

subject to TREC guardrails.

Do not tune the coefficient excessively.

---

# 40. Diagnose relevance density without using it at runtime

For Robust04 compute:

```text
relevant docs per query
BM25 top10 precision
BM25 top20 relevant count
BM25 top60 relevant count
```

using qrels **offline only**.

Then stratify:

```text
very low feedback precision
medium feedback precision
high feedback precision
```

and compare PRF delta.

This answers:

> Is feedback-set contamination actually the mechanism?

Do not expose relevance density or qrels to production code.

---

# 41. Specific mechanism test: coherent wrong clusters

For the worst 20 Robust04 queries:

1. inspect top BM25 feedback docs;
2. identify expansion terms;
3. compare term support in:
   - top 60;
   - ranks 61–160;
4. measure original-query anchor;
5. measure multi-depth stability.

The strong signature of the hypothesized failure is:

```text
expansion term:
    high support in top 60
    but also high support in near-tail hard negatives
```

or:

```text
term only becomes important at deeper feedback depths
```

or:

```text
feedback docs have weak original-query coverage
```

If none of these occur, revise the hypothesis rather than forcing the new algorithms.

---

# 42. Do not infer hidden-dataset identity from Robust04 success

The private leaderboard may or may not use Robust04.

This project intentionally avoids depending on that answer.

Robust04 is useful because it provides:

```text
large corpus
newswire domain
deep qrels
hard topics
much lower relevance density than TREC-COVID
well-established title-query setting
```

The desired result is:

> a system that handles Robust04-like failure conditions,

not:

> a system that detects Robust04.

No hidden-score reverse engineering may enter runtime code.

---

# 43. Go / no-go checkpoints

## Checkpoint 1 — Robust04 accessible

Required:

```text
full 528,155 docs
queries
qrels
```

If unavailable due NIST licensing, stop and report.

## Checkpoint 2 — frozen reproduction complete

Required:

```text
BM25/PRF2/RM3/fusion/safety results
all topics
five folds
per-topic deltas
systems metrics
```

No PRF code changes before this.

## Checkpoint 3 — hypothesis supported

Proceed with PRF robustness work only if Robust04 or its hard slices show meaningful feedback instability.

If not:

```text
do not manufacture a degradation
```

Use SciFact/FiQA as the adversarial development signals instead.

## Checkpoint 4 — robust candidate exists

Must improve:

```text
Robust04-like failures
SciFact/FiQA or other negative-transfer domains
```

while preserving TREC.

## Checkpoint 5 — systems preserved

30× TREC benchmark + Robust04 stress test.

---

# 44. Production acceptance criteria

A new ranker may replace the current production fusion only if:

## TREC-COVID

```text
nDCG loss <= 0.003
MAP loss  <= 0.0005
prefer no loss
```

## Robust04

Prefer:

```text
material improvement vs current fusion
fewer catastrophic topics
closer to or above BM25
```

## Existing generalization suite

Prefer:

```text
SciFact regression reduced
FiQA regression reduced
SCIDOCS no worse
NFCorpus no worse
ArguAna no worse
```

## Domain robustness

```text
median domain delta vs BM25 >= current
worst domain delta vs BM25 materially better
```

## Systems

```text
TREC persisted bytes ~unchanged
TREC query latency preferably <= 2.5 ms
no major p95 regression
build ~unchanged
peak RSS < 8 GB
deterministic
clean fresh-process load/retrieve
```

---

# 45. Expected likely end-state

Do not assume this before testing, but a plausible robust final system is:

```text
BM25 first pass
        ↓
shared feedback scan
        ↓
anchored PRF2 + anchored RM3
        ↓
hard-negative contrastive discount
        ↓
multi-depth stability filter
        ↓
shared final re-score
        ↓
RRF(PRF2, RM3, small BM25 safety arm)
```

This is preferable to a complex learned gate if it achieves similar robustness.

Why:

```text
fewer parameters
no domain classifier
no training artifact
easy viva explanation
near-zero persistence cost
predictable latency
```

---

# 46. What if none of the PRF-internal changes beat the simple safety arm?

That is a valid outcome.

If:

```text
BM25 safety w=0.1
```

is consistently Pareto-improving, but anchoring / contrast / stability do not survive cross-domain validation:

> Ship the small safety arm and stop.

A simple global shrinkage toward a strong baseline can be more robust than a complicated adaptive PRF.

Do not add complexity for its own sake.

---

# 47. What if Robust04 shows current fusion already beats BM25?

Then the "Robust04-like relevance sparsity" hypothesis is incomplete.

Do not tune to make it fail.

Instead:

1. compare the official Robust04 hard topics;
2. compare SciFact and FiQA failure cases;
3. identify what those datasets share that Robust04 does not;
4. continue using the same generic PRF-robustness mechanisms if their diagnostics support them.

The full Robust04 run is still valuable as:

```text
large-scale system stress
newswire domain transfer
additional cross-domain validation
```

---

# 48. Required artifacts

Create/update:

```text
ROBUST_PRF_GENERALIZATION_LOG.md

scripts/generalization/
    export_robust04.py
    run_robust04.py
    analyze_robust04_failures.py
    robust_prf_experiments.py
    benchmark_robust04.py

runs/generalization/robust04/
```

Do not include licensed Robust04 documents in the assignment submission ZIP.

Ensure research artifacts remain `export-ignore` if appropriate.

---

# 49. ROBUST_PRF_GENERALIZATION_LOG.md required structure

## A. Robust04 access + conversion

Record:

```text
dataset id
doc count
query count
qrel count
query formulation
corpus hash/fingerprint
conversion policy
```

## B. Frozen reproduction

Overall + fold table.

## C. Failure mechanism

Worst topics + diagnostics.

## D. G1 safety arm

Cross-dataset + systems result.

## E. G2 anchored feedback

Results + evidence.

## F. G3 contrastive hard negatives

Results + evidence.

## G. G4/G5 depth stability

Results + evidence.

## H. Optional adaptive safety

Only if justified.

## I. Systems scaling

Robust04:

```text
index bytes
build time
peak RSS
load time
query mean/median/p95
vocab size
postings count
```

## J. Final cross-domain table

TREC + Robust04 + existing six-dataset audit.

## K. Production decision

Choose:

```text
KEEP current two-arm fusion
SHIP BM25 safety arm only
SHIP robustified PRF + safety arm
```

with evidence.

---

# 50. First concrete Codex actions

Execute in this order.

### Step 1

Inspect current branch and confirm:

```text
generalization-baseline tag
current production fusion
existing generalization scripts
existing w=0.1 safety-arm results
```

### Step 2

Check whether permitted Robust04 TREC disks are available to `ir_datasets`.

Prefer:

```text
disks45/nocr/trec-robust-2004
```

### Step 3

Export **all 528,155 docs** into the assignment corpus format, or teach the research harness to stream the `ir_datasets` corpus into `build_index` format without duplicating data unnecessarily.

### Step 4

Generate title-only queries and matching qrels.

### Step 5

Build the current unchanged engine on all 528k documents.

Measure peak RSS.

### Step 6

Run:

```text
BM25
PRF2
corrected RM3
current fusion
safety w=0.1
```

on the full topic set.

### Step 7

Produce five-fold and per-topic results.

### Step 8

Do not change PRF until the degradation/hypothesis report is written.

### Step 9

If feedback degradation is reproduced, implement **G2 anchored feedback-document weighting** first.

Why G2 first after the safety arm:

```text
tiny implementation
no new index data
minimal latency
directly attacks contaminated feedback docs
```

### Step 10

Proceed to hard-negative contrast and depth stability only after G2 is evaluated.

---

# 51. Final directive

The objective is not:

> Beat Robust04.

The objective is:

> **Remove the failure mode that causes a TREC-COVID-tuned PRF stack to become worse than BM25 on harder / lower-feedback-quality workloads.**

The final system should continue to exploit feedback aggressively when it is genuinely useful, while retaining enough original-query evidence that a coherent but wrong pseudo-relevant cluster cannot catastrophically steer the ranking.

The ideal result is:

```text
TREC-COVID:
    still ~0.750 nDCG@10

Robust04 / SciFact / FiQA:
    much closer to BM25 or better

Systems:
    ~same persisted bytes
    ~same query latency
    ~same build time
    <8 GB peak RSS
```

If that can be achieved with:

```text
a small BM25 safety arm
+
one or two robust PRF estimators
```

prefer that over a complex learned gate.

A robust sparse engine should not need to know which dataset it is searching.
