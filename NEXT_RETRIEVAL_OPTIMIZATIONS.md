# Next Retrieval Optimizations

## 1. Tune preprocessing, if you have not already frozen it

Your analyzer currently has two switches:

```text
remove_stopwords
stem
```

and it applies exactly the same analysis to documents and queries.

Before inventing a custom scorer, compare:

```text
no stem, keep stopwords
stem,    keep stopwords
no stem, remove stopwords
stem,    remove stopwords
```

If your `k1, b` tuning already crossed these four analyzer configurations, then this step is done.

---

## 2. Query-term coverage / coordination bonus

This is the **first custom ranking signal to implement**.

BM25 currently just adds contributions:

```cpp
scratch[doc] += query_tf * contribution;
```

It does not explicitly care whether a document matches:

```text
1 of 4 query terms
```

or:

```text
4 of 4 query terms
```

except indirectly through the summed score.

That can cause a document with one very rare term to beat a document covering almost the entire query.

### Example

Query:

```text
effects of climate change agriculture
```

D1:

```text
matches climate, change, agriculture
```

D2:

```text
matches one ultra-rare term very strongly
```

Sometimes BM25 over-rewards D2.

Maintain another array:

```cpp
matched_terms[doc]
```

and increment it once per unique query term whose postings contain the document.

Then try an additive coordination bonus:

$$
S(d,q)=BM25(d,q)+\lambda\frac{\text{matched query terms}}{\text{number of query terms}}
$$

It may be better to normalize the bonus relative to the BM25 score scale.

You can also test a multiplicative version:

$$
S(d,q)=BM25(d,q)\left(1+\lambda\frac{m}{|Q|}\right)
$$

where:

- $m$ = number of distinct query terms matched by document $d$
- $|Q|$ = number of distinct analyzed query terms

### Why this is the first custom feature to try

- no new index
- tiny code change
- almost no latency penalty
- easy to interpret
- directly connected to Boolean coordination
- only one new parameter: `lambda`

A reasonable first sweep is:

```text
lambda = 0
         0.05
         0.10
         0.20
         0.30
```

Use the same cross-validation methodology used for BM25 tuning.

---

## 3. BM25 + VSM fusion

You already have a complete cosine TF-IDF scorer.

Its term weighting is:

$$
w(t,x)=(1+\log tf(t,x))\log\frac{N}{df(t)}
$$

and documents are ranked using cosine similarity.

So a second ranking signal is already available in the engine.

Do **not** combine raw scores directly:

```text
BM25 score = 17.4
cosine     = 0.31
```

because their numerical scales are unrelated.

Instead, normalize scores per query.

For example:

$$
B'_d=\frac{B_d}{\max_j B_j}
$$

$$
V'_d=\frac{V_d}{\max_j V_j}
$$

and then combine them:

$$
S_d=\alpha B'_d+(1-\alpha)V'_d
$$

Try:

```text
alpha = 0.6
        0.7
        0.8
        0.9
        1.0
```

If fusion helps, BM25 will probably remain the dominant signal.

### Alternative: Reciprocal Rank Fusion

A safer alternative is rank-based fusion:

$$
RRF(d)=\frac{1}{C+r_{BM25}(d)}+\lambda\frac{1}{C+r_{VSM}(d)}
$$

where:

- $r_{BM25}(d)$ = BM25 rank of document $d$
- $r_{VSM}(d)$ = VSM rank of document $d$
- $C$ is a stabilizing constant

This avoids problems caused by incompatible score scales.

Because BM25 and VSM are both lexical TF/IDF-style models, their errors are likely to be correlated, so do not expect a huge gain automatically.

---

## 4. BM25 variants: BM25+ and BM25L

This is the next **cheap scoring-only experiment**.

Your current standard BM25 denominator is:

$$
tf+k_1\left(1-b+b\frac{dl}{avgdl}\right)
$$

BM25+ and BM25L modify the treatment of term frequency and document-length normalization, especially for long documents.

They are worth testing because they require:

```text
NO positional index
NO additional corpus representation
NO major architecture changes
```

They are essentially alternative scoring formulas over the statistics already stored in the index.

Implement them in a separate file such as:

```text
custom_scorer.cpp
```

while leaving:

```text
bm25.cpp
```

as the exact required vanilla BM25 implementation.

Use only a small sweep for any additional parameter such as `delta`; avoid creating another huge hyperparameter grid.

---

## 5. Proximity bonus — first major index-enrichment feature

This is the first optimization here that introduces **new information** rather than simply reweighting the same `tf`, `df`, and document-length statistics.

The current posting structure is:

```cpp
struct Posting {
    uint32_t doc;
    uint32_t tf;
};
```

This tells the scorer:

- which document contains the term
- how many times the term occurs

It does **not** tell the scorer where the term occurs.

That means these two documents may look very similar to BM25:

```text
D1:
"climate change causes crop failure"

D2:
"climate ... 400 words ... change ... 200 words ... crop ... failure"
```

even though D1 is intuitively a much tighter lexical match.

### Add positional information

A positional posting conceptually looks like:

```text
term
  -> document
      -> tf
      -> positions
```

For example:

```text
climate ->
    D7:  [4, 93]
    D18: [12]
```

For a query such as:

```text
climate change
```

the scorer can distinguish:

```text
climate at position 20
change  at position 21
```

from:

```text
climate at position 20
change  at position 700
```

### Possible proximity signal

A smooth version is:

\[
prox(d,q)=\frac{1}{1+\text{minimum query-term span}}
\]

and then:

\[
S(d,q)=BM25(d,q)+\lambda\cdot prox(d,q)
\]

A simpler implementation can use discrete bonuses:

```text
exact adjacent phrase     -> larger bonus
distance <= 3             -> medium bonus
distance <= 8             -> small bonus
otherwise                 -> no bonus
```

### Why this is more interesting than another BM25 variant

Coverage, VSM fusion, BM25+, and BM25L all mostly reuse the same bag-of-words evidence:

```text
tf
df
document length
query-term overlap
```

Proximity adds:

```text
term location
```

which is genuinely new evidence.

### Cost

A positional index can significantly increase index size because positions must be persisted.

Therefore, measure:

- nDCG@10 gain
- MAP@10 gain
- index-size increase
- query-latency increase

Only keep the feature if the retrieval gain is worth the systems cost.

---

## 6. Bigram overlap bonus — alternative to full positions

Instead of storing every term position, another option is to index lexical bigrams.

For:

```text
machine learning models
```

generate:

```text
machine_learning
learning_models
```

and treat them as extra index terms.

Then an exact adjacent query bigram can receive an additional score contribution.

### Advantages

- conceptually simple
- directly captures exact local phrase evidence
- easier scoring than arbitrary positional spans

### Disadvantages

- vocabulary becomes much larger
- additional postings increase index size
- only captures exact adjacency
- less flexible than a positional index

Do **not** immediately build both a positional index and a bigram index.

Treat them as competing ways of adding local-order information and test one first.

A positional index is generally more flexible because it can support:

- exact phrase matches
- near matches
- minimum spans
- arbitrary distance thresholds

---

## 7. Short-query special handling

Queries with different lengths behave differently.

For a one-term query:

```text
inflation
```

- coverage bonus has no useful effect
- proximity has no useful effect
- BM25 term statistics dominate

For a short multi-term query:

```text
renewable energy storage
```

- full term coverage can matter
- phrase/proximity evidence can matter strongly

For a long query:

```text
effects of renewable energy storage systems on electricity grid stability
```

requiring or strongly rewarding every term may become too aggressive.

A future custom scorer can therefore use very simple query-length-aware behavior:

```text
1 analyzed term:
    plain BM25

2-4 analyzed terms:
    BM25
    + stronger coverage/proximity evidence

longer query:
    BM25
    + weaker coordination bonus
```

### Important warning

There are only a small number of labeled topics.

Do **not** create a large set of separately tuned parameters for many query-length buckets.

That would create a major overfitting risk.

Keep any query-length logic:

- simple
- interpretable
- low-parameter

---

## 8. Error analysis before adding more features

Before adding pseudo-relevance feedback or another complex model, inspect the queries where tuned BM25 performs badly.

For roughly the worst 5-10 development queries, record:

```text
raw query
analyzed query
query-term df / IDF
top-10 retrieved documents
relevance judgments
number of distinct query terms matched
document lengths
per-term BM25 contributions
proximity evidence, if positions are available
```

Then classify the failure.

Typical categories:

### A. Rare-term domination

A non-relevant document matches one very rare term and outranks a document that covers most of the query.

Possible response:

```text
coverage / coordination
```

### B. Query terms are present but far apart

Possible response:

```text
proximity / phrase evidence
```

### C. Vocabulary mismatch

Example:

```text
query:
heart attack treatment

relevant document:
therapy following myocardial infarction
```

Possible response:

```text
query expansion / pseudo-relevance feedback
```

### D. Bad stemming conflation

Possible response:

```text
analyzer/preprocessing change
```

### E. Long-document normalization issue

Possible response:

```text
BM25 length-normalization variant
```

### Principle

Do not add the next feature because it sounds sophisticated.

Add it because the error analysis shows a concrete failure mode that feature can address.

---

## 9. Pseudo-relevance feedback / query expansion — late-stage quality experiment

Pseudo-relevance feedback (PRF) tries to address vocabulary mismatch.

The basic workflow is:

```text
original query
      |
      v
initial BM25 retrieval
      |
      v
inspect top-ranked documents
      |
      v
extract informative terms
      |
      v
expanded query
      |
      v
second retrieval
```

For example:

```text
original query:
heart attack treatment
```

The first-pass results may surface terms such as:

```text
myocardial
infarction
therapy
cardiac
```

A second retrieval can then use some of those terms as additional evidence.

### Why PRF is genuinely different

The earlier optimizations mostly reweight lexical evidence already present in the query.

PRF can add **new query vocabulary**.

That means it can potentially retrieve relevant documents that had weak direct lexical overlap with the original query.

### Why PRF is late-stage

The current index is optimized for:

```text
term -> documents
```

PRF often also needs convenient access to:

```text
document -> terms
```

because it must inspect which terms occur in top-ranked documents.

The current engine intentionally does not persist raw document text.

Therefore PRF may require:

- a compact forward index, or
- another document-to-term representation

This increases implementation complexity and index size.

### Main risk: topic drift

If the initial top-ranked documents are wrong, expansion terms can move the query further away from its true topic.

Use PRF only if:

- error analysis shows vocabulary mismatch is common
- cross-validation shows a robust gain

---

# Systems optimizations

The following ideas primarily improve:

- index size
- memory usage
- load time
- query latency

They should generally come **after retrieval effectiveness is stable**.

---

## 10. Delta-encoded document IDs + Variable Byte / varint compression

The current posting format is fixed width:

```text
doc_id: 4 bytes
tf:     4 bytes
----------------
8 bytes per posting
```

Document IDs inside each postings list are sorted.

Instead of storing:

```text
100
103
109
110
```

store d-gaps:

```text
100
3
6
1
```

The later values are often small.

Then encode those integers using a variable-byte / varint representation.

Small integers require fewer bytes than a fixed 32-bit integer.

### Why this is the first index-size optimization to try

- postings usually dominate index size
- d-gaps are naturally small
- implementation is relatively straightforward
- the change is lossless
- less memory/disk traffic can sometimes also improve speed

Measure:

```text
total postings.bin size
bytes per posting
load/decode time
query latency
```

before and after compression.

---

## 11. Consider `float` instead of `double` for large scoring arrays

Current query-time structures use values such as:

```cpp
std::vector<double> score_scratch_;
std::vector<double> doc_norms_;
```

A `double` usually uses 8 bytes.

A `float` usually uses 4 bytes.

For a large document collection, converting large dense arrays to `float` can reduce:

- memory footprint
- cache pressure

Retrieval ranking normally does not need full double-precision arithmetic.

### Do not change blindly

Run a correctness check first:

- compare top-k rankings
- verify ties/order are not affected meaningfully
- measure latency and memory

This is a lower-priority optimization than postings compression.

---

## 12. Benchmark a size-k heap against `std::partial_sort`

The current scorers collect touched documents and then use:

```cpp
std::partial_sort(...)
```

to obtain the top `k`.

This is already a reasonable implementation.

When:

```text
number of candidates >> k
```

and especially when:

```text
k = 10
```

a size-`k` min-heap can be competitive.

Conceptually:

```text
for each scored candidate:
    if heap has fewer than k elements:
        push candidate
    else if candidate beats heap minimum:
        replace heap minimum
```

The complexity is approximately:

\[
O(n\log k)
\]

### Recommendation

Benchmark:

```text
partial_sort
vs.
size-k heap
```

on real query workloads.

Keep whichever is measurably faster.

Do not assume the theoretically nicer option wins in practice.

---

## 13. Memory-mapped / lazy postings access

The current loader reads the complete postings file into an in-memory vector.

A possible later design is:

```text
postings.bin
    |
    v
memory mapping
    |
    v
OS page cache brings in regions as needed
```

Benefits can include:

- lower explicit load-time copying
- potentially lower resident memory
- only frequently accessed postings pages need to remain resident

### When this is useful

Consider it if:

- the index becomes large relative to the memory limit
- load time is significant
- query workloads touch only a small portion of postings

If the entire index already fits comfortably in memory, `mmap` may provide little practical benefit.

Measure before committing to the complexity.

---

## 14. WAND / Block-Max WAND for ranked-retrieval pruning

The current BM25 scorer conceptually does:

```text
for each query term:
    visit every posting
    compute contribution
```

This is exact and simple, but it may score many documents that have no chance of entering the final top `k`.

WAND-style algorithms use score upper bounds to skip work.

The principle is:

> If the maximum possible remaining score for a candidate cannot beat the current top-k threshold, do not fully score it.

Block-Max WAND extends this idea with score upper bounds for blocks of postings.

### Potential benefit

For large postings lists and small `k`, these methods can dramatically reduce the number of candidate documents fully scored.

### Cost

They require substantially more engineering:

- term score upper bounds
- posting traversal coordination
- block metadata for Block-Max WAND
- more complicated correctness testing

### Recommendation

Only implement WAND / Block-Max WAND if profiling shows:

```text
BM25 query latency is dominated by visiting too many postings
```

Do not implement it merely because it appeared in the lectures.

---

# Recommended order after tuned BM25

The full sequence is:

```text
1. preprocessing selection
2. coverage / coordination bonus
3. BM25 + VSM fusion
4. BM25+ / BM25L

   -> ablation + paired topic-level analysis

5. positional / proximity scoring
6. bigram scoring as an alternative
7. simple short-query handling
8. systematic error analysis
9. pseudo-relevance feedback, only if justified

   -> freeze retrieval quality

10. delta + varint postings compression
11. float-vs-double benchmark
12. heap-vs-partial_sort benchmark
13. mmap if memory/load measurements justify it
14. WAND / Block-Max WAND only if scoring latency is the real bottleneck
```

The key distinction is:

```text
1-4:
mostly reweight existing bag-of-words evidence

5-9:
introduce new retrieval evidence / behavior

10-14:
improve systems efficiency without intentionally changing relevance
```

Given the weak ablation gains from ideas 2-4, the most interesting next quality step is now **idea 5: positional/proximity evidence**, followed by error analysis to decide whether idea 9 (PRF/query expansion) is worth the additional complexity.

---
---

# Experiment Log — what actually happened

> This section is the historical record: the exact path taken, in order,
> with the real numbers, the dead ends, and why each decision was made.
> Everything above this line is the *plan* as it stood before execution;
> everything below is what we actually did and found. **Going forward,
> every idea that gets implemented gets a dated entry here** — this is
> the single place to look to understand how the assignment progressed,
> not scattered chat history.
>
> Baseline all deltas below are measured against: analyzer=stopwords+stem,
> BM25 k1=2.4, b=0.6 (chosen by `scripts/tune_bm25.py`'s nested 5-fold CV
> over all four analyzer configs crossed with a k1/b grid — see that
> script and `runs/tuning_results.json`). Full-dev-set nDCG@10 at this
> baseline: **0.6685** (MAP@10 0.0169, MRR 0.8690, P@10 0.7380), vs. 0.5607
> for the untuned k1=1.2/b=0.75/no-stem/no-stopwords starting point.
> Corpus throughout: `beir/trec-covid` via `scripts/download_full_corpus.py`
> (171,332 docs, 50 dev topics/qrels — the only labeled data we have; the
> real held-out topics are never released to us).
>
> Methodology used for every ablation below: build the index/scorer once,
> cache per-topic nDCG@10 for every candidate config, then **nested 5-fold
> CV** (fixed seed=42, same fold split reused across every script for
> comparability) — for each of 5 outer folds, select the best config using
> only the other 4 folds (40 topics), score that selection on the held-out
> fold (10 topics never used to pick it), repeat. A real effect should
> show up as a *positive delta on held-out topics*, not just a better
> number on all 50 topics (which any large-enough grid can find by chance).

## Ideas 2-4: query-term coverage, BM25+/VSM fusion, BM25+/BM25L — REJECTED

Implemented all four as C++ scorers (`submission/cpp/custom_scorer.cpp`),
swept via `scripts/tune_custom_scorer.py`, results in
`runs/custom_scorer_ablation.json`. All measured against the same 50
topics, same folds, same tuned-BM25 base.

| Family | Best config | Full-dev nDCG@10 | Δ vs baseline | CV fold-to-fold std |
|---|---|---|---|---|
| baseline BM25 | k1=2.4, b=0.6 | 0.6685 | — | — |
| coverage (multiplicative) | λ=0.2 | 0.6741 | +0.0056 | 0.061 |
| coverage (additive) | λ=0.1 | 0.6727 | +0.0042 | 0.059 |
| BM25+ | δ=0 (i.e. off) | 0.6685 | +0.0000 | 0.067 |
| BM25L | δ=0 | 0.6685 | +0.0000 | 0.067 |
| fusion (linear, max-norm) | α=0.9 | 0.6761 | +0.0076 | 0.062 |
| fusion (RRF) | λ_vsm=0.25 | 0.6729 | +0.0043 | 0.071 |

**Verdict: reject all four.** Every delta is 8-15x smaller than the
fold-to-fold noise floor. BM25+/BM25L's optimal δ landing on "off" both
times says plain BM25's length normalization isn't the problem on this
corpus. This matched the prediction going in (BM25 and VSM are
correlated lexical signals, so fusion wasn't expected to move much).
`submission/retrieve.py` was left on plain tuned BM25 at this point.

## Ideas 5-6: positional proximity, bigram overlap — REJECTED

Idea 5 (proximity) needed real new index content — positions, not just a
scoring reweight — so it was built properly: `capture_positions`/
`with_positions` flags on `build()`/`save()` (opt-in, off by default, so
the shipped path pays nothing), a lazily-computed pairwise minimum-span
proximity signal in `custom_scorer.cpp`. Measured via
`scripts/tune_proximity.py`, `runs/proximity_ablation.json`, including
the systems cost the plan called for (idea 5's own "measure nDCG gain,
index-size increase, latency increase" instruction):

| | Cost/benefit |
|---|---|
| Best config | discrete mode, λ=16.0 |
| nDCG@10 gain | +0.0028 (0.4% relative) — within noise |
| CV stability | **unstable**: 4/5 folds picked discrete/λ=16, 1/5 picked λ=0 (i.e. picked "no proximity effect" as best) |
| Index size | **+175MB (+168%)** — 104MB → 279MB |
| Query latency | **73x slower** — 1.2ms → 89.5ms |

**Verdict: reject.** Negligible, unstable quality signal for a severe
systems cost. Idea 6 (bigram overlap) was skipped without implementing
it — bigrams can only capture exact adjacency, a strict subset of what
positional proximity captures, and the more flexible signal already
failed to help, so a weaker version of it was judged very unlikely to
fare differently. **Caveat worth remembering:** every top-10 document in
the error analysis below had `span=1` — TREC-COVID documents are short
title+abstract text, so term positions barely vary. This rejection is
evidence *for this corpus*; a long-document corpus (the assignment
leaves open that the real held-out set could be Robust04-style newswire)
might show a real proximity effect. Not reversing the call, just noting
the boundary of what was actually tested.

## Idea 8: error analysis — done before trying anything more

`scripts/error_analysis.py` inspects the worst-performing dev topics
under tuned BM25: raw + analyzed query, per-term df/idf, top-10 with
relevance/coverage/matched-term breakdown, and judged-relevant documents
that did NOT make the top-10 (flagging when they share zero analyzed
terms with the query at all). Findings, worst 8 topics (nDCG@10 range
0.09-0.34):

1. **Rare-term domination (category A) — real but double-edged.**
   qid=2 ("coronavirus...weather") and qid=31 ("coronavirus...flu"): a
   newspaper weather-commentary article and generic flu-vaccination
   papers outranked genuinely relevant coronavirus-vs-weather/flu papers,
   purely because `weather` (idf=6.3, df=312/171K) and `flu`/`season`
   (idf≈5/4.2) are so rare that matching them alone, with zero mention of
   coronavirus, produces a huge score. This is exactly what the coverage
   bonus (idea 2) targets — which explains its near-zero *aggregate*
   effect above: it evidently helps queries like these while being
   neutral-to-slightly-negative elsewhere, netting out close to zero.
2. **Vocabulary mismatch — the dominant, systemic pattern.** This corpus
   refers to the same virus as `COVID-19`, `SARS-CoV-2`, `coronavirus`,
   `2019-nCoV`, and `novel coronavirus`; the tokenizer splits these into
   completely disjoint token sets (`covid`+`19` vs. `sar`+`cov2` vs.
   `coronaviru`). qid=1's missed relevant docs include three with **zero**
   overlapping analyzed terms despite being about the same topic. Showed
   up in nearly every one of the 8 worst queries.
3. **Genuinely hard, broad queries** (qid=3, 34, 49) with hundreds of
   topically-similar candidates where fine-grained relevance (rel=1 vs 2)
   isn't really recoverable from bag-of-words. Our 0.6685 baseline is
   already in line with published BM25 baselines on this exact BEIR/
   trec-covid dataset (~0.65-0.69), suggesting we're close to the lexical
   ceiling on these specific topics.

Finding #2 is what justified idea 9 (PRF) next — the doc's own bar
("error analysis shows vocabulary mismatch is common") was met with
concrete evidence, not assumed. Explicitly rejected as a response:
hand-listing `covid19=sarscov2=coronavirus` as synonyms — that hardcodes
to this specific corpus's vocabulary, which Section 3 of the assignment
explicitly leaves open might not even be the real held-out corpus.

## Idea 9: pseudo-relevance feedback — ACCEPTED, now the shipped default

### Architecture: a lazily-built forward index

PRF needs "what terms does this specific feedback document contain" —
the inverted index (term → docs) can't answer that without scanning the
whole vocabulary. Rather than persist a forward index to disk (index-size
cost for a feature that might not even help), `InvertedIndex::
ensure_forward_index()` builds it **once, in memory, on first use**
(`submission/cpp/index.{h,cpp}`) — same pattern as VSM's document norms.
Cost: ~440ms one-time (build from the already-loaded postings), ~1KB/doc
after. See "eager build" fix below for where this cost ended up landing.

### First implementation had two real bugs, found by hand-inspection before trusting any sweep

Manually tested on two of the vocabulary-mismatch queries from the error
analysis (qid=1 "origin of COVID-19", qid=31) before running any grid —
and PRF made both *worse* (qid=1: 0.30 → 0.17; qid=31: unchanged).
Debugging why, by printing the actual expansion terms chosen:

1. **Near-duplicate documents in this corpus inflating incidental terms.**
   qid=1's feedback set included two near-identical "Tracking the origin
   of early COVID-19 cases in **Canada**" entries (different doc_ids,
   nearly identical text) and two near-identical "Could **India** be the
   origin..." entries. Raw term-frequency-based candidate scoring let
   `canada` and `india` — incidental to one specific paper's title, not
   general "origin of COVID" vocabulary — outscore genuinely useful terms.
   **Fix:** score candidates by *distinct feedback-doc count* containing
   the term, not summed raw frequency, so a term must recur across the
   feedback set rather than being repeated within 1-2 documents.
2. **Ultra-rare terms dominating via inflated IDF even under the fix
   above.** With the fix, `treemap`/`voronoi` (corpus-wide df=2 and 4,
   idf>11 — far above the typical ~6-7 ceiling) still won, because they
   happened to appear in exactly 2 of 10 feedback docs (weak evidence)
   but their IDF was so extreme it didn't matter. **Fix:** require a
   term to appear in at least `max(2, 30% of feedback_docs)` distinct
   feedback documents before it's even considered a candidate.

Also filtered purely-numeric tokens (e.g. `118` from a page/reference
number) — never meaningful expansion evidence. All three fixes are in
`prf_score()`'s candidate-selection phase, `submission/cpp/custom_scorer.cpp`.

After these fixes, the same two hand-picked queries were still mixed
(qid=1 −0.08, qid=31 −0.08) but two others swung hard positive (qid=2
+0.48, qid=12 +0.03) — recognized as the expected PRF topic-drift
trade-off (helps when the feedback set is on-topic, hurts when it isn't),
and a decision point: stop hand-tuning on 4 anecdotal queries (real
overfitting risk) and let the full 50-topic nested-CV sweep decide.

### Grid search: hit the edge twice, extended twice

First full sweep: `feedback_docs∈{5,10,15,20}`, `expansion_terms∈{5,10,15,20}`,
`expansion_weight∈{0.25,0.5,0.75,1.0}` (64 configs).
Winner: `feedback_docs=20, expansion_terms=20, weight=0.25` — nDCG@10=0.6920
(+0.0235 vs baseline), **every dimension at a grid boundary** (same
red flag as k1 landing at 2.4 in the BM25 tuning, which turned out to be
a real peak — so this needed the same boundary check, not a fold call).

Manual 1D extensions: weight held at 0.25 while feedback/expansion swept
up to 100 kept improving (fb=exp=50 → nDCG@10=0.7190); feedback/expansion
held at 20 while weight swept down to 0.05 also kept improving
(weight=0.15 → nDCG@10=0.7085). Both directions still open — a joint 2D
sweep (`feedback_docs=expansion_terms∈{30,40,50,60,80,100}` ×
`weight∈{0.10,0.15,0.20,0.25}`) found a real peak around
**feedback_docs=exp=50, weight=0.20 → nDCG@10=0.7229**, latency ~6ms
(vs ~1ms plain BM25) — not a boundary artifact this time, values on
either side were lower.

Second full nested-CV sweep, grid re-centered on the real peak
(`feedback_docs∈{20,30,40,50,60}`, `expansion_terms∈{10,20,30,40,50}`,
`expansion_weight∈{0.10,...,0.30}`, 125 configs) —
`scripts/tune_prf.py`, `runs/prf_ablation.json`. Winner:
**feedback_docs=60, expansion_terms=20, weight=0.25 → nDCG@10=0.7314**
(+0.0629 / +9.4% vs baseline). 4 of 5 outer CV folds independently
selected this *exact* config; the 5th picked a very close neighbor
(fb=50, exp=20, weight=0.20).

### Significance check: paired per-fold comparison, not just CV std

The nested-CV script's own crude verdict ("delta > cv_std?") said "no
clear effect" (delta 0.0629 < raw held-out std 0.0718) — but that std
mixes in topic-difficulty variance shared between baseline and PRF (some
folds just have harder topics), which isn't the right yardstick for a
*paired* comparison. Recomputed properly: for each of the 5 folds,
baseline's mean nDCG@10 vs. PRF's mean nDCG@10 **on the identical
held-out topics**:

| Fold | Baseline | PRF | Paired Δ |
|---|---|---|---|
| 0 | 0.7110 | 0.7712 | +0.0603 |
| 1 | 0.7609 | 0.7964 | +0.0355 |
| 2 | 0.6448 | 0.6750 | +0.0302 |
| 3 | 0.5601 | 0.6614 | +0.1013 |
| 4 | 0.6658 | 0.7528 | +0.0870 |

**All 5 folds positive.** Mean paired Δ = +0.0629, std = 0.0279 —
paired t-stat ≈ 5 on 4 df (p≈0.007). Topic-level sign test: 29/50
improved, 17/50 hurt, 4 unchanged. This is qualitatively different from
every other ablation above (none had all-positive folds) and is the
actual basis for accepting PRF, not the full-dev-set number alone.

### Wired in, confirmed through the real graded harness path (not just the ablation script)

`submission/retrieve.py` now calls `custom_scorer.prf_score()` with
`k1=2.4, b=0.6, feedback_docs=60, expansion_terms=20, expansion_weight=0.25`.
Full `python -m harness.run_harness` run on `data/full/` (the actual
build→save→fresh-process-load→retrieve path, not the ablation script's
shortcuts):

| Metric | Tuned BM25 alone | + PRF (shipped) | Δ |
|---|---|---|---|
| nDCG@10 | 0.6685 | **0.7314** | +9.4% |
| MAP@10 | 0.0169 | 0.0181 | +7.1% |
| MRR | 0.8690 | **0.9525** | +9.6% |
| P@10 | 0.7380 | **0.8060** | +9.2% |
| Index size | 99.2MB | 99.2MB | +0MB |
| Mean query latency | ~1ms | 5.92ms* | still far from a bottleneck |

\* First harness run showed mean=13.39ms, **max=376ms** — the one-time
forward-index build (~440ms) was landing on whichever query happened to
call `prf_score()` first, and since `harness/run_harness.py` measures
*mean* query latency for the efficiency score, that one-time cost was
getting smeared across all 50 queries' average. Fix: added
`ensure_forward_index()` to the pybind11 bindings and call it explicitly
in `load_index()` (unscored) instead of leaving it lazy (scored). After
the fix: mean 5.92ms, max 8.32ms — uniform per-query cost, no more tail
latency, ranking numbers bit-identical (same math, different timing).

Toy set (sanity only, not tuned on): nDCG@10 0.8826 → 0.8841, MAP@10
0.8250 → 0.8583, still beats the local `rank_bm25` reference.

### Robustness pass (no retuning): worst regressions + independent re-partitions

Before trusting the result enough to freeze it, two checks with the
config held fixed at `feedback_docs=60, expansion_terms=20, weight=0.25`
(no further grid search against these):

**1. Worst 5 per-topic regressions, inspected with
`scripts/prf_regression_analysis.py`** — for each, the actual expansion
terms chosen, how many of the 60 feedback docs supported each term, and
the qrels-judged relevance of the feedback set itself:

| qid | query | BM25 nDCG@10 | PRF nDCG@10 | Δ | feedback set relevance |
|---|---|---|---|---|---|
| 35 | "new public datasets...COVID-19" | 0.8415 | 0.5447 | −0.297 | 31/60 relevant (52%) |
| 11 | "guidelines for triaging patients" | 0.7354 | 0.4796 | −0.256 | 27/60 (45%) |
| 48 | "benefits/risks of re-opening schools" | **1.0000** | 0.8176 | −0.182 | 40/60 (67%) |
| 50 | "mRNA vaccine for SARS-CoV-2" | 0.5882 | 0.4188 | −0.169 | 19/60 (32%) |
| 29 | "SARS-CoV-2 protein interactions, drug targets" | 0.8970 | 0.7580 | −0.139 | 48/60 (80%) |

Pattern: **4 of 5 worst regressions started from an already-strong BM25
score** (0.74-1.00) with a *well-supported* feedback set (45-80%
relevant) — not noisy/off-topic feedback. qid=48's BM25 was already
*perfect* (nDCG=1.0); there was no room for PRF to do anything but stay
flat or regress. qid=35/11's expansion terms (`learn, research, inform,
paper, data, model` / `resourc, pandem, care, medic, healthcar, emerg`)
are generic academic/clinical boilerplate rather than topically sharp —
these particular queries ("datasets", "guidelines") don't have a
distinctive specialized vocabulary the way e.g. "vaccine" or "protein
interaction" does, so the feedback set's shared vocabulary is mostly
noise even though the feedback *documents themselves* are genuinely
relevant. Only qid=50 shows the classic low-feedback-quality drift
pattern (32% relevant feedback set). **Conclusion: PRF's failure mode
here is a benign ceiling/dilution effect on already-easy queries, not
unpredictable topic drift** — reassuring, and it independently points at
the same fix a reviewer suggested unprompted: skip/weaken PRF when the
first pass already looks confident (see "not implemented" list below).

**2. Two additional fixed-config CV partitions** (seeds 123 and 7, same
50 topics, same fixed `feedback_docs=60, expansion_terms=20, weight=0.25`
— no retuning, just re-checking under different random fold splits):

| Seed | Per-fold paired Δ (PRF − BM25, same held-out topics) | Mean | All folds positive? |
|---|---|---|---|
| 42 (original) | +0.060, +0.036, +0.030, +0.101, +0.087 | +0.0629 | yes (5/5) |
| 123 | +0.084, +0.134, +0.048, +0.101, **−0.052** | +0.0629 | no (4/5) |
| 7 | +0.069, +0.095, +0.077, +0.033, +0.041 | +0.0629 | yes (5/5) |

The mean paired delta is **exactly +0.0629 for all three independent
partitions** — expected, since with a fixed config the population-level
average over all 50 topics can't depend on how they're grouped into
folds, but this is itself confirming evidence that nothing about the
original result was an artifact of the seed=42 grouping. Across all 3
seeds x 5 folds = 15 fold-level checks, only 1 was negative (seed 123's
fold 4, −0.052, smaller in magnitude than a typical positive fold's
+0.03 to +0.13) — consistent with the ceiling-effect explanation above
(a fold that happens to draw a disproportionate share of already-easy
queries), not a sign of instability.

### Leakage / sanity audit

Verified, not just assumed, given how large the gain is:
- `grep`'d all of `submission/` for `qrel`/`relevance`/`harness` —
  every hit is either the phrase "pseudo-relevance feedback" (the
  technique's name) or a comment describing the *grading* harness's
  calling convention; zero actual data access.
- Checked every `import`/`from` in `submission/*.py` — no module ever
  imports `harness`, `ir_datasets`, or anything qrels-related.
- Read `prf_score()`'s full body (`submission/cpp/custom_scorer.cpp`):
  its only inputs are the raw query string, numeric hyperparameters, and
  `InvertedIndex` methods (`analyze`, `document_frequency`,
  `postings_for`, `doc_length`, `avgdl`, `ensure_forward_index`,
  `forward_terms`, `term_for_id`) — all derived purely from corpus text
  during `build_index()`, which itself only ever reads `corpus_path`.
  There is no code path by which a qid, a relevance label, or a
  dev-topic-specific term list could reach the scorer — not "we chose
  not to," structurally absent.
- No hardcoded synonym/term list of any kind (e.g. no
  `covid19=sarscov2=coronavirus` mapping) — the expansion vocabulary is
  discovered fresh per-query from whatever the first-pass retrieval
  returns, so it isn't tied to this corpus's specific vocabulary either.
- `tests/test_interface_conformance.py` (unmodified, still passing)
  independently confirms `retrieve(query, k)`'s signature — the harness
  never passes anything but query text and k.

**Clean.** The gain is not an evaluation-leak or duplicate-handling
artifact.

### Decision: retrieval model frozen here

`feedback_docs=60, expansion_terms=20, expansion_weight=0.25` on top of
`k1=2.4, b=0.6, analyzer=stopwords+stem` is now **frozen** —
`submission/retrieve.py`'s permanent default. No further grid search
against these numbers: the first sweep already showed the grid-boundary
trap, the second found a real, broad peak (fb=exp≈50-60, weight≈0.20-0.25,
nDCG@10 0.72-0.73 across that whole region — not a knife-edge optimum),
and squeezing 0.7314 → 0.7330 with a third giant grid on 50 topics is
exactly where further search starts fitting noise, not signal. Per
instruction, next is **systems optimization** (below), not another round
of speculative ranking features — unless a future error analysis on a
different corpus/topic set turns up a new, concrete, evidenced failure
mode (the same bar idea 9 itself had to clear).

**Explicitly not implemented, and why:** query-adaptive PRF (weaken/skip
feedback when the first pass already looks confident, e.g. by score
concentration) — the regression analysis above independently found
exactly the failure mode this would fix, so it's a well-motivated idea,
not a speculative one. Deliberately deferred anyway: it adds a new
decision rule (another parameter, another overfitting surface) on top of
an already-frozen, working system, and the instruction was explicit that
this belongs in the "only if everything else is finished" bucket, to be
revisited after the systems-optimization pass below if time remains.

## Idea 10: delta + varint postings compression — DONE

`InvertedIndex::save()`/`load()` rewritten (`submission/cpp/index.{h,cpp}`,
format bumped to "v2", magic string changed so an old-format `index_dir`
is rejected with a clear error rather than silently misread). Postings
were fixed 8 bytes each (`u32 doc_id, u32 tf`); now, per term (df
postings, doc-id ascending since that's how they're built): each
posting is `varint(doc_id_gap_from_previous) + varint(tf)`. `terms.bin`
also dropped its explicit per-term `offset` field (8 bytes/term) --
`terms.bin` and `postings.bin` are now written/read in one combined pass,
term by term, so each term's offset into the in-memory postings array is
just the running count of postings decoded so far, not something that
needs to be stored. None of this touches the in-memory representation:
`postings_` is decoded back into ordinary fixed-width `Posting` entries
at load time, so `postings_for()`'s contract -- and therefore every
scorer (bm25.cpp, vsm.cpp, boolean.cpp, custom_scorer.cpp) -- is
completely unaware compression happened at all.

Verified lossless, not just assumed: full-corpus harness run before vs.
after produced **byte-identical `.trec` run files** (`diff` clean) and
identical aggregate metrics.

| | Before (v1, fixed-width) | After (v2, varint) |
|---|---|---|
| Index size | 104.0MB | **30.7MB (−69%)** |
| nDCG@10 / MAP@10 / MRR / P@10 | 0.7314 / 0.0181 / 0.9525 / 0.8060 | **identical** |
| Index load time | ~0.15-0.5s | ~0.8s (decode cost; load time isn't scored) |

This is now the permanent on-disk format.

## Idea 12: heap top-k vs `std::partial_sort` — benchmarked, kept `partial_sort`

Implemented a size-k min-heap alternative to `top_k_from_scored`'s
`std::partial_sort` and a temporary in-C++ benchmark
(`benchmark_topk_selection`, pure `std::chrono` timing so Python call
overhead doesn't contaminate a constant-factor comparison) that runs
real BM25 accumulation for actual dev queries against the real index to
get a realistic candidate-set size and score distribution, then times
both selection methods over identical copies of that data.

Result on the shipped PRF workload (`k1=2.4, b=0.6, k=10`, averaged over
all 50 dev topics x 200 iterations each): candidate sets average
**~83,400 touched documents per query**.

| Method | Time/call |
|---|---|
| `std::partial_sort` | **60.06 µs** |
| size-k heap (`std::priority_queue`) | 114.35 µs |

**`partial_sort` measured ~1.9x faster.** Before accepting this,
checked for an unfair implementation handicap: the first heap version
passed `decltype(&score_rank_before)` (a function *pointer*) as the
`priority_queue` comparator, which forces every comparison through an
indirect call the compiler can't inline; switched to a lambda type
(which the compiler generally can inline through
`push_heap`/`pop_heap`'s templated internals) and re-measured —
**no meaningful change** (114.35µs → still ~114µs). So the gap is real,
not an artifact: `std::priority_queue`'s API (a separate `pop()` then
`push()` on every replacement, plus its own wrapper bookkeeping) costs
more than libstdc++'s specifically-tuned `partial_sort`, even though
both are O(n log k). Exactly the "do not assume the theoretically nicer
option wins in practice" case the plan itself warned about.

**Decision: kept `std::partial_sort`.** The heap implementation and the
benchmark hook were removed from the shipped code afterward (not left
in unused) — this result is fully reproducible from this description if
anyone wants to redo it, so nothing was lost by not leaving dead code
behind.

## Ideas 11, 13, 14: float-vs-double, mmap, WAND — not attempted, per instruction

Explicitly deprioritized rather than tried-and-rejected:
- **Idea 11 (float score arrays):** lower priority than postings
  compression by the plan's own ordering, and the postings pass already
  delivered the bulk of the available index-size win.
- **Idea 13 (mmap):** the whole index loads in well under a second and
  comfortably fits in memory (measured peak build RSS ~328MB against an
  8GB budget, Section on the full-corpus run above) — no load-time or
  memory-pressure symptom that mmap would address.
- **Idea 14 (WAND / Block-Max WAND):** query latency is ~6ms, nowhere
  near a bottleneck, and WAND is substantially more invasive to retrofit
  onto a two-pass PRF pipeline (score upper bounds would need to account
  for the second, expanded-query pass too). Per instruction: don't risk
  a stable, working system chasing milliseconds that don't move the
  efficiency score.

## Submission-readiness pass (SUBMISSION_READINESS_FIX_PLAN.md)

With the ranking model frozen (analyzer=stopwords+stem, BM25 k1=2.4/
b=0.6, PRF feedback_docs=60/expansion_terms=20/weight=0.25, partial_sort,
delta+varint postings), a second pass made the system correct under
every required control flow and safe to package, without touching the
ranking model itself. Full detail lives in `SUBMISSION_READINESS_FIX_PLAN.md`
and the commit history from `ab20eca` onward; summary here:

- **Rebased onto the official starter's `8309d43` ("Support compiled
  extensions")** and moved the build definition to `submission/setup.py`
  (sources/extension name relative to `submission/`, matching the
  official CI/Dockerfile which both run `python setup.py build_ext
  --inplace` with `submission/` as the working directory) — the old
  root-level `setup.py` was removed to avoid two competing build
  definitions.
- **Fixed a real correctness bug**: VSM's document norms were only ever
  computed in `load()`, so a hidden test constructing an index via
  `build()` directly and scoring VSM without `save()`/`load()` would get
  a silently-wrong all-zero similarity for every document. Fixed with a
  lazy `ensure_doc_norms()` (same pattern already used for PRF's forward
  index), called from `doc_norm()` itself so it's correct regardless of
  which control-flow path reached it; `load()` still calls it eagerly
  (unscored load time) to avoid a latency spike on whichever query first
  uses VSM. Regression test: `tests/test_required_components.py::
  test_vsm_direct_build_matches_hand_computed_value` (fails on the old
  code, passes now).
- **Added `tests/test_required_components.py`** (20 tests): Boolean AND/
  OR, plain BM25, and the shipped PRF scorer tested independently of
  each other and of the harness, plus edge cases (empty query, all-OOV
  query, k<=0, k=1, k > matches, single-document corpus, a term in every
  document, stopwords+stemming enabled) across every scorer.
- **Added `tests/test_persistence_robustness.py`** (7 tests): a
  truncated/corrupt `index_dir` (short postings.bin, short meta.bin, bad
  magic, empty file, missing file) now raises `RuntimeError` cleanly
  instead of silently decoding garbage — `read_u8/u32/u64/f64/str` all
  check the stream after every read, and the postings decode loop
  verifies doc ids are strictly increasing within a term and in range.
  Also verified build-determinism: two independent builds of the same
  corpus produce byte-identical persisted files and byte-identical
  retrieval output, both on a small hand-built corpus and on the full
  171K-document corpus (sha256 of every persisted file matched).
- **Docker/CI pinned to Python 3.12.3** (was 3.11, which predates the
  assignment spec's stated grading machine, Ubuntu 24.04.3 LTS/Python
  3.12.3/GCC 13.3.0) in both `Dockerfile` and
  `.github/workflows/conformance.yml`.
- **Systems stress test** (Section 15): a synthetic ~514K-document corpus
  (the real 171K corpus duplicated 3x with distinct doc_ids -- not used
  for any ranking-quality decision, purely a memory/scaling check since
  the assignment leaves open that the real held-out corpus could be
  larger) built and queried cleanly: peak build RSS 684MB, peak load+
  query RSS 829MB (both against an 8GB budget), index size 90MB, mean
  query latency 16.2ms, max 23.4ms, all 50 queries returned well-formed
  10-result rankings. No memory or correctness concern at this scale.
- Confirmed after every fix above: full `pytest` suite green (44 tests:
  17 original + 20 required-components + 7 persistence-robustness), and
  the full-corpus harness run produces a **byte-identical `.trec` file**
  to the pre-fix baseline (nDCG@10 still exactly 0.7314) -- none of this
  pass touched the ranking model.

### Final packaging and clean-room test (Sections 18-19)

`git archive --format=zip --prefix=2023CS10076/ -o ../2023CS10076.zip HEAD`
from the committed tree, then, in a completely separate directory: fresh
extraction, a **brand-new** `python3.12 -m venv` (not the dev venv used
throughout this project), `pip install -r requirements.txt`, `cd
submission && python setup.py build_ext --inplace`, full test suite,
toy harness, and the full released-dataset harness (corpus copied in
from the existing download -- the download script itself didn't change,
so re-running it would only cost time, not add verification value).

**This caught a real, submission-blocking bug**: `python setup.py
build_ext --inplace` failed in the fresh venv with `ModuleNotFoundError:
No module named 'setuptools'`. `pybind11.setup_helpers` imports `from
setuptools import Extension`, falling back to the stdlib `distutils`
only if that fails -- and `distutils` was removed from the standard
library in Python 3.12. My own dev venv had `setuptools` installed
manually from early setup (`pip install --upgrade pip setuptools wheel`,
several sessions before any of this submission-readiness work started),
which silently masked that `requirements.txt` never declared it as a
dependency. Since the grading machine's environment is exactly Python
3.12.3, this would have failed there too. Fixed by adding
`setuptools>=68` to `requirements.txt`; re-verified in a second, fresh
venv before repackaging.

After the fix, redid the full archive + clean-room cycle end to end:

| Check | Result |
|---|---|
| No `.so` in fresh extraction | PASS |
| Fresh venv + `pip install -r requirements.txt` | PASS |
| `cd submission && python setup.py build_ext --inplace` | PASS |
| `pytest -q` (44 tests) | PASS |
| Toy harness | PASS (nDCG@10=0.8841, matches working-tree run) |
| Full released-dataset harness | PASS (nDCG@10=0.7314, MAP@10=0.0181, MRR=0.9525, P@10=0.8060 -- exact) |
| `.trec` output vs. the frozen working-tree reference | **byte-identical** |

This is the strongest available confirmation that the submission is
reproducible from nothing but the ZIP: a stranger's machine, not this
one, not this session's already-populated dev environment.
