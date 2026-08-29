# COL 7364/764 Assignment 1 — Codex Independent Audit + First-Place Endgame

> **Audience:** Codex working directly inside the current `phase2` branch of this repository.
>
> **Primary objective:** independently audit the quality experiments before accepting the claim that nDCG@10 = 0.7314 is the practical ceiling, then squeeze the persisted index below the full-size-score boundary with margin and improve the official efficiency modifier without changing retrieval quality.
>
> **Critical instruction:** **do not trust the conclusions in `PHASE2_EXPERIMENT_LOG.md` merely because they are documented.** Treat the log as evidence to reproduce, not as ground truth. Audit equations, code paths, feature scaling, candidate generation, evaluation methodology, and the exact hypothesis each experiment actually tested.

---

# 0. Current known state

The frozen Phase-2 baseline is:

```text
scorer              = tuned BM25 + heuristic PRF
BM25                 = k1 2.4, b 0.6
PRF                  = F=60 feedback docs, M=20 expansion terms, weight=0.25
full-dev nDCG@10     = 0.7314
full-dev MAP@10      = 0.0181
old index            = 32,226,981 bytes
old build            ~20 s
old mean query       ~6 ms
```

The current shipped `phase2` branch reportedly has:

```text
full-dev nDCG@10     = 0.7314
full-dev MAP@10      = 0.0181
persisted index      = 19,048,950 bytes
build                ~17.5–18.2 s depending on measurement run
mean query           ~4.2–4.7 ms depending on measurement run
```

The quality ranking is intentionally unchanged from the frozen baseline.

Current persistence improvements already implemented:

- 128-posting block format;
- bit-packed doc gaps;
- implicit `tf=1` representation;
- compact doc IDs;
- block-bit-packed doc lengths;
- lexicographically sorted + front-coded vocabulary;
- precomputed per-document fixed-BM25 `K_d` after load.

The current reported on-disk breakdown is approximately:

```text
postings.bin   16.49 MB
terms.bin       0.99 MB
docids.bin      1.37 MB
doclen.bin      0.20 MB
----------------------
total          19.05 MB
```

The 29-Aug leaderboard snapshot had a visible median index size of roughly 36,476,602 bytes. Full size marks therefore began at approximately:

```text
18,238,301 bytes
```

Current index:

```text
19,048,950 bytes
```

Therefore the immediate minimum target is:

```text
19,048,950 - 18,238,301 = 810,649 bytes
```

We want more than that. **Target <=17 MB, preferably <=16.5 MB**, so the system retains full-size-score headroom even if the class median falls after more submissions.

---

# 1. Assignment constraints — do not violate these

1. No existing search/indexing engine may implement the submission's indexing or scoring.
2. No pretrained language model, dense embedding model, external semantic reranker, or neural retriever.
3. C/C++ implementation is allowed and desirable.
4. Required vanilla Boolean/VSM/BM25 paths must remain independently correct.
5. `build_index()` and `load_index()` / `retrieve()` occur in different processes.
6. Evaluation machine: Ubuntu 24.04, Python 3.12.3, 4 CPU cores, 8 GB RAM.
7. Persisted index size is graded.
8. Index build time and mean query latency are graded.
9. Load time is not part of the stated efficiency metric; trading load work for smaller persistence or faster retrieval is acceptable.
10. All competition behavior must remain deterministic and explainable for oral defense.
11. Do not hard-code topic IDs, qrels, relevant document IDs, COVID-specific query answers, or per-query hand tuning.

---

# 2. Operating mode for this audit

Before changing algorithms, create a reproducible audit branch from the current `phase2` head.

Suggested name:

```text
codex-audit
```

Do not overwrite the shipped path until an experiment has passed all acceptance criteria.

For every experiment record:

```text
- git commit
- exact parameters
- full-dev nDCG@10
- full-dev MAP@10
- per-topic nDCG deltas
- repeated topic-CV result where applicable
- persisted bytes
- build seconds
- mean query milliseconds
- max query milliseconds
- ranking equality vs shipped baseline if expected invariant
- whether the implementation was independently unit-verified
- ship / reject decision
```

Use the existing experiment machinery where trustworthy, but audit it too.

---

# 3. First task: verify the evaluator before auditing retrieval

Do this before interpreting any retrieval experiment.

## 3.1 Verify nDCG@10 implementation

Construct tiny synthetic qrels/runs with manually calculable graded relevance and verify:

```text
DCG@10
IDCG@10
nDCG@10
```

Check relevance gain convention and logarithm convention against the harness.

## 3.2 Verify MAP@10 implementation

Confirm that AP is depth-limited by the returned top 10 but normalized by the true number of relevant documents in qrels, matching the assignment definition.

## 3.3 Verify candidate/run formatting

Ensure no scorer is accidentally evaluated with:

- fewer than 10 results when 10 candidates exist;
- duplicate document IDs;
- unstable ties;
- incorrect score sorting direction;
- candidate-pool truncation different from what the experiment claims.

## 3.4 Verify repeated CV

Confirm topic-level splits only. No qrel/doc leakage.

For parameterized methods, parameter selection must happen inside training folds, not once globally before CV.

---

# 4. Independent mathematical audit of the current scorers

The goal is not to produce more numbers. The goal is to establish whether each rejected method was actually implemented correctly.

For each scorer below:

1. write a 3–5 document toy collection;
2. compute every required statistic manually or in a tiny reference Python function;
3. call the C++ scorer;
4. compare per-document scores to tight tolerance;
5. only then trust full-corpus experiments.

Do **not** use an external IR engine in the submission. A small independent Python equation implementation used only as an audit oracle is fine.

---

# 5. Audit QLD before accepting its catastrophic result

Reported result:

```text
QLD reranker nDCG@10 ~0.5275
```

This is sufficiently far below BM25 that it deserves a correctness audit.

## 5.1 Intended Dirichlet query-likelihood equation

For each query term `t`:

```text
P(t|C) = CTF(t) / collection_token_count
score(d,q) = sum_t qtf(t) * log((tf(t,d) + mu*P(t|C)) / (dl(d)+mu))
```

Equivalent algebraic forms are allowed, but any dropped term must truly be document-independent.

## 5.2 Explicit correctness checks

Verify all of the following:

- `CTF`, not DF, is used in `P(t|C)`;
- collection token count is the sum of analyzed document lengths under the same analyzer;
- absent query terms still contribute their smoothed probability;
- repeated query terms use the intended `qtf` handling;
- query analysis is exactly consistent with indexed analysis;
- no accidental integer division;
- `log` is applied to a positive probability;
- document length is the analyzed token length, not raw character length;
- the candidate pool is large enough that QLD is being evaluated as a reranker, not silently starved of relevant docs;
- score sorting is descending;
- constants dropped for efficiency are genuinely query-only constants and not document-dependent.

## 5.3 Sanity experiments

Run:

```text
mu = 500, 1000, 1500, 2000, 3000
candidate depth = 100, 300, 1000
```

Compare:

- QLD-only ranking within the BM25 pool;
- normalized fusion with PRF using very small weights;
- per-topic correlation with PRF.

If the implementation is correct and still collapses, accept the negative result.

---

# 6. Audit DPH numerically

Reported result:

```text
DPH nDCG@10 ~0.6332
```

Do not assume this is wrong, but verify it independently.

Requirements:

- transcribe the exact published DPH formula into a tiny Python audit function;
- verify every statistic (`tf`, `dl`, `avgdl`, collection frequency/probability as required);
- compare C++ scores on the toy collection;
- inspect edge cases `tf=1`, very short documents, and very high-frequency terms;
- ensure the sign and logarithm base are consistent throughout.

Only after numerical equivalence is proven should the full-corpus DPH result be considered closed.

---

# 7. Reopen compound normalization: previous experiment did not fully test the intended hypothesis

The prior implementation reportedly produced:

```text
COVID-19 -> covid, 19, #covid19
COVID19   -> covid19
```

That does **not** canonicalize both surface forms to the same feature.

The intended experiment is canonical equivalence, not merely “add another token to hyphenated strings”.

## 7.1 Build a generic canonicalizer

For alphanumeric biomedical-style compounds, produce a canonical normalized form when there is strong structural evidence that variants are equivalent.

At minimum test:

```text
COVID-19       <-> COVID19
SARS-CoV-2     <-> SARSCOV2
ACE-2          <-> ACE2
```

Do not manually special-case these strings. Implement a generic rule.

One safe design:

1. detect punctuation-connected alphanumeric runs and emit a canonical joined token;
2. for already-joined alphanumeric tokens that contain both letters and digits, optionally emit the same internal canonical namespace token;
3. keep ordinary split tokens too unless an ablation proves otherwise;
4. do not Porter-stem the canonical joined token;
5. cap token length;
6. use an internal prefix not producible by ordinary raw text.

Example:

```text
COVID-19 -> covid, 19, #covid19
COVID19  -> covid19, #covid19
```

This is still generic and not query-specific.

## 7.2 Measure before building the full index

Count:

- how many corpus surface-form pairs actually collapse;
- how many dev query terms gain a canonical match;
- DF/CTF of canonical tokens;
- index-size increment.

If coverage is tiny, reject early.

## 7.3 Retune locally if canonicalization is genuinely active

Analyzer changes shift DF/IDF. If the canonicalizer changes a meaningful number of matches, rerun a **small** BM25/PRF neighborhood rather than evaluating only with parameters tuned on the old vocabulary.

---

# 8. Audit SDM/proximity implementation and score scale

Reported result:

```text
positive ordered/unordered proximity weights monotonically hurt
```

This may be genuine. Verify it before closing.

## 8.1 Intended dependency evidence

For analyzed query sequence `q1, q2, ..., qn`, compute distinct signals for:

```text
unigram retrieval score
ordered adjacent query-pair evidence
unordered small-window evidence
```

The experiment must reward adjacent query dependencies, not the closest arbitrary pair.

## 8.2 Critical audit: feature scale

Inspect the actual distributions over candidate documents:

```text
mean/std/min/max of base PRF score
mean/std/min/max of ordered score
mean/std/min/max of unordered score
```

If the SDM components are raw counts or otherwise on a radically different scale, the previous lambda sweep may be meaningless.

Test either:

- probabilistic/log-likelihood SDM components on comparable scales; or
- per-query normalization of each feature before combining.

A valid experiment should include lambda values small enough that the induced score perturbation is truly tiny.

## 8.3 Pair statistics

Do not treat every bigram equally. Rare exact query bigrams can be much more informative than common ones.

Test an IDF-like bigram weighting computed from the collection **only if it can be produced without a giant persisted positional structure**.

## 8.4 Acceptance

If a mathematically validated, normalized SDM still shows monotonic degradation from zero weight on both BM25 and PRF bases, close this direction.

Do not persist positions unless the signal wins in an in-memory experiment first.

---

# 9. Rebuild the LTR experiment to match the intended feature hypothesis

The previous coordinate-ascent result used only:

```text
{BM25 score, PRF score, QLD score, DPH score}
```

and learned `PRF=1`, everything else `0`.

That proves only that a linear blend of those four global scorer outputs does not beat PRF.

It does **not** test document-level lexical features.

## 9.1 Candidate pool

Use PRF top 100–300 plus any unique candidates from BM25/prf2 if needed.

## 9.2 Start with a small feature set

Maximum ~8–10 features initially:

```text
1. shipped PRF score
2. BM25 score
3. prf2 score
4. fraction of distinct original query terms matched
5. sum of IDF of matched original query terms
6. max IDF of matched original query terms
7. minimum IDF among matched original query terms
8. dl / avgdl
9. lead/early-query-term score if obtainable in-memory for experiment
10. validated SDM score if SDM passes audit
```

Do not include QLD/DPH initially unless their implementations pass audit and they add nontrivial per-topic diversity.

Normalize features per query.

## 9.3 Coordinate ascent is acceptable, but keep it low capacity

Use:

- repeated nested topic CV;
- coarse-to-fine weight search;
- clipped weights;
- few restarts;
- no query IDs as features;
- no per-topic hand tuning.

Report both full-fit and held-out behavior.

## 9.4 Pairwise / margin reranking experiment

The most plausible use case is not a wholesale score rewrite. It is flipping near-ties.

Test a conservative variant:

```text
if |PRF(d_i)-PRF(d_j)| is small,
allow document-level features to break the near-tie;
otherwise preserve PRF order.
```

This is lower-capacity and may generalize better on only 50 topics.

## 9.5 Acceptance

Ship only if repeated held-out topic performance is robustly positive. A full-dev-only gain is not enough.

---

# 10. Deep-dive `prf2 = 0.7411` instead of treating it as dead

This is the strongest known quality result above the shipped baseline:

```text
shipped PRF   0.7314
prf2          0.7411
```

The issue is instability, especially a catastrophic regression on one topic.

The right question is not “can we globally gate PRF from first-pass margin?”. The right question is:

> **Can we detect expansion drift from properties of the generated feedback model itself?**

## 10.1 Log feedback-model diagnostics per query

For shipped PRF and prf2 record:

```text
- number of expansion candidates before support filtering
- support histogram of selected terms
- selected-term IDF distribution
- fraction of selected terms appearing in original query
- feedback-doc rank distribution contributing to each selected term
- concentration / entropy of feedback-term weights
- overlap between top expansion terms from shipped PRF and prf2
- overlap of original query terms with top feedback documents
- fraction of feedback docs containing all / most original query terms
- Jaccard similarity among feedback-document term sets
- score margin between top feedback docs
```

## 10.2 Drift metrics

Where meaningful, compute:

```text
Jensen-Shannon divergence between original-query and expanded-term distributions
entropy of expansion model
support concentration
fraction of expansion mass on terms with very low query co-occurrence
```

Because original query and expansion vocabularies differ, define the distributions carefully; do not invent a meaningless KL over disjoint supports.

## 10.3 Compare helped vs hurt topics

Do not train on topic IDs.

Take per-topic delta:

```text
prf2 nDCG - shipped PRF nDCG
```

Compare feedback diagnostics between:

```text
strongly helped
neutral
strongly hurt
```

groups.

Look specifically at the catastrophic failure topic, but any resulting gate must be expressible as a generic statistic that also behaves sensibly on other topics.

## 10.4 Conservative hybrid

If one drift feature clearly separates catastrophic expansion failures, test:

```text
use prf2 only when drift <= threshold
otherwise shipped PRF
```

Threshold selection must occur inside training folds.

This is one of the few remaining quality directions with direct evidence of upside, so audit it seriously.

---

# 11. Do not spend more time on these unless an audit finds a bug

Likely closed:

- textbook RM3 parameter sweeps;
- Bo1;
- generic RRF of weaker whole-run scorers;
- generic final-result duplicate suppression;
- broad acronym expansion;
- MaxScore/WAND as a quality technique;
- BM25+ / BM25L / ordinary VSM fusion;
- giant global k1/b grids.

---

# 12. Persisted-index endgame: immediate goal is at least -810,649 bytes

Current index is ~19.049 MB. We want:

```text
minimum: <18.238 MB
preferred: <=17.0 MB
stretch: <=16.5 MB
```

Do **not** make ranking lossy merely to save bytes. Attack structured lossless compression first.

Before implementing anything, add a script that reports:

```text
bytes per persisted file
postings count
gap histogram
tf histogram
posting-list df histogram
bits/posting currently used
Shannon entropy / theoretical lower bound for the tf stream
block-width histogram
per-term codec cost estimates
```

The key is to discover where the 16.49 MB postings file is wasting bits.

---

# 13. Compression priority A — eliminate absolute first-doc overhead between blocks

The current v3 description says each 128-posting block stores roughly:

```text
varint(first_doc)
u8 gap_bits
u8 tf_bits
packed gaps
TF metadata
```

Audit whether `first_doc` is an **absolute internal doc ID** for every block.

If yes, replace it with a delta from the previous block's last doc ID:

```text
block0 first_doc = absolute/term-relative start
block_i first_doc_gap = first_doc_i - last_doc_(i-1)
```

This is exact and usually much smaller for long posting lists.

Measure total number of blocks and exact bytes saved before/after.

This may recover hundreds of KB with almost no algorithmic risk.

---

# 14. Compression priority B — cost-based variable block sizes

A fixed 128-posting block is not necessarily optimal for every term.

Tradeoff:

- smaller blocks: tighter bit width, more headers;
- larger blocks: fewer headers, but one outlier gap can inflate all encoded gaps.

Implement an **offline encoder cost model** at build time.

For each posting list, evaluate legal block sizes such as:

```text
64
128
256
```

and choose the cheapest exact representation.

A stronger version performs dynamic programming over the posting list with allowed block lengths, minimizing exact encoded bits including headers.

Do not store a large side structure: block length can be encoded compactly in a descriptor.

Benchmark both bytes and decode/load time.

---

# 15. Compression priority C — Patched Frame-of-Reference / PForDelta-style doc gaps

Current block bit packing uses the maximum gap width in each block. A single large gap can waste bits across 127 otherwise-small gaps.

Implement a from-scratch patched scheme:

For each block:

1. choose a base width `b` smaller than the maximum;
2. store low `b` bits of every gap;
3. store exception positions + high bits only for gaps that do not fit;
4. choose `b` by exact encoded-cost minimization.

Candidate widths can be selected from the observed sorted gap bit-widths rather than trying all 32.

A conceptual block:

```text
count
base_width
exception_count
packed_low_bits[count]
exception_position_deltas[]
exception_high_bits[]
```

Compare against the current max-width block **per block** and use whichever is smaller. This makes the codec hybrid and guarantees no size regression except a tiny selector cost.

This is probably the highest-upside postings optimization remaining.

---

# 16. Compression priority D — hybrid Elias–Fano for dense/high-DF posting lists

For a sorted monotone doc-ID list of length `n` drawn from universe `U=N_docs`, Elias–Fano can be extremely compact, particularly for high-DF terms.

Do **not** replace every posting list blindly.

At build time, compute exact estimated bytes for:

```text
current v3/PFor codec
Elias–Fano doc-ID encoding
```

for each term and choose the smaller representation.

Keep TFs in a separate compact side stream.

Persist one small codec tag per term/list.

This is especially worth testing on common terms where doc IDs are dense and gap coding may be suboptimal.

Requirements:

- implement from scratch;
- exact decode at load into the same in-memory postings representation;
- no query-quality change;
- measure total bytes, not just a cherry-picked list.

---

# 17. Compression priority E — optimize TF coding from actual entropy

Current format reportedly uses:

```text
1 bit/posting indicating tf>1
+ packed (tf-2) exceptions
```

with about 72.6% of postings having `tf=1`.

First compute the full TF histogram:

```text
tf=1
tf=2
tf=3
tf=4...
```

Then compare exact encoded cost for several schemes:

### Scheme 1 — current

```text
one-bit tf>1 mask + exception values
```

### Scheme 2 — tiny symbol code

If `tf=1/2/3` dominate, test a compact fixed/entropy-inspired code such as:

```text
0      -> tf=1
10     -> tf=2
110    -> tf=3
111... -> escape
```

Implement byte/block-friendly decoding rather than a bit-at-a-time branchy loop if it is shipped.

### Scheme 3 — per-block mode

Choose among:

```text
all tf=1
1-bit exceptional mask
2-bit capped tf + escapes
bitpacked raw tf
```

per block using exact byte cost.

The important easy win: **if a block contains no tf>1 values, encode that fact in the block descriptor and omit the entire 128-bit mask.**

Likewise, if a block has only a handful of exceptions, sparse exception positions may beat a full bitset.

---

# 18. Compression priority F — pack block headers more tightly

Current block metadata appears to include at least separate bytes for gap width and TF width.

Measure header bytes as a percentage of `postings.bin`.

Potential exact reductions:

- omit TF width in all-`tf=1` mode;
- pack common widths/modes into nibbles;
- encode block count only for the final block if term DF already determines all preceding full blocks;
- avoid redundant per-block counts for fixed-size blocks;
- store codec/mode bits in otherwise-unused descriptor bits;
- delta-code exception positions inside blocks.

Do not make decoding fragile for a 20 KB win. Implement only if the measured header budget is material.

---

# 19. Compression priority G — pack fixed-width external IDs using the observed alphabet

Current `docids.bin` is approximately 1.37 MB because all 171,332 IDs are 8 characters and the raw bytes are essentially stored directly.

This can likely save a few hundred KB losslessly.

## 19.1 Generic base-alphabet packing

Do not hard-code `cord_uid` syntax.

At build time:

1. detect that all IDs have a uniform length `L`;
2. collect the alphabet actually used across IDs;
3. if alphabet size `A` is small, encode each ID as a base-`A` integer;
4. choose width:

```text
W = ceil(log2(A^L))
```

5. bit-pack all IDs at exactly `W` bits each;
6. persist the tiny alphabet table + `L` + `W`.

For an approximately base-36 8-character identifier, the information-theoretic width is about 42 bits rather than 64 raw bits.

At 171k docs this could save roughly **0.4–0.5 MB**, depending on the actual alphabet.

Fallback to the existing representation if the detected format is not beneficial.

This is generic, reversible, and independent of TREC-COVID semantics.

---

# 20. Compression priority H — tighten vocabulary persistence

Current front-coded vocabulary is already ~0.99 MB, so this is secondary.

Measure:

- raw suffix bytes;
- prefix-length bytes;
- suffix-length bytes;
- DF bytes;
- block restart overhead.

Test only data-driven improvements:

1. front-code block size `8/16/32/64` and choose the minimum total size;
2. bit-pack or varint prefix/suffix lengths if fixed bytes are wasteful;
3. encode DF in the smallest measured scheme;
4. optionally alphabet-pack suffix bytes if the vocabulary character set is tiny enough to beat raw bytes after metadata.

Do not sacrifice load reliability for a negligible gain.

---

# 21. Compression priority I — block Frame-of-Reference doc lengths

Current doc lengths are already around 0.20 MB.

If still chasing the final ~100 KB, compare current raw block bit packing with:

```text
block_min + bitpack(dl - block_min)
```

This helps only if lengths within a block are clustered.

Use exact cost selection per block; otherwise retain the current codec.

---

# 22. Experimental high-upside compression — internal document reordering

Only attempt this after the safer codec work.

Internal doc IDs are an implementation detail. Reordering documents can reduce postings gaps if lexically similar documents become nearby.

Possible generic ordering keys:

- 64-bit lexical SimHash;
- small MinHash signature;
- hash of a few highest-IDF terms;
- coarse length bucket + lexical signature.

Then rebuild postings using the reordered internal IDs while preserving:

- exact external IDs;
- exact document statistics;
- deterministic output;
- **the original ranking tie-break semantics** using a separately stored original ordinal or external-doc-ID tie-break.

This can be a substantial postings compression technique, but it is higher risk because a hidden dependence on internal doc ID can alter ties or tests.

Acceptance bar:

```text
full-dev doc ranking byte-identical
all required tests pass
deterministic index bytes
meaningful size reduction (>~300 KB preferable)
```

If tie behavior cannot be made identical, reject.

---

# 23. Avoid whole-index gzip/lzma unless everything above fails

Generic whole-file compression may be interpreted as metric gaming and can increase build time.

Do not use it without explicit course-policy confidence.

Structured compression is preferable.

---

# 24. Query-latency endgame — audit the actual PRF hot path

The current mean query latency is already good, but efficiency is worth leaderboard points. Optimize only with measurement.

Most important: verify what `prf_score()` actually executes per query.

---

# 25. Latency priority A — CSR forward index

A previous note deferred CSR because the forward index was described as “load-time only”. Audit that statement.

If PRF scans terms from feedback documents at query time through something like:

```cpp
vector<vector<pair<term_id, tf>>> forward_index
```

then the forward index is absolutely part of the graded query path even if it is constructed during load.

Replace with contiguous CSR-style arrays:

```text
forward_offsets[N+1]
forward_term_ids[total_distinct_doc_terms]
forward_tfs[total_distinct_doc_terms]
```

Build these at load time from postings.

Benefits:

- fewer pointer dereferences;
- no per-document vector allocation in the query path;
- sequential scans over the 60 feedback docs;
- better cache locality;
- simpler prefetching.

This changes **zero persisted bytes** if reconstructed after load.

Benchmark PRF mean latency before/after over many repeated query batches.

---

# 26. Latency priority B — dense feedback scratch arrays + generation counters

If any feedback code still uses per-query hash maps for term support/TF/weight accumulation, replace them with reusable arrays indexed by term ID:

```text
support_count[vocab]
feedback_tf[vocab]
feedback_weight[vocab]
generation[vocab]
touched_term_ids[]
```

For each query:

- increment generation ID;
- initialize an entry lazily when first touched;
- reset only touched IDs if needed.

This avoids allocation and hashing inside PRF.

Use the narrowest safe integer types for counts.

---

# 27. Latency priority C — compact in-memory posting representation

Persisted compression already decodes at load. The in-memory representation may still waste cache.

Audit `sizeof(Posting)`.

If it is something like:

```cpp
struct Posting { uint32_t doc; uint32_t tf; }  // 8 bytes
```

but max TF fits safely in 16 bits, test either:

```text
SoA:
docids[] uint32_t
tfs[]    uint16_t
```

or another compact layout.

Do not truncate TF. Measure the actual corpus maximum and retain an escape path if needed.

Smaller posting arrays mean fewer cache misses in BM25 accumulation.

This is an in-memory optimization and need not affect persisted bytes.

---

# 28. Latency priority D — precompute every fixed BM25 term constant

For the competition scorer with frozen `k1=2.4,b=0.6`, precompute after load:

```text
K_d = k1 * (1 - b + b*dl/avgdl)
term_scale[t] = idf[t] * (k1 + 1)
```

Then hot contribution is essentially:

```text
term_scale[t] * tf / (tf + K_d[d])
```

Verify `term_scale` is not already precomputed.

Keep the generic required BM25 path untouched.

---

# 29. Latency priority E — eliminate string work from competition scoring

The competition scorer should:

1. analyze the query once;
2. map each query token to numeric term ID once;
3. never convert term IDs back to strings in BM25/PRF scoring;
4. return external doc IDs only at the final top-k boundary.

Audit for hidden string copies in:

- feedback term selection;
- candidate maps;
- sorting comparators;
- external ID lookup.

---

# 30. Latency priority F — top-k selection rebenchmark

The old code reportedly found `partial_sort` competitive. Rebenchmark after all memory-layout changes.

Compare on the exact current candidate counts:

```text
std::partial_sort
a fixed k=10 min-heap
std::nth_element + sort first 10
manual small top-10 buffer
```

Do not assume the old winner remains the winner after candidate counts and cache behavior changed.

Use many repetitions and report median/p95, not one run.

---

# 31. Latency priority G — avoid clearing whole-document scratch arrays

If BM25 uses a dense score array over all 171k docs, ensure it uses a touched-doc list or generation counters rather than `memset`/fill over the entire corpus for every scoring pass.

PRF does at least two retrieval phases, so this can matter.

If a dense clear is faster than generation counters on this small corpus, retain it — benchmark rather than assume.

---

# 32. Latency priority H — compiler and memory-layout audit

Without relying on CPU-specific unsupported instructions:

- ensure release compilation uses optimization (`-O3` or appropriate release configuration);
- enable LTO only if build/setup policy permits and benchmark it;
- remove debug checks from the hot path;
- reserve vectors exactly or approximately once;
- mark immutable arrays `const` where useful;
- keep hot arrays contiguous;
- avoid virtual dispatch in query loops;
- avoid exceptions/iostream work in the hot path.

Do **not** use `-march=native` unless the evaluation CPU compatibility is guaranteed.

---

# 33. Build-time efficiency endgame

Build time contributes to the official efficiency modifier. Current ~18 s is good but still improvable.

Profile before changing anything.

Potential low-risk work:

- reuse per-document token/local-TF buffers;
- reserve local hash maps/vectors based on measured typical document length;
- intern terms once to numeric IDs;
- avoid duplicate hash lookups;
- compress/write posting lists in parallel after the in-memory index is finalized;
- parallelize independent term-list encoding across 4 threads while preserving deterministic output order.

The last option is especially attractive: encoding each term's postings is independent. Workers can compute compressed blobs per term; a deterministic final writer emits them in term-ID order.

This can reduce build time without touching retrieval quality or persistence size.

Do not introduce a large peak-memory spike beyond the 8 GB limit.

---

# 34. Robust measurement protocol for latency/build

At 4–5 ms, noise matters.

For query benchmarks:

1. load once;
2. warm CPU/cache with one full pass;
3. execute all 50 queries for at least 20–50 repetitions;
4. randomize query order per repetition with a deterministic seed or report both fixed/random order;
5. record median mean-query latency and p95;
6. compare paired repetitions baseline vs candidate.

For build:

- run at least 3 builds if time permits;
- remove old index directory first;
- report median;
- confirm deterministic output bytes.

Do not claim a 3% speedup from one noisy run.

---

# 35. Score-aware optimization priority

The immediate systems objective is not “make everything elegant”. It is maximize leaderboard points.

Use this order:

```text
1. Recover >=810,649 persisted bytes with zero quality change.
2. Prefer >=2 MB extra reduction for median-shift safety.
3. Keep or improve build time.
4. Reduce mean query latency if possible.
5. Do not trade meaningful nDCG for tiny system gains.
```

A 2–3 MB extra index reduction past 19.05 MB is useful even after crossing today's full-marks threshold because the class median can fall as competitors resubmit.

---

# 36. Concrete compression experiment order for Codex

Run these **one at a time**, measuring exact byte delta:

### C1 — first-doc delta between blocks

Expected risk: very low.

### C2 — all-tf=1 block mode + tighter block descriptors

Expected risk: low.

### C3 — generic base-alphabet external-ID packing

Expected risk: low.

### C4 — block-size cost selection `{64,128,256}`

Expected risk: low/medium.

### C5 — PForDelta-style patched gap blocks with per-block fallback to current v3

Expected risk: medium; expected upside: high.

### C6 — per-block adaptive TF codec

Expected risk: medium.

### C7 — per-term hybrid Elias–Fano vs block codec

Expected risk: medium/high; test only after C1–C6.

### C8 — vocabulary micro-compression

Expected risk: low but likely modest upside.

### C9 — internal document reorder for lexical locality

Expected risk: high; only if still worth pursuing.

Stop once <=16.5–17 MB unless an additional change is essentially free.

---

# 37. Concrete latency experiment order for Codex

### L1 — profile current `prf_score`

Produce a breakdown:

```text
query analysis
first-pass BM25
feedback-document traversal
feedback-term accumulation
expansion-term selection
second-pass weighted BM25
top-k selection
external-ID conversion
```

### L2 — CSR forward index if PRF scans it at query time

### L3 — dense feedback arrays + generation counters

### L4 — compact in-memory posting layout

### L5 — precompute fixed term scales

### L6 — top-k method rebenchmark

### L7 — term-list encoding parallelization for build time

Do not revisit MaxScore unless profiling shows the dense accumulator has become the bottleneck after these changes.

---

# 38. Quality audit experiment order for Codex

Do **not** launch another giant search sweep.

### Q1 — evaluator correctness

### Q2 — QLD toy-equation audit

### Q3 — DPH toy-equation audit

### Q4 — SDM formula + feature-scale audit

### Q5 — canonical compound normalization that truly merges punctuated/unpunctuated variants

### Q6 — document-feature LTR, not merely model-score fusion

### Q7 — prf2 feedback-drift analysis / conservative hybrid

Only after Q1–Q7 should Codex make a conclusion about the practical nDCG ceiling.

---

# 39. Strong evidence standard for declaring the quality ceiling

The statement:

> “0.7314 is the practical ceiling of this codebase under robust, general classical sparse retrieval.”

may be accepted only after all of the following hold:

- evaluator is independently validated;
- QLD and DPH match hand-computed oracle scores;
- SDM components are correctly normalized / probabilistically defined and still hurt;
- canonical compound normalization actually collapses intended surface variants and still fails;
- document-level lexical LTR adds no held-out benefit;
- `prf2` drift diagnostics fail to produce a robust generic safety gate;
- no scorer bug or candidate truncation artifact is found.

Until then, use the narrower conclusion:

> “The current tuned unigram BM25 + generic PRF family appears saturated.”

---

# 40. What Codex must NOT do

Do not:

- trust `PHASE2_EXPERIMENT_LOG.md` without reproducing key claims;
- optimize dev by topic ID;
- inspect qrels and write manual query-specific rules;
- hard-code relevant documents;
- use pretrained models/embeddings;
- import a search engine for scoring;
- ship a quality-changing optimization without repeated held-out validation;
- build a giant 30-feature LTR model on only 50 topics;
- persist a large auxiliary structure just to gain 0.001 nDCG;
- make a lossy postings-pruning change merely to save the final 811 KB;
- re-run giant BM25/PRF grids that have already been thoroughly explored;
- claim a latency win from one noisy benchmark;
- change multiple independent components in one experiment unless the combination is the explicit hypothesis.

---

# 41. Expected deliverables from Codex

Create or update:

```text
CODEX_AUDIT_LOG.md
runs/codex_audit/*.json
```

The log should have these sections:

```text
A. evaluator audit
B. scorer mathematical audit
C. hypothesis-vs-implementation mismatches found
D. quality re-experiments
E. compression byte accounting
F. query-latency profile
G. build-time profile
H. final ship/reject table
```

For every rejected experiment, distinguish:

```text
CORRECTLY IMPLEMENTED / GENUINE NEGATIVE RESULT
IMPLEMENTATION BUG FOUND
EXPERIMENT DID NOT TEST INTENDED HYPOTHESIS
INCONCLUSIVE / TOO NOISY
```

This distinction is mandatory.

---

# 42. Final target state

A successful endgame should ideally reach:

```text
nDCG@10          >= 0.7314 robustly
MAP@10           >= 0.0181
persisted index  <= 17.0 MB, stretch <=16.5 MB
build            <= current ~18 s, preferably materially lower
mean query       <= current ~4.2–4.7 ms, preferably <4 ms
quality          byte-identical unless a separately validated quality experiment wins
```

The best-case outcome is a robust quality gain from Q6/Q7 plus another 2–3 MB of index reduction.

The minimum acceptable outcome is an independently verified quality ceiling plus a comfortably sub-threshold index and improved efficiency.

---

# 43. Short command to Codex if context becomes tight

If you can retain only one instruction, retain this:

> **Audit first, optimize second.** Assume the Phase-2 conclusions may be overclaimed. Independently validate evaluator, QLD, DPH, SDM scaling, compound canonicalization, document-feature LTR, and the 0.7411 `prf2` failure mode. Do not use topic IDs or qrels for tuning. In parallel, reduce the 19,048,950-byte index below 17 MB using exact structured compression, prioritizing block-first-doc deltas, adaptive block sizes, PForDelta-style gap exceptions, adaptive TF modes, base-alphabet external-ID packing, and per-term Elias–Fano only where its exact cost wins. Profile PRF and test CSR forward storage + dense term-ID scratch arrays because these can reduce query latency without increasing persisted size. Every result must be reproducible, separately measured, and logged as either a genuine negative result, an implementation bug, a hypothesis mismatch, or a ship-worthy improvement.

