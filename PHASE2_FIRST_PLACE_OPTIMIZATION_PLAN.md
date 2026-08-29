# COL 7364/764 Assignment 1 — Phase 2 First-Place Optimization Plan

> **Primary objective:** maximize the final leaderboard score, not merely produce a clean assignment implementation.
>
> **Target system:** a compact, fast, research-grade classical sparse retriever that remains fully compliant with the assignment rules and the required `build_index` / `load_index` / `retrieve` interface.
>
> **Intended reader:** Claude Code (or another coding agent) working directly inside this repository. Read this entire file before changing code. Execute the plan incrementally; do not blindly enable every experiment in the final submission.

---

## 0. Executive directive for the coding agent

The current system is already a strong baseline. **Do not rewrite it from scratch.** Preserve the required Boolean/VSM/vanilla-BM25 implementations and build all competition work as additional code paths around them.

The current shipped scorer is:

```text
stopword removal = ON
Porter stemming   = ON
BM25 k1           = 2.4
BM25 b            = 0.6
PRF feedback docs = 60
PRF expansion     = 20 terms
PRF weight        = 0.25
public nDCG@10    = 0.7314
public MAP@10     = 0.0181
persisted index   = 32,226,981 bytes
public efficiency = +0.06
public Dev Score  = 0.6503
public rank        = 7
```

The current PRF implementation is in `submission/cpp/custom_scorer.cpp::prf_score()`. It is **not a probabilistic RM3 relevance model**. It counts in how many feedback documents a term appears, multiplies that count by IDF, applies a 30% support threshold, chooses the top terms, and then gives every chosen term the same `expansion_weight`. This heuristic already produced the largest measured quality jump in the repository. That is strong evidence that **vocabulary mismatch / query expansion is the highest-value quality direction left**.

At the same time, the leaderboard makes index size strategically important. Therefore Phase 2 has **two parallel goals**:

1. push nDCG/MAP using stronger lexical retrieval and feedback; and
2. cut the persisted index to roughly the class full-marks region without changing rankings.

Do not optimize only one of these.

---

# 1. Rules and hard constraints

These are non-negotiable.

1. **No existing search/indexing library** may implement indexing or scoring for the submission. Do not use Lucene, Elasticsearch, Pyserini, Whoosh, Terrier, etc. as submission dependencies.
2. **No pretrained language models or embeddings.** This includes neural dense retrieval, sentence transformers, biomedical embeddings, external LLM reranking, etc.
3. C/C++ extensions are explicitly allowed and are desirable for the competition path. Continue using the existing pybind11 core.
4. The required vanilla Boolean/VSM/BM25 components must remain independently correct. Competition code must not silently replace or break them.
5. `build_index(corpus_path, index_dir)` and `load_index(index_dir)` / `retrieve()` run in separate processes. Anything needed after load must either:
   - be persisted in `index_dir`, or
   - be deterministically reconstructed from the persisted index during `load_index()`.
6. Evaluation hardware is Ubuntu 24.04, Python 3.12.3, 4 CPU cores, 8 GB RAM. Stay comfortably under the memory limit.
7. Load time is not part of the stated leaderboard efficiency metric. **Exploit this:** persist compact data and reconstruct rich in-memory structures at load time where useful.
8. The submitted implementation must remain deterministic.
9. Do not copy source code from public search-engine repositories. Equations/algorithms from papers are fine; implement them independently and record any sources consulted for the required provenance statement.
10. Keep the final system explainable enough for oral defense. Every enabled feature needs a short mathematical/algorithmic explanation in the experiment log.

---

# 2. What the leaderboard says strategically

Snapshot supplied by the user: **29 Aug 2026, 4:01 PM IST**.

| Rank | Name | nDCG@10 | MAP@10 | Index bytes | Efficiency | Dev Score |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Abhinav J | 0.7876 | 0.0199 | 26,590,520 | +0.05 | 0.6879 |
| 2 | Ayush Singhal | 0.7268 | 0.0188 | 18,440,754 | +0.07 | 0.6806 |
| 3 | Vishesh Sehrawat | 0.7459 | 0.0195 | 16,737,186 | +0.05 | 0.6756 |
| 4 | Palaash Goel | 0.7023 | 0.0178 | 22,880,101 | +0.09 | 0.6748 |
| 7 | **current submission** | **0.7314** | **0.0181** | **32,226,981** | **+0.06** | **0.6503** |

Visible CSV median persisted size = **36,476,602 bytes**. Under the reference linear size formula, full size marks begin at approximately half the median:

```text
~18,238,301 bytes
```

The exact official aggregate cannot be reconstructed perfectly from the rounded leaderboard columns, and the median can move as classmates resubmit. Treat these numbers as a planning model, not a guarantee.

### Crucial implication

At the visible median, the current 32.23 MB index earns roughly 0.074 of the possible 0.10 size component. Getting to <=18.24 MB would be worth roughly **+0.0256 total leaderboard score** at unchanged quality/efficiency.

Because nDCG has weight 0.70, that storage gain is equivalent to roughly:

```text
0.0256 / 0.70 ≈ +0.0365 nDCG@10
```

That is enormous.

Using the visible score model:

- **without** better compression, beating the current #1 score at the same MAP/efficiency would require nDCG around **0.79**;
- **with full index-size marks** and the current efficiency, the approximate nDCG target falls to only about **0.752–0.753** (depending slightly on MAP and the exact unrounded efficiency modifier).

Therefore the practical first-place strategy is **not “beat 0.7876 nDCG or fail.”** A much more realistic route is:

```text
32.2 MB -> <=18–19 MB
AND
0.7314 nDCG -> ~0.755+ robustly
AND
preserve/improve the +0.06 efficiency modifier
```

This is why index compression is promoted to a first-class Phase 2 task rather than left until the end.

---

# 3. Current architecture: preserve these strengths

Important existing paths:

```text
submission/retrieve.py
    required entrypoints and current shipped constants

submission/indexer.py
    thin wrapper around C++ Index

submission/cpp/analyzer.cpp/.h
    lowercasing, alphanumeric tokenization, stopwords, Porter stemming

submission/cpp/index.cpp/.h
    streaming JSONL build
    term -> postings inverted index
    doc lengths / external IDs
    delta doc IDs + VByte persisted postings
    optional raw positional index
    lazy forward index reconstruction

submission/cpp/bm25.cpp/.h
    required vanilla BM25

submission/cpp/custom_scorer.cpp/.h
    coverage, BM25+, BM25L, BM25/VSM fusion,
    current weak pairwise proximity, current PRF

submission/cpp/bindings.cpp
    pybind11 API

scripts/tune_bm25.py
scripts/tune_custom_scorer.py
scripts/tune_proximity.py
scripts/tune_prf.py
scripts/error_analysis.py
scripts/prf_regression_analysis.py
    existing experiment framework
```

Existing good engineering that should remain unless a measured replacement wins:

- corpus streams directly through C++;
- postings are already flattened in memory;
- persisted postings are delta + VByte compressed;
- scratch arrays are reused across queries;
- forward index is eagerly reconstructed during `load_index()` so its one-time cost is not charged to first-query latency;
- `std::partial_sort` was benchmarked against a heap for the current exhaustive scorer and won on that workload;
- required scorers are separated from competition scorers;
- current tuning uses held-out folds instead of choosing parameters from one unvalidated grid.

---

# 4. Experiment discipline for ALL Phase 2 work

Before optimization #1, build the common experiment harness below. Every later optimization must plug into it.

## 4.1 Make a frozen baseline

Create a git tag/commit before Phase 2 changes, e.g.:

```text
phase2-baseline-0.7314
```

Never delete the current scorer. A Phase 2 feature is allowed to fail; rollback must be trivial.

## 4.2 Add a Phase 2 experiment registry

Create:

```text
runs/phase2/
scripts/phase2_eval.py
PHASE2_EXPERIMENT_LOG.md
```

Each experiment writes one JSON result with at least:

```json
{
  "name": "...",
  "git_commit": "...",
  "parameters": {},
  "full_dev": {
    "ndcg10": 0.0,
    "map10": 0.0
  },
  "repeated_cv": {
    "seeds": [],
    "fold_deltas": [],
    "mean_delta_ndcg10": 0.0,
    "median_delta_ndcg10": 0.0,
    "positive_fold_fraction": 0.0
  },
  "per_topic_deltas": {},
  "index_size_bytes": 0,
  "build_seconds": 0.0,
  "mean_query_ms": 0.0,
  "max_query_ms": 0.0,
  "ranking_identical_to_baseline": false,
  "ship": false,
  "notes": ""
}
```

## 4.3 Use repeated topic-level CV, not only the existing single 5-fold split

Keep the existing nested 5-fold methodology, but repeat it for several deterministic seeds, for example:

```text
13, 42, 73, 101, 2026
```

The unit of splitting is **topic**, never individual qrels or documents.

For every parameterized family:

1. on each outer split, select parameters only using the other topics;
2. evaluate the selected config on the held-out topics;
3. record the paired per-topic deltas against the frozen shipped baseline;
4. report mean, median, worst fold, positive-fold fraction;
5. additionally run a paired bootstrap over topics to estimate how often the delta is positive.

Do not blindly reject a tiny positive feature only because it does not pass an arbitrary p-value on 50 topics. Instead classify evidence:

```text
STRONG:  material full-dev gain + positive on nearly every repeated split
MEDIUM:  small gain + mostly positive splits + negligible systems cost
WEAK:    improvement concentrated in a few topics / unstable parameters
REJECT:  robust regression or total leaderboard proxy worsens
```

## 4.4 Optimize the actual objective, not only nDCG

Report both quality metrics and system costs. For local decision-making compute an **approximate public-score proxy**:

```text
quality = 0.70*nDCG@10 + 0.10*MAP@10
size_proxy = reference size score using the latest visible class median
```

Do not invent a local efficiency modifier when the class medians are unknown. Instead report raw build and query latency and compare relative to the frozen baseline.

For features that increase index size, convert their size penalty into “nDCG-equivalent” units to judge whether the gain is worth it.

At the 29-Aug visible median, while in the linear size region:

```text
1 MB less persisted size ≈ +0.00183 leaderboard score
                       ≈ +0.00261 nDCG-equivalent
```

This makes it easy to reject a 5 MB feature that gains only +0.003 nDCG.

## 4.5 Do not re-enable old failed features unchanged

Already tested/rejected in their present forms:

- simple query-term coverage bonus;
- BM25+ / BM25L;
- BM25 + VSM fusion;
- current closest-pair proximity formula.

Only revisit one when Phase 2 changes its formulation materially. In particular, the new SDM/ordered-window experiment below is **not** the old proximity feature and deserves a fresh test.

---

# 5. Optimization order

Use the following order. The order reflects expected leaderboard impact, implementation dependency, and risk.

```text
P0  Experiment framework / frozen baseline
P1  Proper weighted relevance feedback (RM3-style) + Bo1
P2  Adaptive PRF + feedback deduplication
P3  Persisted-index compression to <=18–19 MB
P4  Lead/early-document field signal
P5  Alternative lexical models (QLD, DPH/PL2) + robust fusion
P6  Small lexical learning-to-rank reranker
P7  Biomedical/general compound-preserving analyzer
P8  Real phrase/proximity model (SDM / ordered-unordered windows)
P9  Near-duplicate handling in final top-10
P10 Corpus-derived acronym/alias expansion
P11 Exact WAND / Block-Max WAND
P12 Numeric term IDs, dense statistics, CSR forward index
P13 Index-build-time engineering
P14 Final ensemble pruning + submission hardening
```

**Important:** “implement” means create, test, and record the experiment. It does **not** mean every feature must be enabled in `retrieve()` at the end.

---

# 6. P1 — Replace heuristic PRF with a real weighted relevance model

## Why this is first

The current heuristic PRF moved BM25 from roughly 0.6685 to 0.7314 nDCG@10, by far the strongest result already observed. Yet the current feedback model discards most of the available evidence:

- rank #1 and rank #60 feedback docs count equally;
- term frequency within a feedback document is ignored;
- collection term frequency is not used;
- all selected expansion terms receive the same final weight;
- feedback evidence is not represented as a probability distribution.

That is the largest obvious quality ceiling in the current engine.

## 6.1 Add term IDs and statistics needed by relevance feedback

Without changing persistence yet, make `load_index()` / `ensure_forward_index()` expose in-memory arrays:

```text
vocab_size
term_id -> string
term_id -> df
term_id -> collection_tf (CTF)
term_id -> BM25 idf
string -> term_id
```

CTF is simply the sum of posting TFs for the term and can be reconstructed at load time, so **do not persist it**.

Also expose total analyzed collection token count `|C|` (already available as `total_tokens_`).

## 6.2 Implement an RM3-style weighted feedback scorer

Add a new competition function, leaving `prf_score()` untouched:

```cpp
rm3_score(...)
```

Suggested flow:

### First pass

Run the current BM25 using the original query and obtain top `F` internal docs **with scores**, not external IDs.

### Feedback-document posterior

Turn the initial scores into nonnegative feedback weights. Start with a stable softmax:

```text
z_d = (score_d - max_score) / T
P(d|q) = exp(z_d) / sum_j exp(z_j)
```

Test a very small temperature grid, e.g.:

```text
T ∈ {0.5, 1.0, 2.0, 4.0}
```

Also implement a rank-weighted variant as a robustness comparison:

```text
w_d ∝ 1 / (c + rank_d)
```

The point is not to claim BM25 scores are calibrated probabilities; the point is to stop treating rank #60 as equally trustworthy as rank #1.

### Feedback document term model

For each candidate feedback term `w` in document `d`, start with Dirichlet-smoothed document probability:

```text
P(w|C) = CTF(w) / |C|
P(w|d) = (tf(w,d) + mu * P(w|C)) / (dl(d) + mu)
```

Test a small `mu` grid such as:

```text
mu ∈ {500, 1000, 2000}
```

An unsmoothed `tf/dl` variant can also be kept as an ablation.

### Relevance model

Accumulate:

```text
P(w|R) ∝ sum_{d in feedback} P(w|d) * P(d|q)
```

Then normalize over candidate terms.

Exclude:

- terms already in the query only from the *expansion candidate* list; they remain present through the original query model;
- purely numeric garbage where appropriate;
- extremely common terms / stopword remnants;
- obviously malformed tokens.

Do **not** reuse the current hard 30% document-support threshold as a default. Proper probabilistic weighting should make a hard threshold less necessary. Keep support threshold as an optional ablation only.

### Original query model

For distinct analyzed original query terms:

```text
P(w|Q) = qtf(w) / total_query_terms
```

### RM3 interpolation

Construct:

```text
P(w|Q') = lambda_orig * P(w|Q)
        + (1-lambda_orig) * P(w|R)
```

Keep top `M` expansion terms from `P(w|R)`.

Start grid:

```text
feedback_docs F  ∈ {10, 20, 30, 50, 60}
feedback_terms M ∈ {20, 50, 100}
lambda_orig       ∈ {0.4, 0.6, 0.7, 0.8, 0.9}
```

Do a coarse sweep first, then narrow. Do not launch an enormous Cartesian grid immediately.

### Final retrieval

Use the interpolated query-model probabilities as **different per-term weights** in weighted BM25. Normalize weights so the original/expanded score magnitude remains numerically stable.

Implement a term-ID version of BM25 accumulation so the RM3 hot path does not convert every selected term back to a `std::string` only to hash it again.

## 6.3 Implement Bo1 as a genuinely different PRF model

Add:

```cpp
bo1_score(...)
```

Implement the standard DFR Bose-Einstein/Bo1 query-expansion weighting from the published formula, using term frequency in the pseudo-relevant set and collection frequency. Implement independently; do not copy Terrier source.

Test Bo1 both:

- alone as query expansion;
- fused with RM3 rankings if their errors are complementary.

## 6.4 Acceptance criterion

The winner must beat the current 0.7314 PRF baseline, not merely plain BM25.

Record:

- full-dev nDCG/MAP;
- repeated nested-CV delta vs current PRF;
- per-topic wins/losses;
- selected expansion terms for the largest gains and regressions;
- mean query latency.

Keep current heuristic PRF available as a fallback and as a possible ensemble member.

---

# 7. P2 — Adaptive PRF and feedback-set deduplication

Once a stronger weighted PRF exists, attack its largest failure mode: **topic drift**.

## 7.1 Feedback-set deduplication

The current comments already identify near-duplicate documents in the corpus as a PRF hazard.

Construct a 64-bit IDF-weighted SimHash for every document during `load_index()` from the reconstructed forward index:

```text
for each term in doc:
    weight = function(tf, idf)
    hash term_id -> 64 deterministic bits
    add/subtract weight from 64 accumulators
final bit j = accumulator[j] >= 0
```

No SimHash needs to be persisted.

When selecting feedback docs:

1. walk initial results in rank order;
2. accept a doc only if its Hamming distance from all already-accepted feedback docs exceeds a tight threshold;
3. continue farther down the ranking until `F` unique-enough docs are collected or candidates run out.

Start with thresholds such as:

```text
Hamming <= 2, 3, 4
```

Do not over-deduplicate semantically related but nonduplicate papers.

Test deduplication by itself before adding adaptive gating.

## 7.2 Query-specific PRF confidence

PRF should not use one expansion strength for every query.

For the first-pass ranking compute cheap confidence features:

```text
score_margin_1_10     = (s1 - s10) / max(|s1|, eps)
score_margin_1_F
softmax_entropy       = normalized entropy of P(d|q)
feedback_overlap      = average/query-weighted overlap among accepted feedback docs
rm_term_concentration = probability mass held by top RM terms
query_mean_idf
query_max_idf
query_oov_fraction
feedback_duplicate_fraction
```

Build a simple composite confidence or a tiny rule with 1–2 tunable thresholds. **Do not immediately fit a high-capacity gating model on 50 topics.**

Candidate actions:

```text
HIGH confidence   -> full RM3
MEDIUM confidence -> weaker expansion / larger lambda_orig
LOW confidence    -> plain current PRF or pure BM25
```

Another safe formulation is to interpolate final rankings:

```text
score = gamma(q)*RM3 + (1-gamma(q))*BM25
```

with `gamma(q)` selected from only a few values such as `{0, 0.5, 1}`.

Tune and validate the gating threshold by repeated nested CV.

## 7.3 Diagnostic requirement

For every topic where adaptive PRF disables or weakens expansion, log:

```text
query
confidence features
plain BM25 nDCG
fixed PRF nDCG
adaptive PRF nDCG
selected expansion terms
```

This is necessary to ensure the gate learned a general failure mode rather than memorizing topic IDs.

---

# 8. P3 — Cut persisted index size to the full-marks region

This work is **quality invariant**. Every compression change must reproduce the same ranking and scores after save/load, unless floating representation is intentionally changed and proven ranking-equivalent.

Target:

```text
first milestone: <24 MB
second milestone: <20 MB
stretch target:   <=18–19 MB
```

Do not add lossy pruning yet. The first target is **lossless storage engineering**.

## 8.1 Add an index-size breakdown script

Create:

```text
scripts/index_size_breakdown.py
```

Report bytes and percentages for every persisted file. Do not optimize blindly.

## 8.2 Compress the vocabulary with sorted term IDs + front coding

Current `terms.bin` writes every term as a full string plus DF.

Change the persisted format to a new version and store terms in lexicographic order. For blocks (e.g. 8 or 16 terms):

```text
first term: full
subsequent term: common-prefix length + suffix length + suffix bytes
```

DF remains varint/packed.

At load:

- reconstruct strings;
- assign stable numeric term IDs in persisted order;
- rebuild the `unordered_map<string, TermEntry>` only if required by vanilla APIs;
- competition code should use ID arrays.

## 8.3 Encode doc lengths compactly

Current `doclen.bin` is `N * u32`.

Try, in order:

1. unsigned varints;
2. `uint16_t` for normal lengths with an escape table for rare lengths >=65535;
3. block bit packing using the maximum width in each block.

Choose by measured bytes and decode cost. Load time is ungraded, so favor compact persistence.

## 8.4 Remove the common `tf=1` storage tax

In text indexes, a large fraction of postings have `tf=1`. Current VByte writes a doc gap **and** a TF varint for every posting.

Implement an experimental posting codec that makes `tf=1` implicit. Examples include:

- a combined gap/TF flag code;
- per-block bitset marking which postings have `tf>1`, followed only by exceptional TF values;
- block-packed gaps + sparse non-one TF stream.

Measure carefully because naively shifting the gap left by one bit can increase its varint width. A block representation is likely safer.

## 8.5 Replace VByte with block bit packing if it wins

Implement a new exact codec, e.g. blocks of 64 or 128 postings:

```text
block header:
    posting_count
    bit_width_doc_gaps
    tf representation metadata
packed gap bits
packed/non-one TF bits
```

For a term's posting list:

- doc IDs remain delta encoded;
- each block uses only the number of bits needed by its maximum gap;
- TFs get their own compact representation;
- tail block can be smaller.

At `load_index()`, decode into the existing fixed-width in-memory `Posting` array. Therefore query code remains simple and fast.

Compare VByte vs block codec on:

```text
postings.bin bytes
whole index bytes
build time
load time (informational)
post-load ranking equality
```

## 8.6 Compress external document IDs generically

First measure `docids.bin`.

Possible generic lossless strategies:

- dictionary/front coding if IDs share prefixes;
- detect fixed-width IDs and store a shared length once;
- prefix blocks in internal document order;
- a compact length varint instead of fixed u32 length.

Do **not** hard-code a TREC-COVID-specific document-ID pattern that could break the grading corpus.

## 8.7 Persist less; reconstruct more at load

Do not persist any of the following if they can be rebuilt from postings cheaply during `load_index()`:

```text
idf
CTF
forward index
SimHash
doc BM25 normalization constants
block-max score bounds
term lookup auxiliaries
LTR feature scratch structures
```

This is one of the cleanest ways to trade ungraded load work for leaderboard size.

## 8.8 Whole-index general-purpose compression: last resort only

A standard-library whole-file compressor could potentially reduce the persisted footprint further and unpack at load. However, this may be viewed as metric-gaming depending on course interpretation.

Do **not** make this the primary approach. First implement genuine compact index encodings above. Only consider whole-index compression if:

- structured compression still misses the target;
- the dependency is unquestionably available in the grading image; and
- the instructor/course policy clearly permits it.

## 8.9 Compression acceptance tests

Add tests that:

1. build old/reference in-memory results;
2. save with the new format;
3. fresh-process load;
4. verify all required tests;
5. for a query suite, verify identical doc order and numerically equal scores within tolerance;
6. verify deterministic bytes across repeated builds where practical;
7. print size reduction.

---

# 9. P4 — Recover a lead/title-like field signal cheaply

The local corpus was produced using `doc.default_text()` and persisted as only:

```json
{"doc_id": "...", "text": "..."}
```

So the exact title field is no longer guaranteed to be separately available to the submission. Do **not** depend on a hidden `title` key.

Instead exploit a corpus-generic fact: the start of a document is often more informative.

## 9.1 Persist an early-occurrence bit, not full positions

During indexing, for each `(term, doc)` posting track whether the term appears in the first `L` analyzed tokens.

Test:

```text
L ∈ {12, 16, 24, 32, 48}
```

The minimal representation is one bit parallel to each posting:

```text
early_present[global_posting_index]
```

Bit-pack it on disk. This is dramatically cheaper than storing all positions.

Optionally test 2-bit capped early TF (`0,1,2,3+`) only if the 1-bit version wins and there is remaining size budget.

## 9.2 Score the lead signal

Start with a simple independent score:

```text
lead(d,q) = sum over matched query terms [ q_weight(t) * idf(t) * early_present(t,d) ]
```

Then:

```text
S = base_retrieval_score + lambda_lead * normalized_lead
```

or use the lead score as an LTR feature later.

Do not double the entire inverted index just to implement BM25F.

## 9.3 Evaluate total-score tradeoff

Because the early bit increases the persisted index, judge it against the size penalty. A quality gain that costs several MB may be net-negative on the leaderboard.

---

# 10. P5 — Add truly different lexical scoring models

BM25/VSM fusion failed because their evidence is highly correlated. That does not mean all lexical fusion is useless.

Implement new models from scratch over the same term statistics.

## 10.1 Query Likelihood with Dirichlet smoothing (QLD)

For a candidate document:

```text
P(t|C) = CTF(t) / |C|
score_QLD(d,q) = sum_t qtf(t) * log((tf(t,d) + mu*P(t|C)) / (dl(d)+mu))
```

Important: absent query terms still contribute through smoothing. Therefore QLD is easiest and cheapest as a **reranker of a candidate pool**, not as an exhaustive whole-corpus accumulator.

Test:

```text
mu ∈ {500, 1000, 1500, 2000, 3000}
```

## 10.2 DPH and/or PL2

Implement one DFR model first (prefer DPH because it is parameter-light), then PL2 if DPH adds complementary signal.

Requirements:

- implement the published formula independently;
- add a hand-calculation unit test for a tiny artificial collection;
- use existing `tf`, `df`, `CTF`, document length and collection statistics;
- do not import a search library merely to obtain scores.

## 10.3 Candidate generation and fusion

Generate a candidate union using the strongest cheap retrievers, e.g.:

```text
BM25 top 300
RM3 top 300
Bo1 top 300 (if useful)
```

Compute QLD/DPH/PL2 on the union.

Compare:

1. Reciprocal Rank Fusion;
2. z-score or min-max normalized score fusion;
3. feature combination in the LTR stage below.

Do not assume more models always help. Correlation analysis should report pairwise overlap among top-10/top-100 lists and per-topic delta correlation.

---

# 11. P6 — Small custom lexical learning-to-rank layer

This is the highest-risk/highest-upside ranking stage after feedback. Keep it deliberately low-capacity because there are only 50 released topics.

## 11.1 Candidate pool

Use the union of the strongest base runs, around 200–500 unique docs/query.

## 11.2 Candidate features

Start with no more than roughly 8–12 features:

```text
1. BM25 score
2. weighted RM3 score
3. Bo1 score (only if independently useful)
4. QLD score
5. DPH/PL2 score
6. early/lead score
7. fraction of distinct query terms matched
8. sum of matched query-term IDFs
9. max matched query-term IDF
10. document length ratio dl/avgdl
11. ordered/bigram score (after P8 exists)
12. feedback confidence / initial rank
```

Normalize features **per query** before linear combination so raw scales do not dominate.

## 11.3 Write the learner from scratch

Implement a small coordinate-ascent linear ranker in `scripts/`, not an external LTR package.

Objective:

```text
mean nDCG@10 over training topics
```

Use:

- repeated nested CV;
- few weight values / coarse-to-fine coordinate search;
- deterministic random seed if random restarts are used;
- optional small L2 penalty or weight clipping to discourage extreme weights.

Do not fit dozens of parameters.

## 11.4 Feature admission policy

Add features incrementally. If feature `X` only helps when trained on all 50 but consistently gets zero/negative weight in held-out folds, remove it.

The final hard-coded weights may be selected using all 50 topics **only after** repeated held-out experiments show that the model family is stable.

## 11.5 Final competition scoring

Implement the learned linear formula in C++, with hard-coded/configured constants. Do not ship a model file unless necessary; constants in code are smaller and simpler.

---

# 12. P7 — General compound-preserving analyzer for biomedical terms

Current analyzer behavior:

```text
COVID-19   -> covid, 19
SARS-CoV-2 -> sars, cov, 2
```

This loses a highly useful canonical token.

Do **not** add a manually curated COVID synonym list. Make the analyzer generally better.

## 12.1 Emit both split terms and a joined compound term

For hyphen/slash-connected alphanumeric spans such as:

```text
COVID-19
SARS-CoV-2
ACE-2
alpha/beta
```

emit normal component terms **plus** one internal compound token:

```text
covid, 19,       #covid19
sars, cov, 2,    #sarscov2
ace, 2,          #ace2
alpha, beta,     #alphabeta
```

Use an internal prefix that cannot collide with ordinary analyzer output.

Rules:

- lower-case the compound;
- preserve letters+digits;
- do not Porter-stem the joined compound token;
- apply the identical analyzer to docs and queries;
- only create a compound when the punctuation genuinely connects 2+ nonempty alphanumeric segments;
- cap pathological compound length.

This lets `COVID19` and `COVID-19` converge while retaining the component tokens for recall.

## 12.2 Avoid low-information numeric fragments

Do not globally remove all numbers; they can be meaningful. Instead test a conservative rule such as downweighting or excluding naked 1-digit numeric fragments **when they originate only as a piece of an emitted compound**, while retaining the joined compound.

This requires the analyzer to know token origin rather than applying a crude global digit rule.

## 12.3 Rebuild and retune only what is necessary

Analyzer changes alter DF/IDF and the entire index, so rerun:

- BM25 parameter neighborhood around the current optimum;
- RM3 parameters;
- index size.

Do not assume `k1=2.4,b=0.6` remains optimal after vocabulary changes.

---

# 13. P8 — Replace weak closest-pair proximity with a real dependency model

The old `proximity_score()` only finds the smallest distance between **any pair** of distinct query terms. That can reward a document where one accidental term pair is adjacent even if the rest of the query is incoherent.

Therefore its failure does **not** settle the question of phrase/dependency evidence.

## 13.1 Implement SDM-style features

For the analyzed query sequence, compute separately:

```text
unigram score
ordered adjacent-query-pair score
unordered window score
```

Examples:

```text
"coronavirus transmission children"
ordered pairs:
    coronavirus transmission
    transmission children
```

Test small ordered/unordered windows rather than minimum distance over arbitrary term pairs.

A simple scoring structure is:

```text
S = lambda_T * unigram
  + lambda_O * ordered_bigram
  + lambda_U * unordered_window
```

Use very few weights and tune by repeated CV.

## 13.2 Store positions compactly/selectively

The current optional position persistence is too expensive:

```text
positions.bin        = raw u32 per occurrence
position_offsets.bin = u64 per posting
```

Do not ship that representation.

Possible Phase 2 designs:

### Design A: compressed position stream

For each posting, TF already tells the decoder how many positions exist. Therefore persist:

```text
first position as varint
subsequent position gaps as varints
```

and decode sequentially at load. This removes the need to persist a u64 offset per posting.

### Design B: selective positions

Persist positions only for terms below a DF/CTF threshold where phrase evidence is most discriminative. Common query terms then contribute only unigram evidence.

### Design C: compact position blocks

Bit-pack position gaps by block.

Evaluate all position designs against the leaderboard size penalty. If the quality gain cannot pay for its bytes, leave SDM disabled in the final submission even if it improves raw nDCG slightly.

---

# 14. P9 — Near-duplicate handling in the final ranking

Use the SimHashes already built for PRF deduplication.

Do **not** apply generic maximal-marginal-relevance diversification; that can hurt nDCG when multiple similar relevant documents deserve high ranks.

Only penalize **extreme near duplicates**.

Experimental reranker:

1. take top 50–100 from the base scorer;
2. greedily build the top 10;
3. if candidate `d` has Hamming distance below a tight duplicate threshold to an already selected doc, multiply its score by `(1 - duplicate_penalty)` or defer it;
4. preserve raw scores otherwise.

Tune only tiny penalties and very tight Hamming thresholds.

Evaluate per-topic: this feature should primarily replace redundant variants with other relevant documents, not inject diversity for its own sake.

---

# 15. P10 — Corpus-derived acronym and lexical alias expansion

No pretrained semantic model is allowed, but the collection can teach us lexical equivalences.

## 15.1 Acronym-definition extraction at build time

From raw document text, detect high-confidence patterns such as:

```text
long phrase (ACRONYM)
ACRONYM (long phrase)
```

Validate that initials approximately match the phrase.

Examples of generic form:

```text
acute respiratory distress syndrome (ARDS)
ARDS (acute respiratory distress syndrome)
```

Aggregate support across documents and keep only mappings seen at least a small number of times or with very high pattern confidence.

Normalize both sides with the same analyzer.

Persist only the tiny final alias map, compactly.

## 15.2 Query-time use

When a query contains an acronym or its known expansion:

- add the alias terms with low weight;
- never replace the original terms;
- cap expansion size tightly.

Test alias expansion alone and then together with RM3. It may be redundant once RM3 is strong; ship only if complementary.

## 15.3 Do not create a huge co-occurrence thesaurus

A broad term-term association graph can easily overfit the 50 topics and explode memory. PRF already provides query-local corpus-derived expansion. Keep alias extraction to high-precision structural evidence.

---

# 16. P11 — Exact WAND / Block-Max WAND for query latency

Current exhaustive BM25/PRF touches a very large candidate set and then `partial_sort`s it. With `k=10` or feedback `k≈20–60`, dynamic pruning can avoid evaluating most candidates.

Implement this **after ranking behavior is stable**, because the exact scorer will serve as a correctness oracle.

## 16.1 Preserve vanilla `bm25_score()`

Required BM25 tests should continue using the current exhaustive implementation.

Add competition-only internal APIs, e.g.:

```cpp
bm25_topk_internal_wand(...)
weighted_bm25_topk_internal_wand(...)
```

Return internal doc IDs + scores so PRF never round-trips through external strings.

## 16.2 Term upper bounds

All current BM25 contributions are nonnegative. For fixed `k1,b`, compute an upper bound per query term from the maximum possible/posting-observed term contribution.

Precompute exact safe bounds during `load_index()` by scanning postings. Do not persist them.

For weighted RM3 terms, scale the upper bound by the nonnegative query weight.

## 16.3 WAND

Implement standard document-at-a-time WAND:

- posting cursors sorted by current doc ID;
- accumulate upper bounds until a pivot can beat the current kth score;
- if pivot doc aligns, score it exactly;
- otherwise advance smaller cursors to the pivot;
- maintain a size-k min-heap of current winners.

The earlier benchmark where `partial_sort` beat a heap does **not** invalidate this: WAND's heap holds only `k` winners while WAND avoids creating the 80k+ scored candidate vector in the first place.

## 16.4 Block-Max WAND

If ordinary WAND helps, build block maxima in memory during load:

```text
block size ∈ {64, 128}
per term, per block: maximum contribution bound
```

Again, do not persist unless there is a compelling reason.

## 16.5 Correctness bar

For every test/dev query:

```text
exhaustive top-k doc IDs == WAND top-k doc IDs
scores equal within tight floating tolerance
```

No approximate pruning until exact equivalence is proven. Approximate WAND is probably unnecessary at this corpus scale and risks the 70% nDCG component.

---

# 17. P12 — Make the competition hot path numeric and contiguous

This is independent of WAND and should improve both feedback and reranking.

## 17.1 Stable term IDs

At load establish:

```text
vector<string> term_string
vector<TermEntry> term_entry
vector<uint32_t> df
vector<uint64_t> ctf
vector<double> idf
unordered_map<string,uint32_t> term_to_id
```

The required string API can remain as a wrapper.

Every custom scorer should convert the query to term IDs once and stay numeric afterward.

## 17.2 CSR forward index

Replace:

```cpp
vector<vector<pair<uint32_t,uint32_t>>> forward_index_
```

with contiguous arrays:

```text
forward_offsets[N+1]
forward_term_ids[total_postings]
forward_tfs[total_postings]
```

Build in two load-time passes:

1. count distinct terms per doc and prefix-sum offsets;
2. fill the arrays.

Advantages:

- fewer heap allocations;
- better cache locality;
- faster RM3 scans;
- easier SimHash construction.

## 17.3 Dense feedback scratch arrays

Replace per-query:

```cpp
unordered_map<uint32_t, ...>
```

with reusable vocabulary-sized arrays plus generation counters/touched-term lists:

```text
feedback_doc_count[vocab]
feedback_tf[vocab]
feedback_prob[vocab]
term_generation[vocab]
touched_term_ids
```

Only reset touched entries after the query.

## 17.4 Precompute fixed BM25 document normalization

For the final fixed `k1,b`, precompute during load:

```text
K_d = k1 * (1 - b + b*dl/avgdl)
```

Then each contribution denominator becomes simply:

```text
tf + K_d
```

Keep the generic parameterized required BM25 path unchanged; the competition scorer may use the frozen constants.

---

# 18. P13 — Index build-time engineering

Only do this after ranking quality, persisted size, and query latency are in strong shape.

Profile before changing code.

Likely hotspots:

- `unordered_map<string,uint32_t> local_tf` per document;
- repeated string allocations from tokenization;
- global `unordered_map<string, vector<Posting>> building`;
- allocator churn in many posting vectors;
- single-threaded document ingestion.

## 18.1 Low-risk build optimizations

Try first:

```text
reserve() for maps/vectors based on measured sizes
reuse token and local-TF buffers
string interning to numeric term IDs during build
arena-like storage for vocabulary strings
avoid duplicate dictionary hash lookups
```

## 18.2 Parallel indexing only if needed

The evaluator has 4 cores. A production-style path can:

1. split input into chunks/segments;
2. build 4 local term-ID/posting segments;
3. merge them preserving global doc ID order;
4. write final compressed persistence.

But parallel indexing increases complexity and peak memory. Implement only if build time is meaningfully limiting the efficiency modifier after query optimization.

## 18.3 Never compile inside `build_index()`

Continue building the C++ extension in Docker/setup, not during the timed index build.

---

# 19. P14 — Final ensemble selection and pruning

By this point there may be many scorers. The final submission should **not** be a museum of every experiment.

Construct an ablation table:

| Component | ΔnDCG | ΔMAP | Δsize MB | Δquery ms | repeated-CV evidence | keep? |
|---|---:|---:|---:|---:|---|---|
| RM3 | | | | | | |
| adaptive feedback | | | | | | |
| dedup feedback | | | | | | |
| lead bit | | | | | | |
| QLD | | | | | | |
| DPH/PL2 | | | | | | |
| LTR | | | | | | |
| compound analyzer | | | | | | |
| SDM | | | | | | |
| final dedup | | | | | | |
| WAND | 0 expected | 0 | 0 | negative | exact | |
| compression | 0 expected | 0 | large negative | maybe | exact | |

Remove any feature whose marginal contribution disappears once stronger features are present.

The final system should ideally look conceptually like:

```text
compound-aware analyzer
        -> compact inverted index
        -> fast BM25 candidate generation
        -> weighted adaptive RM3 / Bo1 feedback
        -> lexical reranking features (QLD/DPH + lead + optional SDM)
        -> small validated linear reranker
        -> exact top-k dynamic pruning
```

not like twenty loosely tuned bonuses stacked together.

---

# 20. Recommended implementation schedule

This is the concrete order Claude Code should follow.

## Checkpoint A — baseline and tooling

1. Compile current extension.
2. Run all tests.
3. Reproduce current full-dev metrics if `data/full/` is available.
4. Record exact index-size file breakdown and latency.
5. Tag baseline.
6. Implement `phase2_eval.py` + experiment log.

**Do not proceed until baseline reproduction works.**

## Checkpoint B — feedback quality

7. Add stable term IDs/CTF statistics needed by RM3 without changing shipped output.
8. Implement RM3-style scorer.
9. Run coarse RM3 sweep.
10. Narrow parameters with repeated nested CV.
11. Implement Bo1.
12. Compare current PRF vs RM3 vs Bo1 vs simple fusions.
13. Implement feedback SimHash dedup.
14. Implement adaptive PRF gating.
15. Select the strongest robust feedback path.

Expected milestone: **nDCG safely above 0.74**, ideally ~0.75+, without large latency regression.

## Checkpoint C — storage

16. Add index-size breakdown script.
17. Front-code vocabulary.
18. Compact doc lengths and doc IDs.
19. Implement better posting codec / implicit TF=1 / block bit packing.
20. Re-run persistence correctness tests after each codec change.
21. Target <=18–19 MB while rankings remain identical.

Expected milestone: public-score-equivalent gain of roughly +0.02 to +0.026 from size alone, depending on the current class median.

## Checkpoint D — independent ranking signals

22. Add lead/early bit and evaluate cost-adjusted gain.
23. Add QLD candidate reranker.
24. Add DPH, then PL2 only if useful.
25. Test RRF / normalized fusion.
26. Build small coordinate-ascent reranker if independent signals exist.

## Checkpoint E — analyzer + dependency evidence

27. Add compound-preserving analyzer; retune BM25/RM3 neighborhood.
28. Implement compressed/selective positional data.
29. Implement SDM ordered/unordered features.
30. Keep only if quality gain exceeds storage/latency cost.
31. Test high-confidence acronym aliases.
32. Test final near-duplicate penalty.

## Checkpoint F — systems endgame

33. Numericize remaining custom-scoring hot paths.
34. Replace forward vector-of-vectors with CSR.
35. Implement exact WAND.
36. Add Block-Max WAND if worthwhile.
37. Profile build and optimize only remaining actual hotspots.

## Checkpoint G — freeze

38. Run full repeated CV + ablation on final candidate.
39. Run all unit/conformance/persistence tests.
40. Run fresh-process harness exactly as grading will.
41. Check 8 GB peak memory and 4-core behavior.
42. Verify deterministic rankings across repeated runs.
43. Record final code provenance / AI disclosure notes.
44. Freeze the competition configuration.

---

# 21. Detailed experiment matrix

Do not run the full matrix all at once. Use coarse-to-fine sweeps.

## RM3 coarse

```text
F = 10, 20, 40, 60
M = 20, 50, 100
lambda_orig = 0.5, 0.7, 0.85
T = 1, 2
mu = 1000, 2000
```

Narrow after inspecting the top region.

## Adaptive PRF

```text
dedup_hamming = 2,3,4
confidence action = {off, mild, full}
thresholds selected by nested CV
```

## Lead signal

```text
L = 12,16,24,32,48
lambda_lead = coarse 0 -> small positive range
```

## QLD

```text
mu = 500,1000,1500,2000,3000
candidate depth = 100,200,300,500
```

## Fusion / LTR

Keep feature count small. Tune weights with coordinate ascent rather than a giant Cartesian product.

## Compound analyzer

A/B only at first:

```text
current analyzer
current + joined compounds
```

Then retune the BM25/RM3 neighborhood only if compounds win.

## SDM

Start with only a few conventional windows:

```text
ordered adjacency
unordered window 4
unordered window 8
```

and a tiny coefficient grid.

## WAND/BMW

No quality parameter. Exact output must match exhaustive.

---

# 22. Diagnostics to build while implementing

Quality work will move faster if the engine can explain itself.

Add debugging APIs/scripts that, for a chosen query, can print:

```text
analyzed query terms + term IDs + df + ctf + idf
initial BM25 top F with scores
feedback-doc posterior weights
feedback duplicate clusters
RM3 term probabilities
Bo1 term weights
final weighted query terms
candidate feature vector per top document
final reranker contribution by feature
```

For a regression, it should be possible to answer:

> “Which term/model moved this document above that document?”

without manually instrumenting C++ each time.

Keep these diagnostics outside the hot default path.

---

# 23. Things NOT to spend Phase 2 time on unless new evidence appears

1. A larger plain `k1,b` grid. The current base has already been heavily tuned.
2. Current BM25+ and BM25L variants.
3. Current BM25/VSM fusion.
4. Current closest-arbitrary-pair proximity bonus.
5. Neural retrieval, embeddings, LLM reranking — prohibited anyway.
6. Hand-coding a large COVID-specific synonym table. It is fragile and likely to overfit the public 50 topics.
7. Approximate score pruning before exact WAND is proven.
8. Major build-time parallelism while 10–20 MB of easy persisted-size savings or major nDCG opportunities remain.

---

# 24. Daily leaderboard use

The public leaderboard is useful primarily for **official systems measurements** (persisted index size and efficiency), because local dev quality already uses the same released topics.

Use daily submissions as controlled probes:

- when testing compression, submit a build whose ranking is intentionally unchanged; any score/rank movement then reflects official size/efficiency;
- avoid changing ranking + index codec + latency simultaneously in the same probe if you want to learn what caused the movement;
- never choose a weird feature solely because one public leaderboard update moved upward—the private held-out topics are what matter at the end.

Maintain a table:

```text
date | git commit | nDCG | MAP | index bytes | efficiency | Dev Score | rank | major delta
```

---

# 25. Final first-place decision rule

When several candidates exist, rank them in this order:

1. robust private-generalization evidence from repeated topic CV;
2. estimated total leaderboard score, not nDCG alone;
3. low persisted size;
4. low query/build latency;
5. simplicity / oral-defense confidence as a tie-breaker.

A realistic winning target from the 29-Aug snapshot is:

```text
nDCG@10:       >= 0.755 robustly on public dev
MAP@10:        >= current, preferably ~0.019+
index size:    <= 18–19 MB if achievable losslessly
efficiency:    preserve >= current relative standing; aim for +0.07 or better
```

Do not treat these as guarantees: the class median and competitors will move, and final held-out topics can reorder systems.

---

# 26. Definition of done

Phase 2 is complete only when all of the following are true:

- [ ] Current 0.7314 baseline is reproducible from a clean checkout/build.
- [ ] Every Phase 2 optimization has a recorded experiment result, even if rejected.
- [ ] Stronger PRF (RM3/Bo1/adaptive) has been implemented and validated.
- [ ] Feedback deduplication has been tested.
- [ ] Persisted size has been aggressively reduced with ranking-invariant compression.
- [ ] Lead/early-document evidence has been tested with its byte cost included.
- [ ] At least QLD plus one DFR model has been tested as an independent lexical signal.
- [ ] A small LTR reranker has been tested only after independent signals exist.
- [ ] Compound-preserving analysis has been tested generically.
- [ ] SDM/real proximity has been tested with compact positional storage, not the old raw positional format.
- [ ] Extreme duplicate suppression has been tested conservatively.
- [ ] Corpus-derived acronym aliases have been tested or explicitly rejected after inspection.
- [ ] Exact WAND has been implemented/tested if query latency still matters.
- [ ] Numeric/CSR hot-path cleanup has been profiled and applied where useful.
- [ ] Final candidate beats the baseline under repeated held-out topic validation, not only full-dev tuning.
- [ ] Full conformance/unit/persistence suite passes.
- [ ] Fresh-process `build -> save -> load -> retrieve` passes.
- [ ] Peak memory fits comfortably under 8 GB.
- [ ] Final index size, build time and query latency are recorded.
- [ ] Final ablation table explains why every enabled component remains.
- [ ] AI-use disclosure and code provenance are updated.

---

# 27. Short version for the coding agent

If context gets tight, preserve this priority ordering:

```text
1. Freeze current 0.7314 system and build robust experiment harness.
2. Replace count*IDF equal-weight PRF with weighted RM3; also test Bo1.
3. Deduplicate feedback docs and make PRF strength query-adaptive.
4. Losslessly compress the 32.2 MB persisted index toward <=18–19 MB.
5. Add a 1-bit early-document/lead signal if its quality gain pays for bytes.
6. Add QLD + DPH/PL2 and exploit their independent ranking errors.
7. Train a tiny from-scratch linear reranker over only validated lexical features.
8. Add generic joined compound tokens for hyphen/slash biomedical forms.
9. Test real SDM ordered/unordered dependencies using compact/selective positions.
10. Test only very tight near-duplicate suppression and high-confidence acronym aliases.
11. Make the hot path numeric/CSR.
12. Implement exact WAND/BMW for latency.
13. Optimize build time last.
14. Ship only components that improve repeated-CV quality or total score after size/latency cost.
```

The core strategic observation is:

> **We do not need to beat the current #1 nDCG in isolation.** The present index is much larger than the full-marks region. If we remove that storage handicap, the quality gap required for first place becomes far smaller. The highest-probability route is therefore a stronger relevance-feedback/reranking stack **plus** aggressive lossless persistence compression, not another round of textbook BM25 parameter tuning.
