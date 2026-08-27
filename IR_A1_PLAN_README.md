# COL 7364/764 Assignment 1 — Sparse Retrieval: Concept Map + Implementation Plan

> **Purpose.** This README is a working design document for Assignment 1: build a correct, explainable, competitive sparse retrieval engine first, then optimize only where measurements justify it.
>
> **Coverage note.** The official 2026 weekly schedule currently lists: Documents (6 Aug), Retrieval (10 Aug), Retrieval (13 Aug), Evaluation (17 Aug), Evaluation (20 Aug), and Probabilistic Retrieval (22 Aug). The IITD `privateweb` PDF host is not retrievable from my web session right now, so Section 1 consolidates the 2026 slide material we have actually gone through in this chat, together with the official schedule, assignment specification, and starter repository. It is intended as a complete **A1-relevant concept map**, not a claim of word-for-word coverage of unseen slides.

---

## 1. Concepts and ideas from the lectures

### 1.1 What Information Retrieval is

**Information Retrieval (IR)** is about finding material—usually unstructured or semi-structured documents—that satisfies a user's **information need**.

Key distinctions:

- **Information need vs. query**
  - Information need = what the user really wants.
  - Query = the user's imperfect expression of that need.
  - Relevance should ultimately be judged against the information need, not merely literal query words.
- **IR vs. data retrieval**
  - Database/data retrieval typically answers precise predicates over a known schema.
  - IR deals with uncertain relevance over unstructured content.
- **Unstructured information**
  - The useful semantics are embedded in free-form text rather than clean fields such as `company=Apple`.
  - A retrieval system therefore needs a representation of the text.

**Views of retrieval discussed in the slides:**

- relevance-centric
- user-centric / interactive
- entity-centric
- time-centric
- fairness-centric
- performance-centric
- expert-centric
- generative retrieval / retrieval + LLMs

**Other IR tasks:**

- document categorization
- information filtering / spam filtering
- web and social search
- recommendations
- information extraction
- question answering and conversational IR
- mobile / vertical search
- bias, fairness, credibility, fake-news handling
- multimodal retrieval

**Historical progression:**

- manual/document indexing
- Boolean retrieval
- vector-space retrieval
- specialized commercial IR systems
- Web search
- TREC-style standardized evaluation
- link analysis and large-scale distributed indexing
- learning to rank
- neural representations
- conversational / generative / agentic retrieval

For A1, the important part is the classical sparse-retrieval branch: **documents → lexical representation → inverted index → ranking**.

---

### 1.2 Corpus, vocabulary, tokens, terms, and document representation

Terminology:

- **corpus / collection**: the complete set of documents being indexed
- **token**: an output unit of tokenization
- **term**: an indexed lexical unit
- **vocabulary / dictionary**: the set of terms known to the index
- **document representation**: the features used to represent a document for retrieval

A crucial design principle from the lectures is:

> **Index terms are defined by the system designer; an index term does not have to be a raw English word.**

Possible index terms include:

- words
- stems
- subwords
- numbers/ranges
- bi-grams / tri-grams
- special entity markers
- field/structural markers
- positional features

For A1, the safest starting point is **word/stem terms**, not BPE subwords.

---

### 1.3 Tokenization

#### Word tokenization

Classical sparse retrieval usually starts by splitting text into lexical words, then normalizing them.

A practical A1 analyzer can begin with the starter repository's semantics:

- lowercase
- retain alphanumeric tokens
- apply identical processing to documents and queries

The key invariant is:

> **The query analyzer must be identical to the index-time analyzer.**

If documents are stemmed but queries are not, lexical matching silently breaks.

#### Subword tokenization

The slides discuss why whole-word tokenization has an out-of-vocabulary problem and introduce:

- BPE
- WordPiece
- token learner vs. token segmenter
- fixed vocabularies
- stochastic tokenization
- tokenizer-free byte/character modeling
- learned/dynamic units

BPE learns frequent merges from a training corpus and applies those learned merges to test text.

For A1, BPE/WordPiece should be treated as **background**, not a default implementation choice. In an inverted index they can:

- enlarge postings lists because fragments occur in many words
- distort IDF statistics
- make ranking depend heavily on the BPE-training corpus
- increase the number of indexed token occurrences

The optimal tokenizer for a generative LM is not automatically the optimal lexical unit system for BM25.

---

### 1.4 Stopwords and Zipf's law

Natural-language word frequencies are heavily skewed. Very common terms such as `the`, `of`, `and` occur in a huge fraction of documents.

**Stopword removal can:**

- shrink the index
- reduce traversal of enormous postings lists
- reduce query latency

But removing stopwords can also destroy useful lexical information in queries such as names, quotations, or phrases.

BM25 does **not require** stopword removal for ranking quality because IDF naturally gives extremely common terms little weight. Therefore, for A1:

> **Treat stopword removal as an experiment, not a dogma.**

Compare at least:

- keep stopwords
- remove a standard stopword set

Measure:

- nDCG@10
- MAP@10
- index size
- query latency

---

### 1.5 Stemming and lemmatization

**Stemming** conflates morphological variants into a common stem:

- `play`, `playing`, `played` → related index term
- stem does not need to be a valid dictionary word

The slides discuss:

- inflection vs. derivation
- Porter stemmer
- more advanced stemmers
- lemmatization

**Lemmatization** uses more linguistic knowledge and attempts to recover a dictionary lemma; stemming is rougher but cheaper.

For A1, stemming is likely one of the most important preprocessing knobs because the assignment explicitly calls out stemming choices.

Recommended experiment:

- no stemming
- Porter/Snowball-style stemming

Do not assume stemming is always better; measure it on held-out development topics.

---

### 1.6 Sparse retrieval: the fundamental representation

Sparse retrieval represents documents and queries in a very large lexical vocabulary where each individual document activates only a small number of dimensions.

If the vocabulary has 500,000 terms but a document contains 300 distinct terms, almost all coordinates are zero—hence **sparse**.

Classical sparse retrieval is fundamentally:

`query terms → postings lists → candidate documents → lexical scoring → top-k`

Its strength is efficient exact/lexical matching. Its weakness is vocabulary mismatch:

- query: `automobile repair`
- document: `fix your car`

A basic sparse engine may not recognize the semantic equivalence unless lexical processing or query expansion bridges it.

---

### 1.7 Document-term matrix and inverted index

A document-term matrix conceptually stores:

- rows = documents
- columns = vocabulary terms
- entries = presence / TF / weight

It is mostly zero.

The **inverted view** reorganizes the same information around terms:

`term → documents containing the term`

An **inverted index** is not just one postings list. Logically it contains:

- term dictionary / lexicon
- one postings list per term
- document statistics
- collection statistics
- enough metadata to interpret the persisted index

A **posting** is one entry for one term in one document.

A **postings list** is the ordered set of postings for one term.

---

### 1.8 Postings payloads

The slides distinguish progressively richer postings:

1. **Boolean posting**
   - `doc_id`
2. **Scalar posting**
   - `doc_id + tf`
   - enough for VSM/BM25
3. **Positional posting**
   - `doc_id + tf + positions`
   - supports phrase/proximity operations

More payload gives more functionality but increases index size.

For the required A1 engine, the natural core posting is:

`(internal_doc_id, term_frequency)`

Positions should be optional and added only if a proximity feature later proves worth the index-size cost.

---

### 1.9 Boolean retrieval

Queries can be modeled using:

- intersection / AND
- union / OR
- negation / NOT

Because postings lists are sorted by doc ID:

- linear intersection: `O(l1 + l2)`
- for highly unequal list sizes, binary-search-based intersection can be useful
- union can also be performed by a linear merge

Implementation principle:

> For multi-term AND, process the shortest / rarest postings lists first.

Boolean retrieval is useful in A1 both because it is required and because it is a debugging oracle: if Boolean lookup cannot find the right documents, ranking is not the first problem to investigate.

---

### 1.10 Dictionary / lexicon organization

The dictionary maps a query term to its term metadata / postings location.

Designs discussed:

#### Hash dictionary

- average `O(1)` exact lookup
- natural during dynamic index construction
- poor prefix lookup
- collision handling required

#### Static vs. dynamic dictionaries

- index-build vocabulary is dynamic
- query-time vocabulary is static

This permits different data structures for construction and serving.

#### Perfect / minimal perfect hashing

- collision-free on a known static key set
- minimal perfect hashing uses exactly `n` slots for `n` keys
- advanced optimization; not necessary for A1 initially

#### Sorted dictionary

- binary-search lookup
- useful prefix locality
- enables blocking and front coding
- compact and simple for static serving

#### Blocking

Instead of one full pointer/offset per term:

- group `g` consecutive terms
- keep one block offset
- store variable lengths inline
- scan a small block after finding it

This trades metadata space for a bounded sequential scan.

#### Front coding

Sorted neighboring terms share prefixes. Front coding stores:

- an anchor/common prefix
- suffix metadata
- suffix bytes

It can be layered on top of blocked storage.

#### Tries / FSTs

Modern compact lexical structures that exploit shared prefixes/state.

**A1 recommendation:** use a simple sorted lexicon with offsets first. Front coding / MPH / FST only matter if dictionary space is actually a bottleneck.

---

### 1.11 Index construction

The slides show several construction strategies.

#### Simple two-pass in-memory inversion

Pass 1:

- compute document frequency per term
- know exact postings sizes

Pass 2:

- allocate exact regions
- fill postings

Benefit: no postings-allocation fragmentation.  
Cost: parse the entire collection twice and require the full index to fit in memory.

#### Blocked sort-based indexing (BSBI)

When the full intermediate index does not fit RAM:

- segment the corpus into blocks
- emit `(term_id, doc_id)` pairs
- sort each block in memory
- write a sorted run
- external multi-way merge the runs

Disk changes the problem because sequential I/O is much cheaper than arbitrary random I/O.

#### Single-pass in-memory inversion / SPIMI-style construction

- maintain a dynamic term dictionary
- append doc IDs directly to postings as documents are parsed
- when memory fills, sort the dictionary and flush a partial index
- merge partial indexes at the end

This avoids sorting one huge array of term-document pairs.

#### Modern dynamic indexing: immutable segments

For continuously changing corpora:

- new documents enter a RAM indexing buffer
- flush into small immutable disk segments
- query across segments
- background-merge segments into larger ones

This is relevant to real search engines, but A1's corpus is static, so immutable segment management is background knowledge rather than a required feature.

---

### 1.12 Why postings are naturally sorted

If documents are assigned increasing internal IDs and processed in that order, appending each document to a term's list yields:

`term → [d1, d4, d9, ...]`

already sorted.

This is useful for:

- Boolean merging
- d-gap compression
- skip / block operations
- compact on-disk layout

---

### 1.13 Compression

Postings dominate index size, so compression is much more important there than micro-optimizing the dictionary.

#### Lossless compression

The decoded postings must be exact.

#### d-gap / delta encoding

Instead of:

`100, 103, 104, 204`

store:

`100, 3, 1, 100`

The first value is simply the gap from zero; occasional large gaps are legal.

#### Variable-byte (VB / VInt)

- each byte carries 7 payload bits + 1 continuation/termination bit
- small integers use one byte
- larger integers use more bytes
- simple and byte-aligned
- not maximally bit-efficient for very small values, but fast/simple

#### Block bit packing

Instead of choosing a different byte count per integer:

- group many integers into a block
- choose one bit width for that block
- pack every value at that width

This recovers bit-level density while retaining a regular decoding structure.

#### FOR / PForDelta-style ideas

- one width per block
- handle large exceptions separately

#### Elias-Fano

- compact representation for monotone integer sequences
- also useful for skipping/select operations

#### SIMD codecs

- decode multiple packed integers per CPU instruction
- improve throughput

**A1 recommendation:** delta + varint is a very reasonable first compression scheme; block codecs are an optimization only if measurements justify them.

---

### 1.14 Skip pointers and ranked-retrieval pruning

#### Skip pointers

Allow traversal to jump ahead in long sorted postings lists.

They generally improve constants, not worst-case asymptotic complexity.

#### Block skipping

Organize postings into blocks and maintain compact skip metadata.

#### MaxScore / WAND / Block-Max WAND

For ranked retrieval, use score upper bounds to avoid evaluating candidates or blocks that cannot enter the current top-k.

Key principle:

> **Do not score work that can be proven irrelevant to the final top-k.**

These are important production techniques but not Phase-1 A1 requirements.

---

### 1.15 Extended Boolean / lexical queries

The slides discuss:

- phrase search
- wildcard/prefix search
- structural restrictions
- proximity operators

Supporting them requires extra index structure:

- positions
- bi-grams
- sorted vocabulary
- special field/structural terms

For A1, **proximity is the only one with a plausible competitive use**, because the assignment explicitly allows proximity/bigram signals in a custom scorer.

---

### 1.16 Drawbacks of pure Boolean retrieval

Boolean retrieval is binary:

- match
- no match

Problems:

- no graded ranking by textual evidence
- 100 occurrences can be treated the same as 1
- exact vocabulary mismatch
- user must formulate AND/OR logic
- too-strict queries miss relevant docs
- too-loose queries return too many docs

This motivates ranked retrieval.

---

### 1.17 TF, IDF, TF-IDF

#### Term Frequency (TF)

Evidence that a document discusses a query term.

Variants in the slides include:

- binary TF
- raw TF
- log-normalized TF
- doubly normalized TF

Log TF captures diminishing returns:

`0→1` occurrences matters much more than `100→101`.

#### Document Frequency and IDF

`df(t)` = number of documents containing `t`.

IDF captures statistical specificity:

`idf(t) ≈ log(N / df(t))`

Rare terms discriminate documents more strongly than ubiquitous terms.

#### TF-IDF

`weight(t,d) = TF(t,d) × IDF(t)`

A term receives a large document weight when it is:

- strong inside this document
- discriminative across the corpus

---

### 1.18 Vector-Space Model (VSM)

Documents and queries are represented as TF-IDF vectors.

Cosine similarity:

`sim(q,d) = (q · d) / (||q|| ||d||)`

The cosine denominator controls raw document-length / magnitude effects.

Important implementation consequence:

- query-document dot products can be accumulated only over postings of query terms
- document norms must represent the full document vector, not just matched query terms

The assignment permits a TF-IDF weighting scheme of your choice, but the scheme must be internally consistent and explainable.

---

### 1.19 Relevance judgments, TREC, and pooling

Evaluation requires a notion of ground truth: which documents are relevant to each query.

Exhaustively judging every document is infeasible for large collections.

**TREC depth pooling:**

- run several retrieval systems
- take the top `n` results from each
- union those documents
- humans judge the pool
- store judgments as qrels

Consequences:

- qrels can be incomplete
- an unjudged document is not logically the same thing as a known non-relevant document
- diverse pooling systems improve coverage

For A1 you do **not** build the qrels; they are provided.

---

### 1.20 Evaluation measures

The metrics that matter directly for A1 are:

#### Precision@k

Fraction of the top `k` results that are relevant.

#### Recall

Fraction of all relevant documents that were retrieved.

Useful conceptually, but A1 focuses on shallow ranked retrieval.

#### MRR

Reciprocal rank of the first relevant result, averaged over queries.

Strongly rewards getting at least one relevant item very early.

#### Average Precision / MAP@k

Rewards putting relevant documents early throughout the ranking.

A1 uses a depth-limited MAP@10 convention.

#### DCG / nDCG@k

Supports graded relevance and discounts relevant documents that occur lower in the ranking.

nDCG normalizes against the ideal ordering for that query.

**A1 design consequence:** a change is not "better" because it retrieves more related-looking documents somewhere. It is better primarily if it improves **top-10 ordering**, especially nDCG@10.

---

### 1.21 Probabilistic Retrieval and the Probability Ranking Principle

The Probability Ranking Principle says:

> Rank documents in decreasing estimated probability of relevance.

Target quantity:

`P(R=1 | d,q)`

The slides derive this using Bayes' rule and then consider posterior odds:

`P(R=1|d,q) / P(R=0|d,q)`

Why odds are useful:

- common normalization terms cancel
- evidence can be factored into term contributions
- logs convert products into additive scores

The basic probabilistic model initially represents a document as binary term-presence variables.

Although the probability of one high-dimensional document vector can be tiny, ranking depends on **relative likelihood / odds**, and implementations work in log/additive score space.

---

### 1.22 Cost-sensitive probabilistic decisions

The slides also model unequal error costs:

- cost of missing a relevant document
- cost of retrieving a non-relevant document

The decision threshold changes according to those costs.

Important distinction:

- relevance probability determines ordering
- constant global costs mainly change the retrieval cutoff, not the ordering

This is conceptually important but not a special A1 implementation requirement.

---

### 1.23 BM25

BM25 is the central required probabilistic scorer.

For each query term, BM25 combines:

1. **IDF / rarity**
2. **term-frequency saturation**
3. **document-length normalization**

Parameters:

- `k1`: controls TF saturation
- `b`: controls document-length normalization

Required implementation should follow the starter repository's formula, including its stated smoothed Robertson-Sparck Jones IDF.

Key intuition:

- 0→1 term occurrence is valuable
- repeated occurrences have diminishing returns
- a term appearing 5 times in a 100-word document is different evidence from 5 times in a 10,000-word document
- rare query terms generally contribute more

For A1, BM25 is the natural default final scorer before custom enhancements.

---

### 1.24 Which lecture concepts actually matter for A1?

**Core—implement correctly:**

- analyzer consistency
- inverted index
- dictionary + sorted postings
- `(doc_id, tf)`
- document length, `N`, `avgdl`, `df`
- Boolean AND/OR
- TF-IDF cosine VSM
- BM25
- persistence
- qrels and evaluation metrics

**Tune experimentally:**

- stemming
- stopword removal
- TF-IDF weighting variant
- `k1`, `b`
- query-term coverage
- optional proximity

**Useful engineering if measurements demand it:**

- internal integer doc IDs
- compact sorted lexicon
- delta/varint postings
- mmap / contiguous storage
- block-oriented scoring
- top-k heap
- skip / WAND-style pruning

**Background only for the first submission:**

- BPE/WordPiece
- minimal perfect hashing
- front-coded/FST lexicons
- BSBI/SPIMI if the C++ index already fits RAM
- dynamic immutable segments
- PForDelta/Elias-Fano/SIMD codecs
- wildcard/structural query support

---

## 2. Full implementation plan for a strong retrieval engine

### 2.1 Review of the proposed Claude plan

The proposed plan is **directionally good**, especially:

- build a real inverted index first
- keep preprocessing configurable
- map string doc IDs to compact integers
- avoid persisting raw document text
- implement required Boolean/VSM/BM25 before custom scoring
- tune `k1` and `b`
- leave major optimization until ranking is correct
- treat the local `rank_bm25` run as a sanity check, not the grading target

I would change the following points.

#### Change 1 — Make C++ the core from day one

Do **not** build the engine in Python and rewrite it later.

Keep the required Python signatures only as a thin adapter:

`build_index(...) → C++`
`load_index(...) → C++`
`retrieve(...) → C++`

Use pybind11/Cython or another permitted compiled-extension boundary.

Benefits:

- compact postings
- predictable memory layout
- fast scoring
- no second implementation/rewrite
- natural binary persistence
- expected advantage on efficiency/index-size scoring

#### Change 2 — Separate "design the persistent format now" from "optimize compression now"

Claude is right that persistence should not be an afterthought.

But do not let varint/compression delay the first correct engine.

From day one, define a versioned binary file layout and a clean codec interface. The first backend can be simple fixed-width binary if necessary. Upgrade postings to delta+varint after end-to-end correctness is green.

#### Change 3 — Do not precompute every BM25 IDF unless measurement says it helps

BM25 needs IDF for only the query terms.

Computing:

`idf = f(N, df)`

is extremely cheap.

A full-vocabulary IDF cache:

- consumes RAM
- increases load work
- gives little benefit for short queries

Compute IDF on demand and optionally memoize touched terms.

#### Change 4 — Do not assume field-aware boosting is available

The starter corpus interface is effectively:

`{"doc_id": ..., "text": ...}`

There are no guaranteed `title`, `abstract`, etc. fields in the submission API.

Do not build a TREC-COVID-specific field model unless the released corpus format explicitly exposes reliable structure through `text`.

#### Change 5 — Do not assume the private evaluation uses a different corpus

Design for the published corpus format and unseen topics. Avoid query-specific logic and domain hard-coding, but do not waste time engineering a universal multi-corpus framework unless the spec requires it.

The main generalization problem is **unseen held-out topics**.

#### Change 6 — Add an internal validation split before aggressive tuning

The assignment explicitly warns about public-dev overfitting.

Do not choose every decision using one dev score.

Use repeated topic splits / K-fold cross-validation over released topics:

- tune on folds
- validate on unseen folds
- inspect per-query variance
- prefer changes that improve robustly, not changes driven by one query

#### Change 7 — Prioritize lecture-aligned custom signals before exotic ones

Before PRF or BM25 variants, test:

- analyzer choices
- BM25 tuning
- query-term coverage bonus
- BM25 + VSM blend
- proximity / phrase evidence if positions are worth their size cost

These are easy to explain in the oral defense and directly connected to the course material.

---

### 2.2 Target architecture

Keep the repository's required Python files and signatures, but move the real work underneath them.

Suggested layout:

```text
submission/
    retrieve.py              # thin required interface only
    indexer.py               # thin adapter / compatibility layer
    boolean_vsm.py           # thin adapter
    bm25.py                  # thin adapter
    custom_scorer.py         # thin adapter

    cpp/
        analyzer.{h,cc}
        index_builder.{h,cc}
        index_reader.{h,cc}
        postings_codec.{h,cc}
        boolean.{h,cc}
        vsm.{h,cc}
        bm25.{h,cc}
        scorer.{h,cc}
        bindings.cc
```

Python should not contain performance-critical postings/scoring logic.

---

### 2.3 Phase 0 — Freeze the interface and get CI green immediately

Before ranking work:

- clone/fork the starter repository
- run `scripts/smoke_test.sh`
- read `docs/SUBMISSION_INTERFACE.md`
- build a minimal compiled extension during Docker image build
- make the required Python entrypoints call through to C++
- preserve the exact required signatures
- verify build and query phases work in separate processes

**Checkpoint:** trivial baseline still passes the smoke test through the C++ bridge.

This protects you against an interface disaster later.

---

### 2.4 Phase 1 — Analyzer + compact in-memory index

#### Analyzer

One shared function must be used by both indexing and querying.

Start with:

- ASCII/lowercase normalization compatible with starter semantics
- alphanumeric tokenization
- configurable stopword removal
- configurable stemming

Persist analyzer configuration in index metadata.

Do not start with BPE/subword tokenization.

#### Internal document IDs

Map external string doc IDs once:

`external doc_id ↔ uint32_t internal_id`

Benefits:

- postings use compact integers
- sorting/compression are natural
- scoring arrays can be indexed directly
- strings are stored once, not repeated in every posting

#### Construction-time structures

Reasonable C++ first implementation:

```cpp
struct Posting {
    uint32_t doc;
    uint32_t tf;
};

unordered_map<string, uint32_t> term_to_id;
vector<vector<Posting>> postings;
vector<uint32_t> doc_len;
vector<string> external_doc_ids;
```

Process documents in increasing internal ID order.

Within each document, aggregate term frequency before appending so each term has at most one posting for that document.

Because docs are processed in ID order, each postings vector is naturally sorted.

#### Collection statistics

Maintain:

- `N`
- `doc_len[d]`
- total token count
- `avgdl`
- `df(term)` = postings-list length
- optionally collection frequency if later features need it

Do **not** persist raw document text unless a later feature proves it necessary.

#### Memory checkpoint

Measure actual peak RSS on the full corpus.

If the compact C++ builder comfortably fits inside the 8 GB grading limit, stay in-memory.

Only if it does not fit, switch construction to SPIMI-style block flushing / merging.

Do not implement external indexing merely because it appeared in the lecture.

---

### 2.5 Phase 2 — Persistent index format

Design a versioned format rather than serializing C++ objects blindly.

A clean first layout:

```text
index_dir/
    metadata.bin
    lexicon.bin
    term_meta.bin
    postings.bin
    doc_lengths.bin
    docids.bin
```

#### `metadata.bin`

Store:

- format magic/version
- `N`
- vocabulary size
- `avgdl`
- analyzer flags
- codec identifier

#### `docids.bin`

Store external doc-ID strings once plus an offsets table.

#### `doc_lengths.bin`

Packed `uint32_t` lengths.

#### `lexicon.bin`

Sorted term strings, preferably contiguous.

Simplest strong first design:

- concatenated term bytes
- per-term offset/length in `term_meta`

Do not front-code unless dictionary space is shown to matter.

#### `term_meta.bin`

For each sorted term:

- lexicon offset/length
- postings byte offset
- postings byte length / count
- `df`
- optional extra statistics

#### `postings.bin`

For every term, one contiguous postings region.

Version A for earliest correctness:

- packed fixed-width `(uint32 doc_id, uint32 tf)`

Version B for index-size optimization:

- delta-encoded sorted doc IDs
- varint/VByte doc gaps
- varint TFs

Keep the codec behind one abstraction so Version A → B does not change retrieval logic.

---

### 2.6 Phase 3 — Query-time loading

Recommended serving layout:

**RAM:**

- metadata
- term metadata
- doc lengths
- external doc-ID map
- optionally lexicon bytes

**mmap / contiguous file access:**

- postings file

This lets the OS page cache pull only needed postings regions and avoids rebuilding millions of heap objects during `load_index()`.

For dictionary lookup, begin with:

- sorted lexicon
- binary search

A hash lookup table can be constructed at load time later if profiling shows lexicon lookup matters. For normal short queries, postings/scoring will dominate.

---

### 2.7 Phase 4 — Boolean retrieval

Implement on sorted postings.

#### AND

- tokenize/normalize query
- ignore OOV terms appropriately
- fetch postings
- sort query terms by increasing `df`
- intersect rarest first with two-pointer linear merge

#### OR

- merge sorted postings while deduplicating
- for many query terms, use a small k-way merge if useful

Unit-test against hand-built toy postings.

This is both a required component and a strong index-correctness test.

---

### 2.8 Phase 5 — TF-IDF cosine VSM

Pick one explicit TF-IDF scheme and document it.

A defensible starting point:

- document TF: `1 + log(tf)`
- IDF: `log(N / df)` or the chosen allowed smoothed variant
- query TF handled consistently

#### Document norms

Cosine needs full-document norms.

Option A:

- compute norms at `load_index()` from the loaded postings
- keep `float norm[N]` in RAM

Option B, if load time becomes excessive:

- precompute and persist norms
- cost is roughly one float per document

Because VSM is required but likely not the final scorer, start with A.

#### Query scoring

Do not iterate over all documents.

For each query term:

- walk only its postings list
- accumulate TF-IDF dot-product contribution for touched documents

Then divide touched docs by:

`query_norm × doc_norm[d]`

Return top-k.

---

### 2.9 Phase 6 — BM25 baseline, implemented exactly

Implement the starter repository's BM25 formula first, not a personal variant.

Use its stated:

- smoothed Robertson-Sparck Jones IDF
- `k1`
- `b`
- document length
- `avgdl`

#### Efficient accumulator

A strong simple C++ pattern:

```cpp
vector<float> score(N, 0.0f);
vector<uint32_t> touched;
```

When a doc receives its first contribution:

- push its ID into `touched`

After the query:

- inspect only `touched`
- use a min-heap of size `k`
- clear only touched score slots

This avoids an `unordered_map<doc,float>` in the hot loop and avoids clearing/scanning the entire corpus.

#### IDF

Compute IDF per query term from `(N, df)`.

Do not precompute the whole vocabulary unless profiling shows a measurable gain.

#### OOV terms

Skip terms that have no postings.

If every analyzed query term is OOV, returning an empty ranking is cleaner than inventing unrelated documents.

**Checkpoint:** BM25 is correct on hand-computed toy examples and clearly beats the trivial baseline.

---

### 2.10 Phase 7 — Full-corpus correctness before tuning

Run:

- full corpus download script
- full build
- harness on released queries/qrels
- local reference generation

Record:

- nDCG@10
- MAP@10
- MRR
- P@k
- build time
- load time
- mean query latency
- persisted index size
- peak RAM

Do not begin custom scoring until these numbers are reproducible.

---

### 2.11 Phase 8 — Robust tuning, not dev-set chasing

Create an experiment runner outside the submission hot path.

#### First tune analyzer choices

Evaluate combinations such as:

- no stemming + keep stopwords
- stemming + keep stopwords
- no stemming + remove stopwords
- stemming + remove stopwords

Do not change ten things at once.

#### Then tune BM25

Use a coarse-to-fine grid.

Example coarse region:

- `k1`: roughly `0.6 … 2.2`
- `b`: `0 … 1`

Then refine around robust high-performing regions.

#### Use topic-level cross-validation

Do not optimize every decision directly on the full released qrels.

Use repeated folds:

- tune on K-1 folds
- test on the held fold
- rotate
- track mean and variance

Choose settings that improve across folds.

#### Optimize for the actual target

Primary criterion:

- nDCG@10

Secondary:

- MAP@10

Do not sacrifice a meaningful nDCG gain merely to shave tiny amounts of latency early.

---

### 2.12 Phase 9 — Competitive ranking features, in priority order

Add one feature at a time and keep an ablation table.

#### A. Query-term coverage / coordination bonus

BM25 can rank a document that matches one very rare query term above a document matching most query terms.

Test a small bonus based on:

- number of distinct query terms matched
- fraction of non-stopword query terms matched
- optional requirement/boost for full conjunction on short queries

This reuses Boolean evidence and costs almost nothing.

#### B. BM25 + VSM blend

The signals are related but not identical.

Do not add raw scores blindly because their scales differ.

Possible approach:

- compute BM25 and cosine candidate scores
- normalize each per query
- tune `alpha` in:

`final = alpha * BM25_norm + (1-alpha) * VSM_norm`

Keep only if cross-validation shows consistent improvement.

#### C. Proximity / phrase bonus

This is the most lecture-aligned structural enhancement.

Possible workflow:

1. build an experimental positional index
2. for multi-term queries, measure minimum pairwise/span distance
3. add a small proximity bonus

Tradeoff:

- potentially better nDCG
- much larger index
- more build/query work

Only keep positions if the quality gain outweighs the index-size/latency penalty.

#### D. Bigram overlap

Alternative to full positions:

- index selected lexical bigrams
- reward exact adjacent query bigrams

Simpler scoring but can blow up the vocabulary/postings.

Compare against positions rather than keeping both blindly.

#### E. BM25 variants

Only after the standard BM25 system is stable:

- BM25+
- BM25L
- other length-normalization tweaks

These belong in `custom_scorer`, not in the required BM25 implementation.

#### F. Pseudo-relevance feedback / query expansion

Late-stage only.

It can help vocabulary mismatch, but it has:

- query-latency cost
- topic drift risk
- high overfitting risk

Use only signals derived from your own index and only if repeated cross-validation shows robust benefit.

Do not use pretrained LMs/embeddings.

---

### 2.13 Phase 10 — Efficiency and index-size optimization

Do this after ranking quality is solid.

Priority order:

#### 1. Internal integer IDs

Should already be done.

#### 2. Contiguous postings + mmap

Should already be designed.

#### 3. Delta + varint postings

Very good cost/benefit.

Measure:

- bytes/posting
- decode throughput
- total index size

#### 4. Query-term ordering

For intersections and conjunctive filtering, shortest postings first.

#### 5. Dense score accumulator + touched list

Avoid hash-map scoring overhead.

#### 6. Top-k heap

Do not fully sort thousands/millions of candidate scores when `k=10`.

#### 7. Avoid decoding irrelevant data

Store doc/freq/positions separately if positional features are enabled so BM25-only scoring does not decode positions.

#### 8. Block compression

Only if varint is not good enough:

- bit packing
- FOR/PFor-style block codecs

#### 9. Skip/WAND/Block-Max

Only if profiling shows scoring too many candidates dominates query time.

#### 10. Dictionary compression

Front coding / MPH only if the dictionary is a meaningful fraction of persisted size or RAM. Usually postings are the first target.

---

### 2.14 Phase 11 — Error analysis

For every candidate final system, inspect several bad queries.

For each query record:

- raw query
- analyzed query
- top-10 results
- relevance labels
- per-term `df` / IDF
- matched term count
- BM25 contributions
- document lengths
- proximity signal if enabled

Classify failure:

- stemming error
- stopword issue
- OOV / vocabulary mismatch
- rare-term domination
- long-document normalization problem
- query-term coverage issue
- phrase/proximity issue
- qrel incompleteness / ambiguous relevance

Use this analysis to choose the *next* feature rather than adding arbitrary heuristics.

---

### 2.15 Phase 12 — Generalization discipline

Avoid:

- query-ID-specific logic
- hardcoded known queries
- domain-specific stopword lists without evidence
- hardcoded TREC-COVID/Robust04 fields not present in the API
- tuning a heuristic because one dev query improved dramatically
- repeatedly using the public leaderboard as the only validation set

Prefer:

- small number of interpretable parameters
- cross-query validation
- ablation tables
- robust gains across folds
- features tied to general sparse-retrieval principles

---

### 2.16 Phase 13 — Final entry selection

Select the final scorer using this order:

1. must pass all conformance/correctness tests
2. must be deterministic
3. maximize robust held-out-style nDCG@10
4. use MAP@10 as secondary evidence
5. among similar-quality systems, prefer lower latency/index size
6. prefer the simpler system if a complex feature gives only noise-level gains

Do not optimize the 10% index-size component at the expense of a material top-10 relevance loss.

---

### 2.17 Phase 14 — Report and submission hygiene

Keep experiment results from the beginning so the report is mostly assembly, not archaeology.

Required/report-critical items:

- indexing design choices
- stopword/stemming decisions
- compression/persistence choices
- Boolean/VSM vs. BM25 comparison table
- `k1`/`b` search methodology
- nDCG@10 sweep plot
- 3–5 poor-query error analyses
- final scorer/blend description
- AI-use disclosure
- code provenance statement
- deterministic reproduction instructions

Before final submission:

- `scripts/smoke_test.sh`
- Docker build
- Docker run with network disabled if practical
- fresh-process build/load test
- validate no duplicate doc IDs in retrieval output
- validate `<= k`
- validate descending numeric scores
- clean ZIP/repository structure exactly as required

---

### 2.18 Recommended execution order

#### Milestone A — Unbreakable interface

- C++ bridge works
- smoke test green
- build/load persistence proven

#### Milestone B — Correct classical engine

- analyzer
- inverted index
- Boolean
- VSM
- exact BM25
- full-corpus run

#### Milestone C — Strong quality

- preprocessing experiments
- `k1`/`b` cross-validated tuning
- error analysis
- query coverage / blend
- optional proximity

#### Milestone D — Strong systems score

- compact binary persistence
- delta+varint
- mmap
- dense accumulator
- heap top-k
- only then advanced block/pruning optimizations

#### Milestone E — Submission

- freeze configuration
- rerun all tests
- report
- disclosure/provenance
- Docker/conformance verification

---

### 2.19 Concrete "do not over-engineer yet" list

Do **not** implement these before a correct BM25 full-corpus run exists:

- BPE/WordPiece
- FST dictionary
- minimal perfect hashing
- dynamic immutable segments
- SIMD codecs
- Elias-Fano
- PForDelta
- WAND / Block-Max WAND
- elaborate query expansion
- custom field model

They are useful lecture concepts, but they are not prerequisites for a strong first A1 submission.

---

### 2.20 Final recommended baseline architecture

If we had to freeze a strong, explainable architecture now:

```text
RAW JSONL CORPUS
      |
      v
C++ ANALYZER
(lowercase + lexical tokenize + configurable stopwords/stemming)
      |
      v
INTERNAL DOC IDs
      |
      v
IN-MEMORY C++ INDEX BUILDER
term -> sorted vector<(doc_id, tf)>
      |
      v
VERSIONED BINARY PERSISTENCE
sorted lexicon + term metadata + doc lengths + doc-id map
+ contiguous delta/varint postings
      |
      v
QUERY-TIME LOAD
small metadata in RAM + postings mmap
      |
      v
QUERY ANALYZER
(same configuration)
      |
      +----> Boolean AND/OR
      |
      +----> TF-IDF cosine VSM
      |
      +----> BM25
                  |
                  v
         dense touched-doc accumulator
                  |
                  v
             top-k heap
                  |
                  v
        optional robust custom signals
       (coverage / blend / proximity)
                  |
                  v
          ranked external doc IDs
```

This architecture uses the lecture ideas that actually buy something for this assignment while leaving advanced production-search machinery behind clean abstraction boundaries.
