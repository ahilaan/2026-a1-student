# COL 7364/764 Assignment 1 — Final Memory / Persisted-Index Reduction Pass

> **Audience:** Claude Code working on the current competition/generalized codebase.
>
> **Primary objective:** reduce the persisted index size materially **without changing ranking quality** and with minimal or no query-latency regression.
>
> This pass is intentionally narrow. Ranking work is frozen unless a memory change accidentally exposes a correctness bug.
>
> **Target:** save at least **2.0 MB**, ideally **2.5–3.0 MB**, from the current ~14.94 MB private-evaluator index-equivalent size / ~16.89 MB local TREC control, while preserving the current competition ranking and efficiency advantage.

---

# 0. Strategic context

The current leaderboard economics make memory worth attacking again.

Current approximate class median index size:

```text
~16.85 MB
```

Therefore:

```text
median / 2 ≈ 8.43 MB
```

The size score remains in its linear region until roughly half the class median.

That means every byte saved still translates directly into leaderboard score.

Approximate score slope in the current region:

\[
\Delta SizeScore
\approx
\frac{0.1}{1.5 \cdot Median}\Delta Bytes
\]

At median ≈ 16.85 MB:

```text
1.0 MB saved  ≈ +0.00396 score
1.5 MB saved  ≈ +0.00593
2.0 MB saved  ≈ +0.00791
2.5 MB saved  ≈ +0.00989
3.0 MB saved  ≈ +0.01187
```

So a 2–3 MB reduction is absolutely material.

However:

> **Do not trade away ranking quality for memory.**

The current competition ranker is more valuable than a slightly smaller but weaker index.

---

# 1. Current systems baseline

Freeze the current competition branch before any memory-format changes.

Record:

```text
git commit
branch
ranking_sha256
index SHA256
persisted index bytes
build time
load time
query mean / median / p95
peak RSS build
peak RSS load/query
test count
clean-room status
```

Current rough local TREC systems envelope:

```text
index ≈ 16.89 MB
build ≈ 5 s
query ≈ 2.2–2.4 ms
```

The hidden/private evaluator has reported a smaller persisted index around:

```text
~14.94 MB
```

Do not assume the local and hidden corpora are identical.

All compression decisions must be evaluated both:

```text
1. locally on the canonical TREC control
2. structurally on the actual persisted-format code path
```

---

# 2. Non-negotiable correctness constraints

Every accepted memory optimization must preserve:

```text
same analyzed tokens
same document IDs
same postings semantics
same tf values
same df/cf values
same doc lengths
same first-pass rankings
same final top-10 rankings
same nDCG/MAP
```

Preferred:

```text
ranking_sha256 exactly unchanged
```

If serialized bytes change, index SHA naturally changes.

But retrieval output should remain byte-identical wherever deterministic.

---

# 3. No ranking changes in this pass

Do not modify:

```text
BM25 k1/b
PRF2*
adaptive RM3
fusion weights
RRF c/depth
query analyzer
stemming
feedback depth
```

Memory work only.

If a memory optimization requires changing ranking semantics, reject it.

---

# 4. First task — build a byte-level persisted-index census

Before changing anything, produce an exact breakdown of the current serialized index.

Create:

```text
scripts/memory/index_size_census.py
```

or equivalent.

The census must report:

```text
total bytes
```

and as much of the following as the format permits:

```text
1. file/container headers
2. lexicon / term strings
3. lexicon metadata
4. term -> postings offsets
5. posting-list headers
6. block headers
7. doc-gap payload
8. tf payload
9. tf-exception payload
10. df/cf metadata
11. document lengths
12. external document-ID mapping
13. forward / CSR metadata if persisted
14. padding/alignment
15. checksums/version tags
16. miscellaneous
```

If fields are interleaved and cannot be measured directly, instrument the writer to accumulate byte counters.

Do not estimate if exact counters can be added.

---

# 5. Required frequency-distribution census

Also report the structure of posting lists:

```text
# terms with df = 1
# terms with df = 2
# terms with df = 3
# terms with df = 4–7
# terms with df = 8–15
# terms with df = 16–31
# terms with df = 32–127
# terms with df >= 128
```

And:

```text
total postings in each bucket
average bytes/list in each bucket
average bytes/posting in each bucket
```

This is essential because rare-term list overhead may dominate the next savings opportunity.

---

# 6. Required metadata census

Report:

```text
vocabulary size
# documents
max doc length
mean doc length
max df
max cf
max posting byte offset
max external doc-ID length
mean external doc-ID length
```

Then determine the minimum integer widths actually required for:

```text
doc lengths
df
cf
offsets
block counts
term-string lengths
doc-ID lengths
```

---

# 7. PHASE A — wrapper compression ceiling experiment

This is the first real experiment because it is cheap.

Take the **exact current index file** and compress it externally with:

```text
gzip
bz2
xz/lzma
```

Test at least:

```text
gzip level 6
gzip level 9

bz2 level 9

lzma/xz preset 3
lzma/xz preset 6
lzma/xz preset 9
```

Record:

```text
compressed bytes
compression time
decompression time
compression ratio
peak decompression RSS
```

Use the exact persisted artifact, not a reconstructed proxy.

---

# 8. Critical scorer-format verification

Before adopting whole-file compression, verify exactly how the assignment grader measures persisted size.

Specifically determine whether:

```text
build_index()
```

may emit a compressed file which:

```text
load_index()
```

decompresses into memory.

The important question is:

> Does the evaluator count only the on-disk persisted artifact after build_index, or does it count temporary decompressed files too?

Do not assume.

Read the assignment/spec/tests and current harness.

If temporary decompression to disk would be counted or violate expectations, do not do it.

Preferred:

```text
compressed persisted file on disk
-> decompress directly into RAM
-> parse from memory
```

No temporary uncompressed file.

---

# 9. Whole-file compression acceptance criteria

A wrapper compressor is attractive if:

```text
saving >= 1.0 MB
load overhead modest
query latency unchanged after load
peak RSS safe
implementation simple
stdlib only
```

Preferred order:

```text
gzip
bz2
lzma
```

is NOT the required preference.

Choose by measured score tradeoff.

Expected behavior:

```text
gzip:
    fastest, weakest compression

bz2:
    moderate

lzma:
    strongest compression, slower decompression
```

The index is small enough that even LZMA load overhead may be acceptable if loading is not part of the efficiency score or remains small.

Measure, do not speculate.

---

# 10. Important implementation rule for wrapper compression

If whole-file compression is adopted:

```text
build_index:
    serialize current binary format to memory or streaming compressor
    write only compressed artifact

load_index:
    read compressed artifact
    decompress to RAM buffer
    parse existing binary format from RAM
```

Do not maintain both:

```text
index.bin
index.bin.gz
```

because the scorer may count both.

Persist exactly one canonical artifact.

---

# 11. PHASE B — tiny posting-list specialization

If wrapper compression alone does not meet the 2–3 MB target, inspect rare posting lists.

Current general codec may pay nontrivial overhead for:

```text
df = 1
df = 2
df = 3
```

Implement specialized encodings.

Suggested:

```text
TYPE_SINGLETON
TYPE_TINY
TYPE_GENERAL
```

---

# 12. Singleton encoding

For `df = 1`, avoid general block metadata.

Persist only what is strictly necessary:

```text
docid / docgap
tf
possibly cf if not derivable
```

Avoid:

```text
block count
bit width
exception count
tf mask
generic codec header
```

Target overhead:

```text
1 small type/tag
+ varint doc id/gap
+ compact tf
```

If tf=1, encode that fact implicitly if possible.

---

# 13. Tiny-list encoding

For:

```text
df = 2..N
```

where `N` might be:

```text
3
4
7
8
```

test a simple varbyte/packed-inline encoding against the current PFor/block representation.

Do not guess the threshold.

For every candidate threshold:

```text
N ∈ {2,3,4,7,8,15}
```

calculate exact total index bytes.

Choose the threshold based on actual serialized bytes.

---

# 14. Tiny-list benchmark

For each threshold report:

```text
index bytes saved
decode ns/list
query latency
build time
```

Because rare lists are frequently query terms, decoding must remain cheap.

A simpler tiny-list codec may actually be faster than the current generic block parser.

---

# 15. PHASE C — remove redundant metadata

Audit every persisted field.

For each field answer:

```text
Is it required?
Can it be derived?
Can it be reconstructed during load?
Can it be inferred from adjacent offsets?
Can it be stored once globally instead of per term?
```

Examples:

### Posting byte length

If currently persisted:

```text
offset[i]
length[i]
```

and terms are serialized consecutively, use:

```text
length[i] = offset[i+1] - offset[i]
```

with one sentinel final offset.

Potential saving:

```text
4 or 8 bytes per vocabulary term
```

which can be very large.

---

# 16. Offset compression

If term offsets are currently fixed-width:

```text
uint64
```

or:

```text
uint32
```

test:

```text
delta offsets
varint encoded lengths
group-varint
```

Since posting-list lengths are much smaller than absolute offsets, storing lengths may compress better.

But keep lookup O(1) or near-O(1).

Possible design:

```text
checkpoint every 64 terms
+
varint deltas inside block
```

Do not introduce expensive sequential scans for term lookup.

---

# 17. df/cf redundancy audit

Check whether `df` is already implied by:

```text
posting codec header
posting count
block metadata
```

If so, avoid storing it twice.

Same for `cf`.

If `cf` is only needed for:

```text
RM3/Bo1/DFR/etc.
```

and must remain available, keep it.

Do not remove collection statistics required by ranking.

---

# 18. Header compaction

Audit:

```text
version
flags
counts
offsets
padding
alignment
```

Use the smallest widths that are guaranteed safe.

Avoid C/C++ raw struct serialization if padding is being persisted.

Prefer explicit byte writes.

Report:

```text
header bytes before
header bytes after
```

---

# 19. PHASE D — document-length compression

Check:

```text
max doc length
```

If:

```text
max_dl <= 65535
```

then `uint16` may suffice.

For `N` documents, moving:

```text
uint32 -> uint16
```

saves:

\[
2N
\]

bytes.

For ~170k docs:

```text
~340 KB
```

Potentially worthwhile.

---

# 20. If doc lengths exceed uint16

Do not truncate.

Consider:

```text
varint doc lengths
```

or:

```text
uint16 common path
+ sparse overflow table
```

Example:

```text
store uint16 min(dl,65535)
overflow vector for rare long docs
```

Only if exact lengths are preserved.

---

# 21. PHASE E — external doc-ID mapping compression

Audit the persisted mapping from internal doc IDs to original external IDs.

Report:

```text
total bytes
mean bytes/doc
max bytes/doc
character alphabet
prefix/common-pattern statistics
```

Potential methods:

```text
length-prefixed concatenation
front coding
numeric parsing
base-N packing
delta coding of numeric suffixes
block-prefix coding
entropy compression
```

Use the simplest format that saves meaningful bytes.

---

# 22. Numeric external IDs

If IDs follow patterns like:

```text
DOC12345
123456
prefix + digits
```

store:

```text
small prefix dictionary
+
integer suffix
```

Do not persist repeated prefixes verbatim.

But only do this if IDs actually follow stable patterns.

No dataset-specific assumptions.

---

# 23. Block front-coding for external IDs

If IDs share prefixes:

```text
checkpoint full ID every K docs
subsequent IDs:
    common-prefix length
    suffix bytes
```

Test:

```text
K ∈ {8,16,32}
```

Need O(K) worst-case decode only during final result formatting, which is tiny for top-10.

This is an excellent place to trade a few CPU instructions for bytes.

---

# 24. PHASE F — lexicon-string compression

If term strings remain a significant fraction of the index, audit the dictionary.

Possible methods:

```text
front coding
block front coding
minimal per-term length encoding
shared prefix
sorted lexicon delta
```

The lexicon is sorted, so prefix compression should work well.

If already front-coded, inspect:

```text
block size
restart interval
prefix-length encoding width
suffix-length encoding width
```

Try small threshold changes only if the byte census says lexicon remains large.

---

# 25. Lexicon lookup constraint

Do not turn term lookup into a linear scan.

Acceptable:

```text
block-level binary search
restart every K terms
decode within block
```

Typical:

```text
K = 8,16,32
```

Measure query analysis/lookup overhead.

---

# 26. PHASE G — tf payload compaction

The current implementation already omits tf masks when all `tf=1`.

Still audit:

```text
% postings with tf=1
% lists where all tf=1
% tf exceptions
distribution of tf values
```

Potential additional encodings:

```text
implicit tf=1
1-bit / 2-bit small tf packing
sparse exception list
varint only for tf>small threshold
```

Do not complicate this if the tf payload is already small.

---

# 27. Sparse tf exceptions

If a block is mostly:

```text
tf=1
```

store:

```text
exception positions
exception values
```

rather than one value per posting.

The current code may already do a version of this.

Measure whether there is any remaining leverage.

---

# 28. PHASE H — posting-gap codec audit

Current general postings use compressed gap encoding / PForDelta-like packing.

Do not replace it wholesale without evidence.

First report by df bucket:

```text
current bytes/posting
gap entropy estimate
exception rate
bit width
```

Then compare only a small set:

```text
current codec
varbyte
Rice/Golomb
Elias-Fano for very high-df lists
```

---

# 29. Adaptive codec policy

If different codecs win on different list densities, use:

```text
tiny-inline for tiny lists
current PFor for medium lists
optional Elias-Fano / Rice for huge lists
```

Persist a minimal codec tag.

Do not support 7 codecs.

Maximum recommended production types:

```text
3
```

unless the byte win is compelling.

---

# 30. Elias-Fano caution

Elias-Fano is attractive for monotone posting IDs at high df.

But:

```text
implementation complexity
branch behavior
decode overhead
random access details
```

make it lower priority.

Only pursue if the census shows high-df postings occupy a large fraction of bytes and current codec is clearly suboptimal.

---

# 31. PHASE I — section-wise entropy compression

Whole-file LZMA may harm load time more than necessary.

A hybrid alternative:

```text
postings.bin        current codec, unwrapped
metadata.bin.xz     entropy-compressed
docids.bin.xz
lexicon.bin.xz
```

or one container with individually compressed sections.

This can preserve fast mmap/random-access postings while compressing cold metadata aggressively.

---

# 32. Hot vs cold sections

Classify sections:

### Hot at query time

```text
term lookup
posting data
doc lengths
df/cf
```

### Cold / load-only

```text
external doc IDs
some lexicon blobs
metadata tables
```

Prefer stronger compression on cold sections.

---

# 33. Mmap interaction

If the current engine relies on mmap, whole-file compression prevents direct mmap of the inner format.

Measure:

```text
current mmap load/query
vs
compressed->RAM load/query
```

Do not assume mmap is mandatory.

For a ~15 MB index, RAM decompression may be completely fine.

But benchmark.

---

# 34. Build-time impact

Compression can increase build time.

Current build is only ~5 s.

Allow some increase if size gain is large.

Suggested bands:

```text
+0–1 s:
    free

+1–3 s:
    acceptable for >=1 MB saving

+3–8 s:
    acceptable only for >=2 MB saving

>8 s:
    review carefully
```

Assignment score may or may not directly reward build time, but operational robustness still matters.

---

# 35. Load-time impact

Measure separately from query latency.

If the assignment evaluator times:

```text
load_index()
```

as part of efficiency, load overhead matters directly.

If it times only retrieval after load, load overhead matters less.

Read the harness and document what is measured.

Do not guess.

---

# 36. Query-time hard guardrail

Current competition latency is roughly:

```text
~2.2–2.4 ms/query
```

Because efficiency is currently a major advantage, preserve it.

Preferred:

```text
<= +0.2 ms
```

Review:

```text
+0.2 to +0.5 ms
```

Reject unless size saving is substantial:

```text
> +0.5 ms
```

for pure memory work.

---

# 37. Ranking-equivalence test

For every format candidate:

```text
build canonical TREC index
load in fresh process
retrieve all 50 topics
compare:
    doc IDs
    scores where deterministic
    final run file
    nDCG/MAP
```

Preferred:

```text
run file byte-identical
ranking_sha256 unchanged
```

---

# 38. Clean-room requirement

Every accepted candidate must pass:

```text
Ubuntu-like clean environment
Python 3.12.3
GCC/G++ 13.3
fresh build
fresh index
fresh load
fresh retrieve
```

No local cache dependence.

---

# 39. No research leakage into submission archive

Research scripts/logs:

```text
scripts/memory/
MEMORY_REDUCTION_LOG.md
tmp/
runs/memory/
```

must remain excluded from the final assignment ZIP if not needed at runtime.

Only production code/artifacts required by the assignment should remain.

---

# 40. Required experiment order

Run exactly this order.

### Checkpoint A — census

1. freeze baseline
2. exact section-byte census
3. posting-list df histogram
4. metadata-width audit

### Checkpoint B — generic compression ceiling

5. gzip
6. bz2
7. lzma presets
8. decompression/load benchmarks

### Checkpoint C — easy structural savings

9. singleton/tiny lists
10. redundant metadata removal
11. offset compaction
12. doc-length packing
13. external doc-ID compression

### Checkpoint D — dictionary/tf

14. lexicon block tuning
15. tf payload audit
16. sparse tf exceptions only if useful

### Checkpoint E — advanced postings

17. codec-by-df experiments
18. Elias-Fano/Rice only if justified

### Checkpoint F — combine

19. combine only independent winners
20. remeasure exact total bytes
21. full systems benchmark
22. clean-room validation

---

# 41. Stop rules

Stop if:

```text
total saving >= 2.5 MB
and
ranking unchanged
and
query latency remains essentially unchanged
```

Do not keep optimizing for another 100 KB.

Also stop if:

```text
easy methods save <0.5 MB total
```

and the remaining options require a dangerous rewrite of the postings core.

Ranking quality remains the primary assignment lever.

---

# 42. Do not overfit compression to TREC document IDs

No codec may rely on:

```text
specific TREC-COVID doc-ID syntax
specific corpus ordering
specific vocabulary
```

All formats must work on arbitrary English corpora under assignment requirements.

---

# 43. Persisted-size accounting

For every candidate report **actual files emitted by build_index**.

Example:

```text
index.meta
index.postings
index.lexicon
```

Total:

\[
Size = \sum_i bytes(file_i)
\]

Do not report only the largest file.

If a compressed wrapper creates auxiliary files, include them.

---

# 44. Candidate score economics

For each candidate calculate:

```text
bytes saved
estimated size-score gain
query latency delta
build delta
```

Use the current class median when available.

Example:

```text
Candidate X:
    save = 1.8 MB
    estimated score gain ≈ +0.0071
    query latency = +0.03 ms
    build = +0.8 s
```

This makes the production decision explicit.

---

# 45. Required result table

Create:

| Candidate | Index bytes | Saving | Est. score gain | Build s | Load s | Mean q ms | p95 ms | Ranking identical? |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| baseline | | | | | | | | |
| gzip-9 | | | | | | | | |
| bz2-9 | | | | | | | | |
| lzma-6 | | | | | | | | |
| lzma-9 | | | | | | | | |
| tiny lists | | | | | | | | |
| metadata compact | | | | | | | | |
| doclen compact | | | | | | | | |
| docid compact | | | | | | | | |
| best combined | | | | | | | | |

---

# 46. Required byte-census table

Create:

| Section | Baseline bytes | Optimized bytes | Saving | % total baseline |
|---|---:|---:|---:|---:|
| lexicon strings | | | | |
| lexicon metadata | | | | |
| posting headers | | | | |
| doc gaps | | | | |
| tf | | | | |
| offsets | | | | |
| doc lengths | | | | |
| external IDs | | | | |
| other | | | | |
| **total** | | | | |

This is mandatory.

---

# 47. Required histogram table

Create:

| df bucket | # terms | # postings | total bytes | bytes/list | bytes/posting |
|---|---:|---:|---:|---:|---:|
| 1 | | | | | |
| 2 | | | | | |
| 3 | | | | | |
| 4–7 | | | | | |
| 8–15 | | | | | |
| 16–31 | | | | | |
| 32–127 | | | | | |
| 128+ | | | | | |

Use this to justify tiny-list specialization.

---

# 48. Compression layering

Be careful when combining custom integer compression with generic entropy compression.

Generic compression may find less redundancy after aggressive packing.

Therefore measure:

```text
baseline + gzip
baseline + lzma
tiny-lists + gzip
tiny-lists + lzma
metadata-compact + lzma
full structural winner + lzma
```

Do not assume savings add linearly.

---

# 49. Prefer simpler combination if sizes are close

If:

```text
complex codec stack = 12.10 MB
simple LZMA wrapper = 12.25 MB
```

prefer the simple wrapper unless load/latency is materially worse.

150 KB is not worth a fragile custom format.

---

# 50. Error handling

Compressed-index load must detect:

```text
truncated file
corrupt header
wrong version
decompression failure
invalid section lengths
```

Fail clearly.

Do not silently continue with partial data.

---

# 51. Versioning

If serialization format changes, bump:

```text
INDEX_FORMAT_VERSION
```

Maintain one clean current decoder.

Do not accumulate legacy decoders unless needed for tests.

---

# 52. Memory usage during decompression

If using whole-file compression:

avoid:

```text
compressed bytes
+
full decompressed copy
+
second parsed copy
```

if possible.

Preferred:

```text
read compressed stream
decompress into final backing buffer
parse views into that buffer
```

Peak RSS is not a concern at 15 MB scale, but clean design matters.

---

# 53. Potential strongest combinations

The likely high-EV candidates are:

### Option A

```text
current binary
+ whole-file gzip/lzma
```

Simplest.

### Option B

```text
tiny-list specialization
+ metadata removal
+ doclen compaction
+ gzip
```

Likely fast.

### Option C

```text
tiny-list specialization
+ metadata/doc-ID compression
+ lzma wrapper
```

Maximum size reduction.

Do not jump to Option C before measuring A/B.

---

# 54. What not to do

Do not:

```text
drop tf
drop df/cf
quantize doc lengths
truncate postings
remove terms
prune low-df terms
prune high-df terms
change stemming
change analyzer
change ranking
```

Those are quality changes, not lossless compression.

This pass is **lossless only**.

---

# 55. No lossy pruning

Even if pruning:

```text
rare terms
stopwords
high-df postings
```

could save bytes, it can alter ranking.

Do not do it in this pass.

If later considered, it belongs in a separate quality/memory tradeoff experiment.

---

# 56. Testing scope

At minimum:

```text
unit tests
full TREC canonical test
Quora build/load/retrieve smoke test
Touché build/load/retrieve smoke test
```

Large corpora matter because a compact format can expose integer-width bugs.

---

# 57. Integer-overflow audit

When shrinking widths, explicitly test:

```text
max doc count
max posting offset
max cf
max dl
max string length
```

Never rely on current TREC values if assignment hidden corpus can be larger.

Use either:

```text
safe fixed width
```

or:

```text
varint
```

where future bounds are unknown.

---

# 58. Final production decision rubric

Choose the candidate maximizing:

```text
score gain from bytes
-
meaningful efficiency regression
-
implementation risk
```

Preferred:

```text
>=2 MB saving
ranking identical
query latency <= current +0.2 ms
build/load acceptable
simple decoder
```

If only 1–1.5 MB is achievable cheaply, still consider shipping it.

Every 1 MB matters in the current scoring region.

---

# 59. Required artifact

Create:

```text
MEMORY_REDUCTION_LOG.md
```

with:

```text
A. baseline
B. exact byte census
C. df/list histogram
D. generic compression ceiling
E. tiny-list codec
F. metadata/offset compaction
G. doc-length compaction
H. external doc-ID compression
I. lexicon/tf audit
J. advanced posting codec experiments
K. best combined candidate
L. score-economics table
M. systems benchmark
N. clean-room verification
O. production decision
```

---

# 60. Experiment classifications

Every experiment must be marked:

```text
GENUINE IMPROVEMENT
GENUINE NEGATIVE
INCONCLUSIVE
IMPLEMENTATION BUG
SHIP
```

Do not keep half-working experimental codecs enabled.

---

# 61. First concrete instruction to Claude

Start with this exact sequence:

```text
1. Freeze current competition ranking and systems metrics.
2. Instrument the serializer to produce an exact byte census.
3. Produce df-bucket/list-overhead statistics.
4. Compress the untouched current index with gzip-9, bz2-9, lzma-6, lzma-9.
5. Report sizes + decompression/load times BEFORE changing the format.
6. If generic compression saves >=2 MB with acceptable load/latency, prototype the wrapper first.
7. Otherwise attack singleton/tiny posting-list overhead and redundant metadata.
8. Re-run generic compression after every structural winner.
9. Stop once >=2.5 MB total saving is achieved with unchanged rankings and negligible query regression.
```

---

# 62. Final directive

The goal is not to invent the fanciest compression format.

The goal is:

> **buy leaderboard score with lossless bytes at minimal engineering risk.**

The current ranking system is valuable and must remain untouched.

Treat every persisted byte as having direct score value, but prefer:

```text
simple
lossless
portable
deterministic
fast-to-load
```

solutions.

The best possible outcome is:

```text
same nDCG
same MAP
same query efficiency
same build behavior
2–3 MB smaller persisted index
```

If that is achieved:

> **stop immediately and ship it.**
