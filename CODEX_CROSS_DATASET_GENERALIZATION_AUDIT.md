# COL 7364/764 Assignment 1 — Cross-Dataset Generalization Audit & Robust Retrieval Endgame

> **Audience:** Codex High mode working directly inside the current `codex-audit` branch.
>
> **Primary objective:** determine whether the current first-place system is overfit to TREC-COVID, identify *which assumptions* fail under dataset shift, and make the ranking stack robust across very different sparse-retrieval datasets **without materially sacrificing TREC-COVID quality, index size, build time, or query latency**.
>
> **Do not treat this as another open-ended leaderboard tuning exercise.** The current system is strong and should remain the frozen reference until a change proves robust under the protocol below.

---

# 0. Current frozen system

The current shipped system is approximately:

```text
ranking:
    BM25
      -> PRF2
      -> corrected RM3
      -> 2-arm reciprocal-rank fusion
      -> top 10

quality on local TREC-COVID dev:
    nDCG@10 ≈ 0.7501
    MAP@10  ≈ 0.0195
    P@10    ≈ 0.822

systems:
    persisted index ≈ 16.89 MB
    mean query latency ≈ 2.2 ms
    build time ≈ 5 s
```

Important architectural facts:

- PRF2 and RM3 share the first-pass BM25, feedback scan, and re-score pool.
- Forward index is CSR.
- Query-time weight lookup uses dense generation-stamped arrays.
- Persisted postings use the current compact v4/v5-style block codec:
  - block-packed doc gaps;
  - cross-block first-doc deltas;
  - PForDelta-style gap patching where profitable;
  - special treatment for `tf=1`;
  - sparse TF exceptions where profitable;
  - front-coded vocabulary;
  - compact document lengths;
  - packed external document IDs.
- Index build uses deterministic parallel workers and build-time stemming memoization.
- Rankings are deterministic and fresh-load/full-corpus equivalence is already tested.

**Tag or commit the exact starting point before changing anything.**

Recommended tag:

```bash
git tag generalization-baseline-0.7501
```

Record:

```text
git commit
nDCG@10
MAP@10
P@10
index bytes
build seconds
load seconds
mean/p50/p95 query ms
ranking SHA256
peak RSS during build
peak RSS after load
```

---

# 1. Why this audit exists

The public leaderboard changed dramatically between evaluation rounds.

The current system is first overall because the systems components are extremely strong, but several submissions have higher raw nDCG on the newer evaluation.

The main concern is therefore **ranking generalization**, not implementation quality.

The current feedback stack makes an important statistical assumption:

> The initial BM25 top-ranked documents are sufficiently representative of the true relevant set that pseudo-relevance feedback is beneficial.

That assumption is especially friendly on TREC-COVID:

```text
TREC-COVID:
    ~171k documents
    only 50 queries
    extremely dense relevance judgments / many relevant documents per query
```

A feedback set of 60 documents can contain a substantial coherent relevant cluster.

This may fail on datasets with:

- only 1–5 relevant documents per query;
- ambiguous short queries;
- heterogeneous corpora;
- multi-faceted relevance;
- relevant documents that use several different vocabularies;
- an initially wrong but lexically coherent BM25 cluster;
- entity/code/product identifiers where the current analyzer loses structure.

The systems optimizations are largely ranking-invariant and should generalize mechanically.

The ranking stack is the part that must be stress-tested.

---

# 2. Non-negotiable rules for Codex

1. **Freeze the existing TREC-COVID configuration.**
   Do not retune it before the zero-shot transfer experiment.

2. **No dataset-name conditionals.**
   Never write logic such as:

   ```python
   if dataset == "scifact":
       feedback_docs = 10
   ```

   Any adaptive behavior must depend only on observable query/retrieval statistics available at query time.

3. **No query-ID hardcoding or qrel-derived runtime features.**

4. **External qrels may be used for diagnosis and offline training/evaluation only.**

5. **Do not add an external retrieval/search library to the submitted runtime.**
   `ir_datasets` may be used by research/conversion scripts only.

6. **Do not change the persisted index format merely to support the research harness unless a final robust feature requires it.**

7. **Preserve the current systems envelope.**
   A ranking improvement is not automatically acceptable if it destroys the systems advantage.

8. **Do not optimize each dataset independently.**
   That would merely replace TREC-COVID overfitting with BEIR overfitting.

9. **Use dataset-level held-out validation.**
   Generalization means a policy tuned on several domains should survive an unseen domain.

10. **Every accepted change must be explainable in the viva.**

---

# 3. Dataset suite

Use heterogeneous public sparse-retrieval datasets from BEIR / `ir_datasets`.

The suite is deliberately selected to stress different assumptions.

## Tier 0 — Control

### TREC-COVID

Purpose:

- preserve the current known distribution;
- verify zero regression;
- dense-relevance feedback-friendly control.

Approximate profile:

```text
docs:       ~171k
queries:    50
rel/query:  extremely high (~493 relevant docs/query in BEIR summary)
domain:     biomedical / COVID scientific literature
```

This is the dataset the current system was effectively designed around.

---

# 4. Tier 1 — Mandatory adversarial datasets

These are the highest-value generalization tests.

## 4.1 SciFact — sparse relevance while staying scientific

Dataset identifier:

```text
beir/scifact/test
```

Approximate profile:

```text
docs:       ~5.2k
queries:    300
rel/query:  ~1.1
domain:     scientific claims / evidence
```

Why it matters:

- same broad scientific language family as TREC-COVID;
- **radically lower relevance density**;
- isolates PRF relevance-density dependence from pure domain shift.

If PRF2/RM3 work on TREC-COVID but fail here, the problem is likely not "biomedical vocabulary"; it is likely feedback contamination.

This is one of the most important datasets in the audit.

---

## 4.2 ArguAna — essentially one relevant document

Dataset identifier:

```text
beir/arguana
```

Approximate profile:

```text
docs:       ~8.7k
queries:    ~1.4k
rel/query:  ~1.0
domain:     argument retrieval
```

Why it matters:

- extreme sparse-relevance regime;
- pseudo-feedback can easily be dominated by nonrelevant but coherent documents;
- queries/documents can be lexically long and semantically nuanced;
- excellent stress test for PRF drift.

Expected adversarial mechanism:

```text
BM25 finds one useful document
+
many coherent but wrong documents
        ↓
PRF learns vocabulary of the wrong cluster
        ↓
original useful signal is diluted
```

---

## 4.3 FiQA-2018 — domain shift + sparse QA relevance

Dataset identifier:

```text
beir/fiqa/test
```

Approximate profile:

```text
docs:       ~57k
queries:    ~648
rel/query:  ~2.6
domain:     finance / question answering
```

Why it matters:

- non-biomedical domain;
- sparse relevance;
- query style differs strongly from TREC-COVID;
- useful test of whether tuned BM25/PRF parameters transfer.

---

## 4.4 CQADupStack — technical text / punctuation / identifiers

Do **not** initially run every CQADupStack subcollection.

Choose 1–2 representative subsets available through `ir_datasets`, preferably one programming-heavy subset such as:

```text
beir/cqadupstack/android
```

and/or another software/programming subset.

Why it matters:

- short technical questions;
- sparse duplicate relevance;
- punctuation, version numbers, APIs, package names, code-ish terms;
- stresses the current alphanumeric + Porter analyzer;
- tests whether exact lexical identifiers matter more than stemming/feedback.

Do not infer that a failure here means the ranker alone is bad; decompose analyzer failure vs feedback failure.

---

# 5. Tier 2 — Strongly recommended datasets

## 5.1 NFCorpus — biomedical but much lower relevance density

Dataset identifier:

```text
beir/nfcorpus/test
```

Approximate profile:

```text
docs:       ~3.6k
queries:    323
rel/query:  ~38
domain:     biomedical / nutrition
```

Why it matters:

- same broad domain as TREC-COVID;
- relevance density is far lower than TREC-COVID but far higher than SciFact;
- creates a useful relevance-density ladder:

TREC-COVID → NFCorpus → SciFact.

This helps identify whether the optimal feedback depth tracks relevance density.

---

## 5.2 Quora — paraphrase retrieval

Dataset identifier:

```text
beir/quora/test
```

Approximate profile:

```text
docs:       ~523k
queries:    ~10k
rel/query:  ~1.6
domain:     general questions / duplicates
```

Why it matters:

- short natural-language questions;
- paraphrase mismatch;
- sparse relevance;
- realistic case where pure term-frequency expansion can drift.

For iteration speed, support deterministic query subsampling during development, but run the final frozen candidate on the complete available test set.

---

## 5.3 SCIDOCS — scientific but non-topical relevance

Dataset identifier:

```text
beir/scidocs
```

Approximate profile:

```text
docs:       ~25k
queries:    ~1k
rel/query:  ~5
domain:     scientific documents / citation-related relevance
```

Why it matters:

- scientific language remains;
- relevance relation is less "same topic vocabulary" than TREC-COVID;
- useful test of whether PRF simply rewards topical lexical coherence.

---

## 5.4 Touché-2020 v2 — argumentative, multi-faceted retrieval

Dataset identifier:

```text
beir/webis-touche2020/v2
```

Approximate profile:

```text
docs:       ~383k
queries:    49
relevance:  tens of relevant/judged docs per query
domain:     argument retrieval
```

Why it matters:

- very different query intent;
- multi-faceted arguments;
- useful test for "feedback collapses onto one facet".

---

# 6. Tier 3 — Optional scale / entity stress tests

Only run these after the mandatory suite works.

Possible datasets:

```text
beir/dbpedia-entity
beir/fever
beir/climate-fever
beir/msmarco
```

These are much larger.

Use them to answer systems questions:

- does dense accumulation remain competitive?
- does the stemming memo remain memory-safe?
- does the whole-file / parallel build strategy scale?
- does peak RSS remain under the assignment's 8 GB evaluator limit?

Do **not** spend the first half of the audit downloading 5–9 million document corpora.

---

# 7. Build a dataset conversion harness

Create a research-only converter, for example:

```text
scripts/generalization/
    export_beir_dataset.py
    run_transfer_suite.py
    analyze_transfer.py
    tune_robust_policy.py
    stress_systems.py
```

Output structure:

```text
data/generalization/<dataset>/
    corpus.jsonl
    queries.tsv
    qrels.txt
    meta.json
```

Convert to the same format the assignment engine already understands.

Example corpus line:

```json
{"doc_id":"...", "text":"..."}
```

Do not silently discard useful source fields.

For BEIR title+text corpora, construct document text deterministically as:

```text
title + ". " + text
```

when title exists.

Record this policy in `meta.json`.

For each dataset, record:

```json
{
  "ir_datasets_id": "...",
  "num_docs": 0,
  "num_queries": 0,
  "num_qrels": 0,
  "mean_relevant_per_query": 0.0,
  "median_relevant_per_query": 0.0,
  "mean_doc_tokens": 0.0,
  "mean_query_tokens": 0.0
}
```

Do not include downloaded external corpora in the final assignment ZIP.

---

# 8. PHASE A — zero-retune transfer experiment

This is the single most important experiment.

## 8.1 Freeze all current parameters

Run exactly the submitted values for:

```text
BM25
PRF2
corrected RM3
PRF2 ⊕ RM3 final fusion
```

No per-dataset tuning.

No changing:

```text
k1
b
feedback depth
expansion term count
support thresholds
RM3 smoothing
RRF constants
RRF arm weights
```

## 8.2 Run every mandatory dataset

For each dataset record:

```text
BM25:
    nDCG@10
    MAP@10
    P@10
    MRR@10

PRF2:
    same metrics

RM3:
    same metrics

Fusion:
    same metrics
```

The key statistic is:

\[
\Delta_{fusion}(D)
=
nDCG@10(fusion,D)
-
nDCG@10(BM25,D)
\]

Also calculate:

\[
\Delta_{PRF2}(D)
\]

\[
\Delta_{RM3}(D)
\]

Do the same for MAP@10.

## 8.3 Produce the primary transfer table

Required output:

| Dataset | Rel/query | BM25 | PRF2 | RM3 | Fusion | Fusion − BM25 |
|---|---:|---:|---:|---:|---:|---:|
| TREC-COVID | | | | | | |
| NFCorpus | | | | | | |
| SciFact | | | | | | |
| ArguAna | | | | | | |
| FiQA | | | | | | |
| CQADupStack subset | | | | | | |
| SCIDOCS | | | | | | |
| Touché | | | | | | |

Do **not** summarize the audit with only macro-average nDCG.

We specifically care about negative transfer.

---

# 9. How to determine if we are actually overfit

Classify the submitted ranking stack using the following criteria.

## GOOD TRANSFER

Example:

```text
TREC-COVID: +0.08 vs BM25
NFCorpus:   +0.04
SciFact:    +0.01
ArguAna:    +0.00
FiQA:       +0.02
```

Interpretation:

> Feedback advantage weakens under sparse relevance but generally does not harm retrieval.

This is robust.

## MODERATE OVERFIT

Example:

```text
TREC-COVID: +0.08
NFCorpus:   +0.02
SciFact:    -0.01
ArguAna:    -0.03
FiQA:       +0.00
```

Interpretation:

> PRF is useful in dense/coherent collections but becomes risky when relevance is sparse.

We should add a robust fallback policy.

## SEVERE OVERFIT

Example:

```text
TREC-COVID: +0.08
most other datasets: -0.03 to -0.10
```

Interpretation:

> The current fusion architecture is specifically exploiting TREC-COVID's feedback-friendly relevance structure.

A generalization layer is justified.

---

# 10. PHASE B — diagnose *why* feedback fails

Do not jump directly into parameter tuning.

For each query collect diagnostic features.

## 10.1 Pre-retrieval features

Available before retrieval:

```text
query token count
distinct query token count
mean query IDF
max query IDF
min query IDF
IDF variance
fraction stopwords removed
fraction numeric tokens
fraction OOV terms
query term DF statistics
```

## 10.2 First-pass retrieval confidence

From BM25 top results:

```text
top1 score
top5 mean
top10 mean
top1 - top2
top1 - top10
top10 score variance
score coefficient of variation
score entropy after normalization
NQC-style normalized query commitment statistic
```

NQC-style feature:

```text
std(top-k scores) / abs(collection/query-score normalization)
```

Implement carefully and document the exact version used.

The intuition:

> A sharply separated top set is more likely to be trustworthy than a flat uncertain ranking.

## 10.3 Feedback-set coherence

For the top F feedback docs:

```text
mean pairwise term-vector similarity
mean Jaccard overlap of top terms
feedback vocabulary entropy
fraction of feedback terms seen in >= 20%, 40%, 60% of docs
top expansion term dominance
PRF2/RM3 expansion-term overlap
PRF2/RM3 expansion-weight rank correlation
```

## 10.4 Query-drift features

After expansion:

```text
original query mass / total query mass
fraction expansion terms absent from original query
mean IDF expansion vs original
max expansion dominance
KL(expanded_model || original_model)
JS divergence if numerically safer
```

For PRF2, construct a normalized pseudo-distribution solely for diagnostic purposes if necessary.

## 10.5 Cross-arm disagreement

The current system benefits when PRF2 and RM3 make complementary mistakes.

Measure:

```text
top10 overlap
top50 overlap
RBO / rank overlap
Kendall-like overlap on common docs
top1 agreement
top10 fused contribution balance
```

Hypothesis:

> If both arms agree strongly, fusion is safe but may add little.
> If they disagree moderately, fusion may correct errors.
> If they disagree extremely and first-pass confidence is weak, at least one arm may be drifting.

---

# 11. Offline diagnostic use of qrels

For analysis only, compute:

```text
BM25 top-F relevant fraction
BM25 top-F judged-relevant count
first relevant rank
relevant docs in top 5/10/20/60
PRF2 helped vs hurt
RM3 helped vs hurt
fusion helped vs hurt
```

These qrel-derived quantities are **labels**, never runtime features.

Use them to answer questions such as:

- Does fusion gain correlate with initial top-F relevance?
- Does PRF failure increase when relevant-per-query is low?
- Is the real predictor top-10 precision rather than global relevance density?
- Does high PRF2/RM3 disagreement predict failure?
- Does feedback entropy predict drift?
- Does query length matter?
- Does domain matter after controlling for relevance density?

Generate plots and correlation tables.

---

# 12. PHASE C — robust generalization strategies

Only implement these after the zero-shot audit identifies a real failure mode.

The goal is **not to beat every dataset individually**.

The goal is:

> Keep the current TREC-COVID quality while preventing catastrophic negative transfer.

---

# 13. Strategy 1 — BM25 safety arm in the final fusion

Current:

```text
PRF2 ⊕ RM3
```

Test:

```text
BM25 ⊕ PRF2 ⊕ RM3
```

with a deliberately conservative BM25 weight.

Why this may help:

- BM25 has no pseudo-feedback drift;
- when both PRF arms chase the same wrong cluster, BM25 preserves original-query evidence;
- rank fusion avoids raw-score calibration.

Do not simply give equal weight.

Test a tiny global grid such as:

```text
BM25 arm weight: {0.1, 0.2, 0.3, 0.5}
```

but choose any final value using dataset-level held-out validation, not TREC-COVID alone.

Systems constraint:

- reuse the already-computed first-pass BM25 ranking;
- this should add essentially zero posting traversal cost;
- no persisted-index cost.

This is a particularly attractive robustness mechanism.

---

# 14. Strategy 2 — confidence-gated feedback

Possible actions:

```text
HIGH confidence:
    PRF2 ⊕ RM3

MEDIUM confidence:
    BM25 ⊕ PRF2 ⊕ RM3
    or lower feedback interpolation

LOW confidence:
    BM25 only
    or strongly BM25-weighted fusion
```

The gate may use only qrel-free runtime features such as:

```text
BM25 score separation
NQC-style confidence
feedback-set coherence
PRF2/RM3 disagreement
expansion drift
```

Keep the gate very low-capacity.

Acceptable forms:

```text
one threshold
two thresholds
tiny linear logistic rule
small hand-interpretable decision tree
```

Do not train a deep model.

---

# 15. Strategy 3 — adaptive feedback depth

Current feedback depth may be excellent for dense TREC-COVID and too large for sparse relevance.

Test a small menu:

```text
F ∈ {5, 10, 20, 40, 60}
```

Do not select F from dataset identity.

Possible runtime policy:

```text
if top scores fall sharply:
    use smaller, high-confidence feedback set

if top region remains coherent and confidence stays high:
    use larger feedback set
```

Evaluate whether smaller F prevents ArguAna/SciFact drift without hurting TREC-COVID.

---

# 16. Strategy 4 — adaptive original-query preservation

When feedback is uncertain, increase the influence of the original query.

Possible signal:

```text
feedback drift
PRF2/RM3 disagreement
first-pass confidence
```

Conceptually:

\[
q' = \alpha q + (1-\alpha) q_{feedback}
\]

where:

```text
high confidence  -> smaller alpha
low confidence   -> alpha closer to 1
```

This should be available independently for RM3 and the heuristic PRF arm.

Do not create dozens of free parameters.

---

# 17. Strategy 5 — expansion-term trust filtering

When the feedback model drifts, remove expansion terms that are not strongly supported.

Candidate generic trust criteria:

```text
minimum fraction of feedback docs containing the term
high IDF but not pathological one-document rarity
PRF2/RM3 agreement on the term
term appears in high-ranked rather than only low-ranked feedback docs
```

A particularly promising conservative option:

```text
core expansion:
    terms supported by both PRF2 and RM3

exploratory expansion:
    terms supported by only one arm, downweighted
```

Do not revisit the previously rejected pure-consensus model as a standalone replacement; use consensus only as a trust signal.

---

# 18. Strategy 6 — limit correlated failure

The current fusion works because PRF2 and RM3 errors are complementary on TREC-COVID.

Explicitly detect cases where they fail together.

Potential proxy:

```text
both arms move far away from BM25
+
both arms agree strongly with each other
+
first-pass confidence is weak
```

This is precisely the dangerous case:

> two feedback models reinforce the same wrong pseudo-relevant cluster.

In that case, inject BM25 more strongly.

---

# 19. Dataset-level generalization protocol

This is critical.

Do not choose a policy using all datasets and then report the same datasets as evidence.

Use **leave-one-dataset-out** validation.

Suppose mandatory datasets are:

```text
TREC-COVID
NFCorpus
SciFact
ArguAna
FiQA
CQADupStack
SCIDOCS
Touché
```

For each held-out dataset D:

```text
train/select policy using all other datasets
freeze policy
evaluate on D
```

Record:

```text
held-out delta nDCG vs BM25
held-out delta MAP vs BM25
held-out delta vs current fixed fusion
```

The unit of generalization is the **dataset/domain**, not random query folds pooled across domains.

Randomly mixing queries from all datasets into train/test would leak domain characteristics and overstate robustness.

---

# 20. Protect TREC-COVID explicitly

TREC-COVID remains competitively important.

A generalization change should not be accepted merely because macro-average BEIR improves.

Recommended guardrails:

```text
TREC-COVID nDCG@10 loss <= 0.003 absolute
TREC-COVID MAP@10 loss  <= 0.0005 absolute
```

Prefer:

```text
no measurable TREC-COVID loss
```

If a robust policy costs `0.010` TREC nDCG to gain small improvements elsewhere, reject it.

The point is to add safety, not replace the successful system.

---

# 21. Robust objective

Absolute nDCG values are not directly comparable across datasets.

Use deltas to the same BM25 baseline.

For dataset D:

\[
g_D = nDCG@10(system,D) - nDCG@10(BM25,D)
\]

Report:

```text
mean gain
median gain
worst gain
number of datasets with positive gain
number with negative gain
largest regression
```

A useful robust selection objective is conceptually:

\[
Objective
=
mean_D(g_D)
-
\lambda \cdot |min(0, min_D(g_D))|
\]

Do not over-focus on the exact lambda.

The main decision rule should remain interpretable:

> Prefer a slightly smaller average improvement if it substantially reduces worst-domain negative transfer.

---

# 22. Required comparison table for every candidate policy

| Dataset | BM25 | Current fusion | Candidate | Current−BM25 | Candidate−BM25 | Candidate−Current |
|---|---:|---:|---:|---:|---:|---:|
| TREC-COVID | | | | | | |
| NFCorpus | | | | | | |
| SciFact | | | | | | |
| ArguAna | | | | | | |
| FiQA | | | | | | |
| CQADupStack | | | | | | |
| SCIDOCS | | | | | | |
| Touché | | | | | | |

Also report MAP@10 separately.

---

# 23. Systems invariants

Any generalized ranking path must preserve the engineering advantage.

## 23.1 Persisted size

Current target:

```text
<= current ~16.9 MB on TREC-COVID
```

A small metadata increase may be acceptable only if the feature gives a robust ranking win, but prefer **zero persisted-byte changes**.

Most proposed generalization features can be computed from:

```text
existing postings
BM25 scores
feedback terms
existing forward index
temporary query-time statistics
```

Therefore they should require no new persisted structures.

## 23.2 Query latency

Current TREC-COVID mean:

```text
~2.2 ms
```

Guardrail:

```text
preferred: <= 2.5 ms
hard review threshold: > 2.7 ms
```

Benchmark at least 30 repetitions and report:

```text
mean
median
p95
```

Do not accept single-run timing claims.

## 23.3 Build time

Current:

```text
~5 s on local TREC-COVID setup
```

Generalization logic should primarily affect query time, not build.

Avoid adding corpus-wide persisted statistics unless demonstrably necessary.

## 23.4 Peak memory

Measure:

```text
build peak RSS
loaded-index RSS
peak query RSS
```

Especially test on the larger mandatory corpora.

---

# 24. Systems scaling audit across datasets

Do not only evaluate ranking.

For each dataset record:

```text
docs
raw corpus bytes
unique terms
total postings
persisted index bytes
bytes/document
bytes/posting
build seconds
docs indexed/sec
load seconds
mean query ms
p95 query ms
loaded RSS
```

This tells us whether the "production-grade" engineering itself transfers.

Examples of potential adversarial systems behavior:

### Huge vocabulary

Technical/web corpora can reduce stemming-cache hit rate and enlarge the dictionary.

### High-frequency terms

Dense posting lists may make a skipping algorithm preferable at large scale.

### Millions of docs

The current sequential accumulator may cease to beat WAND/MaxScore once the corpus is large enough.

### Large raw corpus

Whole-file corpus ingestion plus worker-local state can create peak-RSS problems even when index size is excellent.

Do not modify the submitted architecture merely because one optional multi-million-doc dataset stresses it; first quantify the problem.

---

# 25. Analyzer-specific audit

Current tokenization/stemming is likely optimized for ordinary English prose.

Create diagnostics for:

```text
hyphenated tokens
version numbers
acronyms
programming identifiers
mixed alphanumeric tokens
short symbols lost by tokenization
```

Especially inspect CQADupStack.

Examples:

```text
C++
C#
node.js
python3.12
B.1.1.7
IL-6
p53
ISO-9001
```

Do not immediately alter the analyzer.

First quantify:

```text
how often these patterns occur in queries
whether relevant documents require exact form
whether BM25 failures are attributable to analysis
```

Any analyzer change forces a complete index rebuild and can hurt TREC-COVID, so require strong cross-dataset evidence.

---

# 26. Specific hypotheses to test

Codex should explicitly test these rather than saying "PRF generalizes poorly."

## H1 — relevance-density hypothesis

Prediction:

```text
fusion gain decreases as relevant-doc density decreases
```

Test correlation between dataset/query relevance density and fusion gain.

Use qrels only for offline analysis.

## H2 — first-pass precision hypothesis

Prediction:

```text
PRF helps when BM25 top-F contains enough relevant documents
and hurts when feedback contamination is high.
```

This is likely stronger than global relevance density.

## H3 — confidence hypothesis

Prediction:

```text
BM25 score separation / NQC predicts whether PRF is safe.
```

If supported, a runtime gate is possible.

## H4 — feedback-disagreement hypothesis

Prediction:

```text
extreme PRF2/RM3 disagreement predicts unstable fusion.
```

## H5 — correlated-drift hypothesis

Prediction:

```text
PRF2 and RM3 both drifting in the same direction is worse than disagreement.
```

This motivates a BM25 safety arm.

## H6 — analyzer-domain hypothesis

Prediction:

```text
technical/entity-heavy datasets fail primarily at tokenization,
not feedback.
```

Compare BM25 degradation before blaming PRF.

## H7 — query-length hypothesis

Prediction:

```text
very short ambiguous queries are most vulnerable to PRF drift.
```

Stratify results by query length.

## H8 — multi-facet hypothesis

Prediction:

```text
feedback hurts when relevant documents occupy multiple lexical clusters.
```

Use offline relevant-document term-vector dispersion as a diagnostic label.

---

# 27. What NOT to do

Do not:

1. tune one optimal `F` for each dataset;
2. hard-code relevance-density priors from dataset names;
3. add neural embeddings or pretrained models;
4. replace the compact index with a heavyweight generalized feature store;
5. undo shared PRF2/RM3 execution;
6. add expensive query-time models before proving need;
7. accept a generalization gain that destroys TREC-COVID;
8. optimize macro-average while hiding one catastrophic domain;
9. repeatedly inspect the target dataset's qrels while hand-tuning thresholds;
10. submit external BEIR data or research scripts if they violate submission packaging expectations.

---

# 28. Recommended execution order

## Checkpoint A — freeze

1. tag current `0.7501` branch;
2. record rankings and systems metrics;
3. verify clean tests.

## Checkpoint B — build transfer harness

4. implement BEIR/`ir_datasets` exporter;
5. add dataset metadata statistics;
6. verify conversion on SciFact first;
7. make a generic `run_transfer_suite.py`.

## Checkpoint C — zero-shot mandatory transfer

8. run TREC-COVID control;
9. run SciFact;
10. run ArguAna;
11. run FiQA;
12. run NFCorpus;
13. run one CQADupStack subset;
14. run SCIDOCS;
15. run Touché if download/runtime is reasonable.

Do **not** modify the ranker before this table exists.

## Checkpoint D — failure diagnosis

16. compute BM25/PRF2/RM3/fusion per-query deltas;
17. collect confidence/coherence/drift/disagreement features;
18. correlate with help/hurt labels;
19. identify the smallest set of credible predictors.

## Checkpoint E — robustness mechanisms

20. test BM25 as a cheap third safety arm;
21. test confidence-gated feedback;
22. test adaptive feedback depth only if diagnostics support it;
23. test adaptive original-query preservation only if diagnostics support it;
24. test consensus as a trust feature, not a standalone ranker.

## Checkpoint F — dataset-level validation

25. run leave-one-dataset-out policy selection;
26. produce worst-domain and median-domain gains;
27. reject unstable policies.

## Checkpoint G — systems regression

28. benchmark the accepted policy on TREC-COVID 30x;
29. verify index bytes unchanged;
30. verify build unchanged;
31. verify ranking determinism;
32. run full tests.

---

# 29. Acceptance criteria for a new generalized final candidate

A candidate may replace the current fixed fusion only if it satisfies all of the following:

```text
TREC-COVID:
    nDCG loss <= 0.003
    MAP loss <= 0.0005

Cross-dataset:
    fewer catastrophic negative-transfer datasets than current fusion
    positive or near-zero median gain vs BM25
    improved worst-domain regret
    leave-one-dataset-out evidence supports the policy

Systems:
    persisted size approximately unchanged
    TREC query mean <= 2.5 ms preferred
    no serious p95 regression
    build approximately unchanged
    memory safe
    deterministic
```

If no policy meets this bar:

> Keep the submitted `PRF2 ⊕ RM3` system and document that its feedback gain is workload-dependent.

That is a legitimate result.

---

# 30. Deliverables

Create:

```text
GENERALIZATION_AUDIT_LOG.md
runs/generalization/
scripts/generalization/
```

`GENERALIZATION_AUDIT_LOG.md` must include:

## A. Dataset profiles

One table with:

```text
docs
queries
relevance density
domain
query type
```

## B. Zero-shot transfer

The complete BM25/PRF2/RM3/fusion table.

## C. Per-query failure analysis

For every dataset:

```text
# queries helped
# queries hurt
mean gain
median gain
worst query
best query
```

## D. Hypothesis tests

For H1–H8, classify:

```text
SUPPORTED
WEAK
REJECTED
INCONCLUSIVE
```

and provide evidence.

## E. Robustness experiments

Every candidate policy with:

```text
parameters
dataset-level results
leave-one-dataset-out results
TREC regression
latency
index bytes
decision
```

## F. Final conclusion

Choose one:

```text
1. Current fusion is already broadly robust.
2. Current fusion is TREC-COVID-biased; new adaptive policy fixes it.
3. Feedback is intrinsically workload-sensitive; BM25 fallback is the safest general solution.
4. Generalization gain is not worth TREC/systems regression; keep submitted system.
```

---

# 31. First command-level task for Codex

Before changing any production C++:

```text
1. Inspect the current branch and locate the exact BM25, PRF2, RM3 and fusion entrypoints.
2. Confirm how the current query path can be invoked separately for each arm.
3. Build a research-only cross-dataset exporter/evaluator.
4. Export SciFact.
5. Run frozen BM25, PRF2, RM3 and fusion with ZERO parameter changes.
6. Report the result.
7. Only after SciFact works, expand to the rest of the mandatory suite.
```

This prevents the audit from turning into another uncontrolled implementation spree.

---

# 32. Important interpretation guide

A dataset where the current fusion loses to BM25 does **not** automatically imply the system is badly designed.

Pseudo-relevance feedback is known to be conditional on the quality of the pseudo-relevant set.

The engineering question is:

> Can we detect when feedback is likely to be beneficial, using only information available at query time, cheaply enough to preserve the current systems advantage?

That is the core research question of this audit.

The strongest possible final system is therefore not necessarily:

```text
always use the most sophisticated scorer
```

It may be:

```text
if feedback evidence is trustworthy:
    PRF2 ⊕ RM3
else:
    conservative BM25-weighted retrieval
```

A fast, compact retriever that knows when **not** to expand can be more production-robust than a scorer that maximizes one benchmark.

---

# 33. Source notes for dataset selection

The dataset suite is based primarily on the public BEIR benchmark and `ir_datasets` availability.

Useful public identifiers include:

```text
beir/scifact/test
beir/arguana
beir/fiqa/test
beir/nfcorpus/test
beir/quora/test
beir/scidocs
beir/webis-touche2020/v2
beir/cqadupstack/...
```

The reason for selecting these is not "BEIR is popular" by itself.

They jointly span:

```text
dense relevance      -> TREC-COVID
moderate relevance   -> NFCorpus / Touché
very sparse relevance-> SciFact / ArguAna / FiQA / Quora / CQADupStack
scientific            -> TREC-COVID / SciFact / SCIDOCS
biomedical            -> TREC-COVID / NFCorpus
finance               -> FiQA
arguments             -> ArguAna / Touché
general questions     -> Quora
technical/code        -> CQADupStack
```

That diversity lets us isolate **why** the system transfers or fails instead of simply obtaining one more benchmark number.

---

# 34. Final directive to Codex High

Do not begin by trying to improve the score.

Begin by trying to **falsify the assumption that the current feedback stack generalizes**.

If it survives the adversarial suite, stop changing it.

If it fails, identify the measurable failure condition and add the smallest possible qrel-free safety mechanism.

Throughout the work:

```text
protect TREC-COVID 0.7501
protect ~16.9 MB persisted size
protect ~2.2 ms query latency
protect ~5 s build time
protect deterministic rankings/index bytes
```

The desired outcome is not the highest average BEIR score.

The desired outcome is:

> **a compact sparse retrieval engine that remains near its TREC-COVID peak, avoids large negative transfer on sparse/ambiguous domains, and preserves the systems advantages that currently make it first on the leaderboard.**
