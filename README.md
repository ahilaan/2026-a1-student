# A1 — Sparse Retrieval Arena: My Submission

This is my submission for **COL 7364/764 Assignment 1: Sparse Retrieval
Arena**, built from the course's starter repository. If anything here
conflicts with the assignment spec document, the spec document governs
the rules (grading, deadlines, integrity); the interface contract in
`docs/SUBMISSION_INTERFACE.md` governs the exact code interface.

## What's here

A from-scratch inverted-index retrieval engine, implemented as a
compiled C++ core (`submission/cpp/`) reached from Python through
pybind11 (`submission/_core`, built by `submission/setup.py`):

- **Analyzer**: lowercase + alphanumeric tokenization, configurable
  stopword removal and a from-scratch Porter stemmer (both **on** in the
  shipped config).
- **Indexer**: an inverted index built by streaming `corpus.jsonl`
  directly in C++ (no full-corpus materialization in Python) on a
  deterministic fixed pool of worker threads — the built index is
  byte-identical regardless of thread count (`tests/test_build_parallel.py`) —
  persisted in a block-compressed on-disk format (v5): 128-posting blocks with
  cross-block first-doc deltas, PForDelta-patched doc-id gaps, an implicit
  `tf = 1` (one bit — or nothing for the 37% of blocks with no `tf > 1`)
  and a per-block choice between a bitmask and a sparse exception list for
  the rest, base-alphabet packing of uniform-length external ids
  (8-char base-36 → 42 bits), bit-packed doc lengths, and a
  lexicographically-sorted front-coded vocabulary. The five binary files
  are then compressed into a single `index.pack` artifact (lzma for the
  small metadata, gzip for the bit-packed postings — `submission/index_pack.py`).
  **15.7 MB on the full dev corpus, down from 32.2 MB (−51%)**, build- and
  query-latency-neutral, with byte-identical ranking output at every stage
  (`tests/test_compression_equivalence.py`, `tests/test_compression_c1.py`,
  `tests/test_index_pack.py`).
- **Required scorers**: Boolean AND/OR, TF-IDF cosine VSM, and Okapi
  BM25 (tunable `k1`, `b`), each independently correct and tested
  (`tests/test_required_components.py`) regardless of whether the index
  came from a direct `build()` or the real `build()`→`save()`→
  fresh-process `load()` path the grading harness uses.
- **Shipped scorer**: BM25 (`k1=2.4, b=0.6`, 5-fold held-out validated)
  feeds two pseudo-relevance-feedback rankings that are then
  **reciprocal-rank-fused**: (1) a heuristic PRF with rank-weighted,
  `1+ln tf`-damped feedback-term selection, and (2) an RM3-style weighted
  relevance model (Dirichlet document model, IDF-lifted candidate
  selection, feedback-doc support gate). Each arm's final weighted-BM25
  pass is restricted to the first-pass top-500 (exact for those docs).
  The fusion weight and every parameter were selected inside training
  folds; it is the one quality idea that holds up under repeated nested
  topic CV (mean ΔnDCG@10 +0.0187, positive on 84% of held-out folds).
  Two cross-dataset robustifications sit on top, each a single global
  parameter with no dataset branching (see `GENERALIZATION_AUDIT_LOG.md`,
  `ROBUST_PRF_GENERALIZATION_LOG.md`, `FINAL_PRF2_ROBUSTNESS_LOG.md`): the
  **RM3 arm shrinks its expansion mass back toward the original query when
  pseudo-feedback yields far fewer expansion candidates than requested**
  (`_RM3_ADAPT_TARGET`) — byte-identical on TREC-COVID and 6 other
  collections, yet turns a −0.10 nDCG@10 collapse on a 523k-document
  terse-query stress set into −0.003 vs BM25; and the **PRF2 arm damps a
  candidate's expansion-term score by how little of the original query
  that document actually covers** (`_PRF2_COV_GAMMA`, result-side
  IDF-weighted coverage `0.5 + 0.5·C^0.25`) — which lifts the two worst
  transfer domains (SciFact +0.0055, FiQA +0.0044 nDCG@10 vs the prior
  fusion, one global setting) for a −0.0028 TREC-COVID cost (MAP +0.00002).
  Rejected alternatives (query-term coverage, BM25+/BM25L, BM25/VSM
  fusion, positional proximity/SDM, QLD, DPH, textbook RM3/Bo1 alone,
  near-duplicate suppression, compound analyzer, coordinate-ascent LTR)
  each fail this bar — see `scripts/tune_*.py`, `scripts/codex_fusion*.py`,
  `scripts/error_analysis.py`.

On the released dev set (`data/full/`): **nDCG@10 = 0.7473, MAP@10 =
0.0195, P@10 = 0.820, MRR = 0.9367**, index size ≈ 15.7 MB (15,655,767
bytes — the `index.pack` artifact), index build ≈ 5 s (peak RSS ≈ 425 MB),
`load_index` ≈ 0.7 s, query latency mean ≈ 2.3 ms / p95 ≈ 3.1 ms (30× warm
benchmark). The two
fusion arms run as one shared C++ pass (`prf2_rm3_fusion_score`) — one
first-pass BM25, one feedback scan, one re-score-pool traversal — whose
two rankings are byte-identical to running the arms separately; the index
build `mmap`s the corpus and splits across 4 worker threads with a
surface-form→stem cache, at a peak RSS of ≈ 1.6 × corpus bytes (well
under 8 GB for corpora far larger than TREC-COVID). (MAP@10's small
absolute value is expected — every dev topic has 100+ judged-relevant
documents, capping the metric's own ceiling at ≈0.027; see the experiment
log.)

### Phase 2 (competition round)

Phase 2 work is tracked in `PHASE2_EXPERIMENT_LOG.md` and, for the
independent second-pass audit, `CODEX_AUDIT_LOG.md` (every attempt,
shipped or rejected, with `runs/phase2/*.json` and `runs/codex_audit/*.json`
records) against `PHASE2_FIRST_PLACE_OPTIMIZATION_PLAN.md` and
`CODEX_PHASE2_AUDIT_AND_ENDGAME.md`. Summary:

- **Shipped:** PRF2 ⊕ RM3 reciprocal-rank fusion (nDCG@10 0.7314 → 0.7501,
  held-out-CV validated — enabled by an RM3 relevance-model bug fix the
  audit found; **0.7473** after the two cross-dataset robustifications
  above trade a −0.0028 dev-set cost for materially better SciFact/FiQA/
  Quora transfer); the v5 block-compressed index format + `index.pack`
  wrapper (32.2 → **15.7 MB**, −51%, ranking-invariant); a precomputed per-doc BM25 length
  term; a pooled feedback re-score keeping query latency at baseline.
- **Shipped (post-audit efficiency endgame, all ranking-/byte-invariant):**
  the shared-work `prf2_rm3_fusion_score` pass + a CSR forward index +
  dense generation-stamped weight lookup (mean query latency **5.4 → 2.2
  ms**); a surface-form→stem cache, a deterministic 4-worker build, and a
  `mmap` + `string_view` corpus ingestion (index build **~18 → ~5 s**,
  peak build RSS **624 → 425 MB**, index byte-identical across worker
  counts and mmap/heap paths).
- **Tested and rejected** (none clears the fusion baseline on held-out
  topics): weighted RM3 / DFR Bo1 alone, an IDF-lifted relevance model,
  QLD and DPH rerankers, wider RRF ensembles, feedback-set / final-ranking
  SimHash deduplication, adaptive PRF gating, a compound-preserving
  analyzer, a lead/early-term signal, coordinate-ascent LTR, exact
  MaxScore; and, vs the 0.7501 fusion, second-round feedback seeded from
  the fused ranking, PRF2/RM3 consensus expansion, Rocchio with
  pseudo-negatives, and KL-divergence feedback-term selection (all four
  standalone regressions, none survives 2-/3-arm fusion under nested CV).
  The scorers and analyzer options remain in the codebase (all opt-in,
  zero cost when off) for the report ablation and oral defense.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate     # or your preferred env manager
pip install -r requirements.txt

# Build the compiled C++ core — must be run from inside submission/,
# matching exactly what CI and the grading image do.
cd submission
python setup.py build_ext --inplace
cd ..

# Run the full harness against the toy set.
bash scripts/smoke_test.sh
```

You should see a report ending in something like:

```
nDCG@10:              0.88..
...
Provisional score (80% weight, nDCG@10 + MAP@10): 0.70..
Local reference nDCG@10: 0.86..  (beat it: True)
```

The toy set (20 documents) is a fast correctness sanity check, not a
tuning target — see `data/README.md`. To reproduce the numbers above,
run against the real corpus instead (see below).

## Running the harness yourself

```bash
python -m harness.run_harness \
  --corpus data/toy/corpus.jsonl \
  --queries data/toy/queries_dev.tsv \
  --qrels data/toy/qrels_dev.txt \
  --baseline-run data/toy/reference_bm25_run_dev.trec \
  --run-out runs/dev_run.trec \
  --report-out runs/dev_report.json
```

This is the *exact* code path (`harness/run_harness.py`,
`harness/metrics.py`) used to compute the leaderboard score. It spawns
`build_index()` and `load_index()`/`retrieve()` as two separate
subprocesses, with `index_dir` on disk in between and nothing else
shared — see the module docstring at the top of `harness/run_harness.py`
and `docs/SUBMISSION_INTERFACE.md` for the full three-function contract.

To reproduce the numbers reported above against the real assignment
corpus:

```bash
python scripts/download_full_corpus.py   # writes data/full/ (gitignored, not submitted)

python -m harness.run_harness \
  --corpus data/full/corpus.jsonl \
  --queries data/full/queries_dev.tsv \
  --qrels data/full/qrels_dev.txt \
  --run-out runs/full_run.trec \
  --report-out runs/full_report.json
```

## Before you push: run the smoke test

```bash
bash scripts/smoke_test.sh
```

Runs the same interface-conformance tests, metrics unit tests, and full
harness pass CI runs on every push (`.github/workflows/conformance.yml`),
plus the additional tests this submission adds
(`tests/test_required_components.py`,
`tests/test_persistence_robustness.py`,
`tests/test_compression_equivalence.py`,
`tests/test_retrieve_fusion.py`, `tests/test_build_parallel.py`) — 84
tests total (one further full-corpus equivalence check is opt-in via
`PHASE2_FULL_CORPUS_TEST=1`).

## Where the code lives

| Path | What's there |
|---|---|
| `submission/retrieve.py` | The required entrypoint (`build_index`, `load_index`, `retrieve`) — wires the tuned BM25+PRF scorer in. |
| `submission/indexer.py`, `bm25.py`, `boolean_vsm.py`, `custom_scorer.py` | Thin Python adapters over the compiled core (see each file's docstring). |
| `submission/cpp/` | The actual from-scratch indexing/scoring logic: `analyzer`, `index` (postings + persistence), `boolean`, `vsm`, `bm25`, `custom_scorer` (PRF, plus the rejected experimental scorers, kept for the report), `bindings` (the pybind11 boundary). |
| `submission/setup.py` | Builds `submission/_core` — run with `cd submission && python setup.py build_ext --inplace`, exactly what CI/Docker/grading do. |
| `scripts/tune_*.py`, `error_analysis.py` | The tuning/ablation/diagnostic tooling behind every number reported above — each script's module docstring explains its methodology. |

No existing search/indexing library is used anywhere in `submission/`
(assignment Academic Integrity section). Standard tokenisation libraries
and NumPy would have been fine to use but weren't needed — the analyzer,
stemmer, index, and every scorer are implemented from scratch in C++.

## Repository layout

```
.
├── data/
│   ├── toy/                 # small hand-built set for fast local dev (ships here)
│   ├── README.md            # data format + how to get the real corpus
│   └── full/                # created by scripts/download_full_corpus.py (gitignored, not submitted)
├── submission/               # everything graded lives here
│   ├── cpp/                  # from-scratch C++ indexing/scoring logic
│   └── setup.py              # builds submission/_core (run from inside submission/)
├── harness/                  # scoring code (read-only reference)
├── tests/                    # conformance, metrics, and required-component/persistence tests
├── scripts/                  # corpus download, tuning/ablation/diagnostic tooling
├── docs/
│   ├── SUBMISSION_INTERFACE.md   # the exact, binding interface contract
│   └── DOCKER_SUBMISSION.md      # what the Dockerfile is for, and the grading trust boundary
├── Dockerfile                 # how course staff run every submission
└── .github/workflows/conformance.yml   # what runs on every push
```

## AI-use disclosure and code provenance

See the report (submitted separately per the assignment's requirements)
for the full AI-use disclosure statement and code provenance statement.
