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
  directly in C++ (no full-corpus materialization in Python), persisted
  in a block-compressed on-disk format (v4): cross-block first-doc deltas,
  per-block bit-packed doc-id gaps with an implicit `tf = 1` (one bit, not
  a varint byte, for ~73% of postings), fixed-width-docid detection,
  bit-packed doc lengths, and a
  lexicographically-sorted front-coded vocabulary. **19.0 MB on the full
  dev corpus, down from 32.2 MB (−41%)**, with byte-identical ranking
  output before/after (`tests/test_compression_equivalence.py`).
- **Required scorers**: Boolean AND/OR, TF-IDF cosine VSM, and Okapi
  BM25 (tunable `k1`, `b`), each independently correct and tested
  (`tests/test_required_components.py`) regardless of whether the index
  came from a direct `build()` or the real `build()`→`save()`→
  fresh-process `load()` path the grading harness uses.
- **Shipped scorer**: BM25 (`k1=2.4, b=0.6`, chosen using 5-fold
  held-out parameter validation on the released dev topics) plus
  pseudo-relevance feedback (`feedback_docs=60, expansion_terms=20,
  expansion_weight=0.25` — justified by error analysis showing genuine
  vocabulary mismatch on the worst dev topics, and validated with the
  same fold-validation discipline plus a leakage audit and a paired-fold
  significance check). The final configuration, and every rejected
  alternative (query-term coverage, BM25+/BM25L, BM25/VSM fusion,
  positional proximity), was selected through this dev-set ablation and
  cross-validation process — see `scripts/tune_*.py` and
  `scripts/error_analysis.py` for the exact methodology.

On the released dev set (`data/full/`, downloaded via
`scripts/download_full_corpus.py`): **nDCG@10 = 0.7314, MAP@10 = 0.0181,
MRR = 0.9525, P@10 = 0.8060**, index size ≈ 18.2 MB (19,048,949 bytes),
index build ≈ 17.5 s, mean query latency ≈ 4.2 ms. (MAP@10's small
absolute value is expected, not a bug — every dev topic here has 100+
judged-relevant documents, capping the metric's own theoretical ceiling
at ≈0.027 regardless of ranking quality; see the experiment log for the
derivation.)

### Phase 2 (competition round)

Phase 2 work is tracked in `PHASE2_EXPERIMENT_LOG.md` (every attempt,
shipped or rejected, with `runs/phase2/*.json` records) against the plan
in `PHASE2_FIRST_PLACE_OPTIMIZATION_PLAN.md`. Summary:

- **Shipped:** the v4 block-compressed index format (32.2 → 19.0 MB,
  ranking-invariant) and a precomputed per-doc BM25 length term (query
  ~6 → ~4.2 ms, bit-exact).
- **Tested and rejected** (all fail to clear the tuned BM25+PRF baseline
  on the 50-topic dev set): weighted RM3 / DFR Bo1 feedback, an IDF-lifted
  relevance model, rank-weighted / tf-damped PRF (`prf2` — a narrow
  unstable +0.0098 peak, kept for a possible ensemble), QLD and DPH
  rerankers, RRF fusion, feedback-set SimHash deduplication, adaptive PRF
  gating, a compound-preserving analyzer, and a lead/early-term signal.
  The scorers and the analyzer option remain in the codebase (all opt-in,
  zero cost when off) for the report's ablation and the oral defense.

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
`tests/test_compression_equivalence.py`) — 47 tests total (one full-corpus
equivalence check is opt-in via `PHASE2_FULL_CORPUS_TEST=1`).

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
