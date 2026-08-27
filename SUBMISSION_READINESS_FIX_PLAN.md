# Submission-Readiness Fix Plan for COL 7364/764 Assignment 1

> **Purpose:** This document is meant to be fed directly into Claude Code (or used as a manual checklist) to make the current retrieval codebase fully submission-ready.
>
> **Important:** The ranking model is now **frozen**. Do **not** retune BM25 or PRF and do **not** introduce new ranking features while carrying out this plan. The remaining work is build plumbing, hidden-test robustness, packaging, reproducibility, and final validation.

---

# 0. Frozen retrieval configuration — DO NOT CHANGE

The final shipped retrieval model is:

```text
Analyzer:
  remove_stopwords = true
  stem = true

BM25:
  k1 = 2.4
  b  = 0.6

PRF:
  feedback_docs    = 60
  expansion_terms  = 20
  expansion_weight = 0.25

Top-k:
  std::partial_sort

Persistence:
  delta-encoded + varint-compressed postings
```

Known final quality/performance target:

```text
nDCG@10              0.7314
MAP@10               0.0181
MRR                  0.9525
P@10                 0.8060
index size            ~30.7 MB
mean query latency    ~6 ms
```

Any submission-readiness change must preserve the ranked output unless the change is specifically fixing a correctness bug such as direct-build VSM.

---

# 1. Binding requirements from assignment + Piazza

Treat the following as hard constraints.

## 1.1 Required public API

The grader calls exactly:

```python
build_index(corpus_path, index_dir)
load_index(index_dir)
retrieve(query, k)
```

No alternate CLI or calling convention may be required.

`build_index()` and `load_index()` / `retrieve()` are executed in **separate processes**.

Therefore:

```text
build process
    ↓
only persisted files in index_dir survive
    ↓
fresh load/retrieve process
```

Nothing may depend on Python globals or in-memory state surviving the process boundary.

---

## 1.2 Compiled extension requirement from Piazza

For C/C++ submissions, the grader will run this command **from inside `submission/`**:

```bash
python setup.py build_ext --inplace
```

Therefore:

```text
submission/setup.py
```

must exist and must successfully build the extension when the current working directory is `submission/`.

Do **not** rely on a root-level setup script.

Do **not** compile inside `build_index()`.

Do **not** commit a precompiled `.so`.

Any Python build dependency, including `pybind11`, must be declared in:

```text
requirements.txt
```

---

## 1.3 Grading environment

Target environment:

```text
Ubuntu 24.04.3 LTS
Python 3.12.3
GCC/G++ 13.3.0
4 CPU cores
8 GB RAM
```

Do not assume Python 3.11.

Do not rely on machine-specific binaries or paths.

---

## 1.4 Allowed / prohibited approaches

Allowed:

```text
Python
C/C++
pybind11
from-scratch indexing/scoring
standard stemming/tokenization libraries if desired
corpus-level token/document statistics
PRF based on indexed terms/statistics
```

Not allowed:

```text
existing search engines / indexing libraries
pretrained language models
embeddings
hardcoded held-out answers
dev-query-specific relevance logic
```

The current PRF design is fine because it derives feedback terms from first-pass results and corpus/index statistics only.

---

# 2. First action: preserve current working engine

Before synchronizing starter-repository infrastructure, create a safe checkpoint.

Suggested workflow:

```bash
git switch -c pre-submission-backup
git add -A
git commit -m "Freeze retrieval engine before submission-readiness fixes"
```

Before committing, confirm the repository ignore rules prevent accidental addition of:

```text
data/full/
.venv*
build/
__pycache__/
.pytest_cache/
*.so
```

Run:

```bash
git status
git check-ignore -v submission/_core*.so
git check-ignore -v data/full/corpus.jsonl
```

If the current retrieval implementation is still untracked, it **must** be committed before submission preparation.

Important files that must be tracked include the C++ source tree:

```text
submission/cpp/
```

and all modified Python submission files.

---

# 3. Pull / reconcile the latest starter repository changes

The Piazza clarification explicitly says to pull the latest starter changes.

The currently checked-in infrastructure may be stale.

Before manually rewriting CI/Docker/build plumbing:

```bash
git fetch origin
git branch -a
git log --oneline --all -20
```

Then reconcile with the appropriate latest starter branch.

If the repository uses `origin/student`, a likely workflow is:

```bash
git rebase origin/student
```

but **inspect the actual branch names first**.

## Conflict rule

Do not blindly overwrite the retrieval implementation.

Preserve our versions of:

```text
submission/retrieve.py
submission/indexer.py
submission/bm25.py
submission/boolean_vsm.py
submission/custom_scorer.py
submission/cpp/*
```

unless the incoming starter change is clearly interface/build plumbing that must be merged.

Files likely to contain useful newer starter changes:

```text
.github/workflows/conformance.yml
Dockerfile
docs/SUBMISSION_INTERFACE.md
docs/DOCKER_SUBMISSION.md
scripts/smoke_test.sh
submission/setup.py
requirements.txt
```

After synchronization, inspect the diff carefully.

---

# 4. Critical fix: `submission/setup.py`

## 4.1 Requirement

The final repository must contain:

```text
submission/setup.py
```

and this must work:

```bash
cd submission
python setup.py build_ext --inplace
```

from a clean checkout where no `_core*.so` already exists.

## 4.2 If the latest starter already provides a correct `submission/setup.py`

Prefer the starter version if it correctly compiles all of our C++ sources and produces the module expected by:

```python
from submission import _core
```

Modify only its source list as needed.

## 4.3 If a file must be created manually

A suitable structure is:

```python
from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup

ext_modules = [
    Pybind11Extension(
        "_core",
        sorted([
            "cpp/bindings.cpp",
            "cpp/analyzer.cpp",
            "cpp/porter_stemmer.cpp",
            "cpp/index.cpp",
            "cpp/boolean.cpp",
            "cpp/vsm.cpp",
            "cpp/bm25.cpp",
            "cpp/custom_scorer.cpp",
        ]),
        cxx_std=17,
    ),
]

setup(
    name="submission_core",
    version="0.1.0",
    ext_modules=ext_modules,
    cmdclass={"build_ext": build_ext},
    zip_safe=False,
)
```

The important details are:

```text
extension module name: "_core"
source paths:          "cpp/..."
```

because the command is run **inside `submission/`**.

Do not use:

```text
"submission._core"
"submission/cpp/..."
```

inside this `submission/setup.py`.

## 4.4 Root-level `setup.py`

Once the latest starter layout is understood, avoid having two competing build definitions.

If the official current starter expects only `submission/setup.py`, remove the obsolete root-level setup file.

Do not remove any starter-required file blindly; first verify the latest official layout.

---

# 5. `requirements.txt`

Verify it includes all required runtime/build dependencies.

At minimum, if pybind11 is used:

```text
pybind11>=2.11
```

must be present.

Avoid unnecessary heavy dependencies.

The grader/container should be able to run:

```bash
pip install -r requirements.txt
```

then compile the extension.

---

# 6. Docker and CI must target the actual grading environment

The final Docker / CI configuration must no longer assume Python 3.11 if the current starter has been updated for Python 3.12.

Check:

```text
Dockerfile
.github/workflows/conformance.yml
```

Target:

```text
Python 3.12.x
Ubuntu/Linux behavior compatible with Ubuntu 24.04
GCC/G++ 13-compatible C++17
```

The CI path for compiled submissions must include extension compilation before tests/harness execution.

Conceptually:

```text
install requirements
    ↓
cd submission
python setup.py build_ext --inplace
cd ..
    ↓
pytest
    ↓
harness/smoke test
```

Do not leave CI in a state where it merely imports a pre-existing local `.so`.

---

# 7. Critical algorithmic robustness fix: direct-build VSM

## 7.1 Existing issue

The normal grading-style path:

```text
build
→ save
→ fresh-process load
→ compute document norms
→ VSM
```

works.

However, a direct in-memory path such as:

```python
idx = InvertedIndex()
idx.build(...)
vsm_score(idx, ...)
```

can currently return zero similarities because document TF-IDF norms may still be zero until `load()` computes them.

Hidden component tests may directly construct an index and test VSM without persistence.

Required Boolean/VSM/BM25 components must be independently correct.

## 7.2 Required fix

Make VSM document-norm computation **lazy** rather than forcing an O(total-postings) norm pass into `build_index()`.

Recommended design:

```cpp
mutable bool doc_norms_ready_ = false;
mutable std::vector<double> doc_norms_;
```

Add something like:

```cpp
void ensure_doc_norms() const;
```

or an equivalent private/public helper.

Behavior:

```text
build()
    ↓
doc norms marked not ready
    ↓
no extra expensive full-postings pass during timed index build

vsm_score()
    ↓
ensure_doc_norms()
    ↓
compute once if needed

load()
    ↓
either compute eagerly or leave lazy
```

The important invariant is:

> VSM must be correct whether the index was obtained through `build()` directly or through `load()`.

## 7.3 Add regression test

Add a test that explicitly performs:

```text
build()
→ VSM immediately
```

without save/load.

Use a tiny deterministic corpus with a manually/previously verified ranking.

This new test should fail on the old code and pass after the lazy-norm fix.

---

# 8. Verify required standalone algorithms remain independent

The custom PRF scorer must not hide bugs in the required components.

Independently test:

```text
Boolean AND
Boolean OR
TF-IDF cosine VSM
plain BM25
custom PRF final scorer
```

Important cases:

```text
empty query
all-OOV query
repeated query terms
k = 1
k <= 0, if interface allows
k > number of matched docs
single-document corpus
term appearing in every document
documents with repeated terms
stopword/stemming enabled
```

Confirm:

```text
no duplicate result doc IDs
<= k results
numeric finite scores
descending scores for ranked retrieval
deterministic ties
```

---

# 9. Persistence audit

The grader runs build and retrieval in separate processes.

Verify from a clean test that:

```text
build_index(...)
```

creates all state needed for:

```text
load_index(...)
retrieve(...)
```

with no access to the original corpus required after load.

Persisted state must include enough information to reconstruct:

```text
N
avgdl
analyzer configuration
external document IDs
document lengths
dictionary
compressed postings
```

The current PRF design should reconstruct any required forward view from the persisted index rather than persisting raw corpus text.

Do not accidentally introduce a dependency on:

```text
qrels
dev queries
data/full/
original corpus after build
```

during retrieval.

---

# 10. Keep PRF frozen and domain-generic

Do not add COVID-specific aliases such as:

```text
covid = coronavirus = sars-cov-2
```

The private collection is held out specifically to punish dataset-specific overfitting.

PRF should remain based only on generic statistics:

```text
first-pass top documents
term frequencies
document frequency / IDF
feedback-document support
```

Do not use:

```text
query IDs
known dev topic text tables
qrels
hardcoded relevant document IDs
domain-specific synonym dictionaries
```

---

# 11. Preserve the current compressed postings implementation

Current system result:

```text
fixed-width postings: ~104 MB
delta + varint:       ~30.7 MB
```

with byte-identical `.trec` ranking output.

Do not replace this with a new compression scheme now.

Keep the existing decoder/encoder and run corruption/bounds checks where practical.

Important checks:

```text
decoded doc IDs monotonically increasing within each term
decoded posting count matches df
no varint overrun
no integer overflow in accumulated doc IDs
truncated/corrupt file fails cleanly where relevant
```

---

# 12. Do not reintroduce rejected optimizations

These were measured and rejected:

```text
coverage bonus
BM25 + VSM fusion
BM25+
BM25L
positional proximity
bigrams
heap top-k
```

Do not bring them back into the shipping path.

The final code should prefer simplicity:

```text
plain tuned BM25
+ PRF
+ partial_sort
+ delta/varint persistence
```

Unused experimental scorer code may remain if it does not interfere with submission behavior, but dead production paths should not complicate the default.

---

# 13. `partial_sort` remains the top-k implementation

The heap implementation was benchmarked fairly and lost by roughly 1.9x on the real workload.

Do not restore heap code.

Keep:

```cpp
std::partial_sort(...)
```

for production top-k selection.

---

# 14. Do not add mmap / WAND / float-array changes now

These were deliberately skipped because the current system already has:

```text
load time: sub-second
query latency: ~6 ms
index size: ~30.7 MB
```

No demonstrated bottleneck justifies the complexity/risk.

Do not modify the frozen engine with:

```text
mmap
WAND
Block-Max WAND
float score arrays
new pruning approximations
```

unless a real submission-blocking systems issue appears during stress testing.

---

# 15. One worthwhile systems stress test

The released collection is ~171K documents, while the assignment wording warns that evaluation may use a larger collection and the grading machine has 8 GB RAM.

Do **not** use synthetic data for ranking-quality tuning.

But a synthetic/larger duplicated corpus is fine for a **systems-only** stress test.

Goal:

```text
Can build/load/query stay below 8 GB?
Does build complete reasonably?
Does PRF's in-memory forward representation remain safe?
```

A ~500K-document stress corpus is sufficient.

Measure:

```text
peak build RSS
peak load/retrieval RSS
index size
build time
load time
query latency
```

Do not modify ranking parameters based on this synthetic corpus.

If memory is comfortably below 8 GB, freeze the implementation.

---

# 16. README must describe clean reproduction

Update the root `README.md` so a grader/student can reproduce the build and harness from a clean clone.

At minimum document:

```bash
pip install -r requirements.txt

cd submission
python setup.py build_ext --inplace
cd ..

python -m harness.run_harness \
  --corpus data/toy/corpus.jsonl \
  --queries data/toy/queries_dev.tsv \
  --qrels data/toy/qrels_dev.txt \
  --baseline-run data/toy/reference_bm25_run_dev.trec \
  --run-out runs/dev_run.trec \
  --report-out runs/dev_report.json
```

Use the exact current starter filenames after synchronization.

Briefly describe the shipped system:

```text
C++ inverted index via pybind11
Porter stemming + stopword removal
BM25 k1=2.4, b=0.6
PRF: 60 feedback docs, 20 expansion terms, weight=0.25
delta + varint postings
partial_sort top-k
```

Do not make users depend on a precompiled `.so`.

---

# 17. Submission tree hygiene

Before final packaging, ensure Git does **not** track:

```text
.git/
.venv*
build/
__pycache__/
.pytest_cache/
submission/_core*.so
data/full/*
large experiment caches
temporary indexes
```

The assignment explicitly says not to submit data files.

Useful checks:

```bash
git status
git ls-files | sort
git ls-files '*.so'
git ls-files 'data/full/*'
```

Expected:

```text
no .so tracked
no full corpus tracked
all actual source files tracked
```

---

# 18. Final archive must be created from Git, not from the working directory

Do not use the previous broad `zip -r` approach.

Once the final commit is correct, generate the Moodle archive from the committed tree:

```bash
git archive \
  --format=zip \
  --prefix=<REGISTRATION_NUMBER>/ \
  -o ../<REGISTRATION_NUMBER>.zip \
  HEAD
```

This automatically excludes:

```text
.git
untracked corpus
venv
build output
cache
compiled local .so
```

and guarantees everything is under the required registration-number directory.

Replace:

```text
<REGISTRATION_NUMBER>
```

with the exact uppercase directory/name required by the assignment.

---

# 19. Final clean-room release test

This is mandatory.

After creating the final ZIP:

```bash
mkdir /tmp/a1-final-test
cd /tmp/a1-final-test
unzip /path/to/<REGISTRATION_NUMBER>.zip
cd <REGISTRATION_NUMBER>
```

Then test **only from the extracted archive**.

## 19.1 Verify no compiled extension exists initially

```bash
find . -name '*.so' -print
```

Expected:

```text
no output
```

## 19.2 Install requirements

```bash
pip install -r requirements.txt
```

Prefer a clean Python 3.12 environment/container.

## 19.3 Build extension exactly as grader will

```bash
cd submission
python setup.py build_ext --inplace
cd ..
```

Expected:

```text
submission/_core.cpython-312-...so
```

is newly generated.

## 19.4 Run tests

```bash
pytest -q
```

All tests must pass, including the new direct-build VSM regression test.

## 19.5 Run toy harness

Use the exact command from the latest starter/Piazza.

Example shape:

```bash
python -m harness.run_harness \
  --corpus data/toy/corpus.jsonl \
  --queries data/toy/queries_dev.tsv \
  --qrels data/toy/qrels_dev.txt \
  --baseline-run data/toy/reference_bm25_run_dev.trec \
  --run-out runs/dev_run.trec \
  --report-out runs/dev_report.json
```

## 19.6 Run full released dataset harness

Verify final quality remains approximately:

```text
nDCG@10 = 0.7314
MAP@10  = 0.0181
MRR     = 0.9525
P@10    = 0.8060
```

If a known golden `.trec` exists, compare:

```bash
cmp runs/new_full_run.trec runs/full_run_final.trec
```

or:

```bash
sha256sum ...
```

The ranked output should remain identical unless an intentional correctness fix affects only previously broken direct-build VSM behavior.

---

# 20. Determinism test

The assignment explicitly grades deterministic build/load behavior.

Build the same corpus twice into different directories:

```text
index_A/
index_B/
```

Compare persisted files.

Where byte-for-byte determinism is intended:

```bash
sha256sum index_A/*
sha256sum index_B/*
```

If dictionary serialization uses unordered-map iteration and exact file bytes are not guaranteed by design, at minimum verify:

```text
same loaded logical index
same retrieval output
same scores/order
```

Prefer deterministic persisted bytes if the current implementation already achieves that.

---

# 21. Final control-flow audit target

The final submission should execute cleanly as:

```text
grader / CI
    ↓
pip install -r requirements.txt
    ↓
cd submission/
python setup.py build_ext --inplace
    ↓
import submission.retrieve
    ↓
build_index(corpus_path, index_dir)
    ↓
C++ build_from_path()
    ↓
analyzer
    ↓
inverted index construction
    ↓
delta + varint persistence
    ↓
PROCESS ENDS

================================================

NEW PROCESS
    ↓
import submission.retrieve
    ↓
load_index(index_dir)
    ↓
decode persisted index
    ↓
reconstruct any PRF query-time structures
    ↓
retrieve(query, k)
    ↓
tuned BM25 first pass
    ↓
top 60 feedback documents
    ↓
candidate expansion terms
    ↓
minimum feedback-document-support filtering
    ↓
top 20 expansion terms
    ↓
expansion weight 0.25
    ↓
second-pass scoring
    ↓
partial_sort top-k
    ↓
external document IDs + scores
    ↓
harness validation / TREC output / metrics
```

No step should depend on:

```text
qrels
dev-specific tables
original corpus after build
precompiled binaries
network access
previous-process Python globals
```

---

# 22. Suggested final validation matrix

Claude Code should explicitly report PASS/FAIL for each of these.

| Check | Required |
|---|---|
| `submission/setup.py` exists | PASS |
| `cd submission && python setup.py build_ext --inplace` succeeds | PASS |
| No committed `.so` | PASS |
| `pybind11` declared in requirements | PASS |
| Python 3.12-compatible CI/Docker | PASS |
| No compile inside `build_index()` | PASS |
| Build/load separate-process test | PASS |
| Direct-build VSM correct | PASS |
| Boolean AND correct | PASS |
| Boolean OR correct | PASS |
| Plain BM25 correct | PASS |
| Frozen PRF output preserved | PASS |
| Delta+varint output preserved | PASS |
| No qrel/dev leakage | PASS |
| No COVID-specific hardcoding | PASS |
| Deterministic retrieval | PASS |
| All tests pass | PASS |
| Toy harness passes | PASS |
| Full released harness ≈ 0.7314 nDCG@10 | PASS |
| No data/full in Git | PASS |
| No venv/build/cache in Git | PASS |
| README reproduces build/harness | PASS |
| Final ZIP created with `git archive` | PASS |
| Final ZIP clean-room test passes | PASS |

---

# 23. Priority order for Claude Code

Perform changes in exactly this order:

```text
1. Create backup commit of current engine.
2. Inspect / synchronize latest starter changes.
3. Fix submission/setup.py build contract.
4. Reconcile Docker + CI with Python 3.12 / compiled-extension build.
5. Implement lazy VSM document-norm initialization.
6. Add direct-build VSM regression test.
7. Clean-build extension from submission/.
8. Run full test suite.
9. Run toy harness.
10. Run full released-data harness; verify frozen PRF score.
11. Run optional 500K / 8GB systems stress test.
12. Update root README reproduction instructions.
13. Audit tracked/untracked/ignored files.
14. Commit final release candidate.
15. Create final archive with git archive.
16. Extract final archive into an empty directory.
17. Repeat extension build + tests + harness from extracted ZIP.
18. Report final PASS/FAIL matrix.
```

---

# 24. Things Claude Code must NOT do

Do not:

```text
retune k1 / b
retune PRF parameters
add ranking features
reintroduce proximity
reintroduce VSM fusion
reintroduce BM25+/BM25L
reintroduce heap top-k
add COVID synonym tables
add pretrained models / embeddings
change compression without necessity
add mmap/WAND without a demonstrated bottleneck
persist raw corpus text
compile the extension inside build_index()
commit a .so
submit data/full
```

The retrieval-quality research phase is over.

The task now is:

> **make the frozen system correct under every required control flow, reproducible from a clean clone, compatible with the official build procedure, and impossible to break due to packaging or hidden component tests.**

---

# 25. Final expected state

A submission is ready only when all of the following are true:

```text
ranking:
  frozen BM25 + PRF preserved

quality:
  nDCG@10 ≈ 0.7314 on released dev set

index:
  ≈ 30.7 MB

latency:
  ≈ 6 ms/query

correctness:
  Boolean / VSM / BM25 independently tested
  direct-build VSM fixed

build:
  submission/setup.py works from submission/
  no precompiled binary required

environment:
  Python 3.12 compatible
  Linux compatible

persistence:
  build and retrieve processes fully independent

repository:
  all source committed
  no corpus/venv/cache/.so tracked

packaging:
  final ZIP generated from Git
  correct registration-number top directory

reproducibility:
  clean extracted ZIP builds, tests, and runs harness successfully
```

Once this state is reached, stop modifying the engine and submit the release candidate.
