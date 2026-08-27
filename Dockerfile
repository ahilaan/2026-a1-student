# Pinned, minimal image so the grading harness runs your submission
# identically regardless of local setup (assignment Section 5,
# "Containerisation"). Course staff run every submission through this
# same image at grading time. Pinned to 3.12.3 to match the assignment
# spec's stated grading machine exactly (Ubuntu 24.04.3 LTS, Python
# 3.12.3, GCC/G++ 13.3.0).
FROM python:3.12.3-slim

WORKDIR /repo

# C/C++ toolchain — present so a submission that compiles part of itself
# as a Cython or pybind11 extension (see docs/SUBMISSION_INTERFACE.md,
# "Compiled extensions") builds correctly here and in course staff's
# grading image (instructor-tools/Dockerfile.grading, kept in lockstep
# with this one). Installed at image-build time only; the grading
# container still runs with --network none at scoring time.
RUN apt-get update && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Build the compiled C++ core (submission/cpp/*, exposed as
# submission._core) here, at image-build time, while network access is
# still available and before anything is timed against the index-build
# efficiency metric. See submission/setup.py and
# docs/SUBMISSION_INTERFACE.md, "Compiled extensions" — the grading
# container runs with --network none at scoring time, and build_index()
# itself must never do this. Matches what CI and course staff's grading
# image both run (working directory: submission/).
RUN if [ -f submission/setup.py ]; then \
        cd submission && python setup.py build_ext --inplace; \
    fi

# Default command: run the interface conformance + smoke-test suite
# against the toy set. Course staff override CMD to point at the real
# corpus/topics/qrels for scoring.
CMD ["python", "-m", "harness.run_harness", \
     "--corpus", "data/toy/corpus.jsonl", \
     "--queries", "data/toy/queries_dev.tsv", \
     "--qrels", "data/toy/qrels_dev.txt", \
     "--baseline-run", "data/toy/reference_bm25_run_dev.trec", \
     "--run-out", "runs/dev_run.trec", \
     "--report-out", "runs/dev_report.json"]
