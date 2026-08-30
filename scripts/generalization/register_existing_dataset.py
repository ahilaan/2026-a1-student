#!/usr/bin/env python
"""Register existing assignment-format files without copying the corpus."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from harness.trec_io import read_qrels, read_queries


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def register(dataset_id: str, corpus: Path, queries: Path, qrels: Path, output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    num_docs = 0
    doc_tokens = 0
    with corpus.open("r", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            record = json.loads(line)
            num_docs += 1
            doc_tokens += len(str(record["text"]).split())

    query_rows = read_queries(str(queries))
    qrels_data = read_qrels(str(qrels))
    relevance_histogram: Counter[int] = Counter(
        relevance for judgments in qrels_data.values() for relevance in judgments.values()
    )
    rel_counts = [sum(relevance > 0 for relevance in qrels_data.get(query_id, {}).values())
                  for query_id, _text in query_rows]
    files = {"corpus.jsonl": corpus, "queries.tsv": queries, "qrels.txt": qrels}
    meta = {
        "schema_version": 1,
        "registered_at_utc": datetime.now(timezone.utc).isoformat(),
        "ir_datasets_id": dataset_id,
        "num_docs": num_docs,
        "num_queries": len(query_rows),
        "num_qrels": sum(relevance_histogram.values()),
        "mean_relevant_per_query": statistics.mean(rel_counts) if rel_counts else 0.0,
        "median_relevant_per_query": statistics.median(rel_counts) if rel_counts else 0.0,
        "relevance_histogram": dict(sorted(relevance_histogram.items())),
        "mean_doc_tokens": doc_tokens / num_docs if num_docs else 0.0,
        "mean_query_tokens": statistics.mean(len(text.split()) for _qid, text in query_rows) if query_rows else 0.0,
        "token_count_policy": "Unicode-whitespace split; descriptive only, not the engine analyzer",
        "document_text_policy": "pre-existing assignment corpus text; no transformation",
        "query_text_policy": "pre-existing assignment query text; no transformation",
        "file_locations": {
            name: os.path.relpath(path.resolve(), output_dir.resolve()).replace(os.sep, "/")
            for name, path in files.items()
        },
        "files": {
            name: {"bytes": path.stat().st_size, "sha256": _sha256(path)}
            for name, path in files.items()
        },
    }
    (output_dir / "meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-id", required=True)
    parser.add_argument("--corpus", required=True, type=Path)
    parser.add_argument("--queries", required=True, type=Path)
    parser.add_argument("--qrels", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(register(args.dataset_id, args.corpus, args.queries, args.qrels, args.output_dir),
                     indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
