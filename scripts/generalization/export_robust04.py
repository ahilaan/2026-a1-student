#!/usr/bin/env python
"""Probe or export the licensed full Robust04 collection.

The preferred ``ir_datasets`` identifier uses the current no-CR parser.  The
main query formulation is title-only.  This script never downloads or seeks
an unofficial substitute for the copyrighted disks 4/5 documents.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics
import sys
from typing import Any

import ir_datasets

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.generalization.export_beir_dataset import _as_mapping, _field, document_text


DATASET_ID = "disks45/nocr/trec-robust-2004"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _count_or_unknown(dataset: Any, method: str) -> int | None:
    function = getattr(dataset, method, None)
    return function() if function is not None else None


def probe(dataset_id: str = DATASET_ID) -> dict[str, Any]:
    dataset = ir_datasets.load(dataset_id)
    result: dict[str, Any] = {
        "ir_datasets_id": dataset_id,
        "declared_docs": _count_or_unknown(dataset, "docs_count"),
        "declared_queries": _count_or_unknown(dataset, "queries_count"),
        "declared_qrels": _count_or_unknown(dataset, "qrels_count"),
        "documents_accessible": False,
        "topics_accessible": False,
        "qrels_accessible": False,
    }
    try:
        first_query = next(iter(dataset.queries_iter()))
        result["topics_accessible"] = True
        result["query_fields"] = sorted(_as_mapping(first_query))
        result["first_query_id"] = str(_field(first_query, "query_id", "id"))
    except Exception as error:  # ir_datasets uses dataset-specific exception types
        result["topics_error"] = f"{type(error).__name__}: {error}"
    try:
        first_qrel = next(iter(dataset.qrels_iter()))
        result["qrels_accessible"] = True
        result["qrel_fields"] = sorted(_as_mapping(first_qrel))
    except Exception as error:
        result["qrels_error"] = f"{type(error).__name__}: {error}"
    try:
        first_doc = next(iter(dataset.docs_iter()))
        result["documents_accessible"] = True
        result["document_fields"] = sorted(_as_mapping(first_doc))
        result["first_doc_id"] = str(_field(first_doc, "doc_id", "id"))
    except Exception as error:
        result["documents_error"] = f"{type(error).__name__}: {error}"
    return result


def _title(record: Any) -> str:
    fields = _as_mapping(record)
    title = str(fields.get("title") or "").strip()
    if not title:
        raise ValueError(f"Robust04 query {fields.get('query_id', '<unknown>')} has no title")
    return " ".join(title.split())


def export(dataset_id: str, output_dir: Path) -> dict[str, Any]:
    availability = probe(dataset_id)
    if not availability["documents_accessible"]:
        raise RuntimeError(
            "Licensed Robust04 documents are not available to ir_datasets. "
            f"Details: {availability.get('documents_error', 'unknown error')}"
        )
    if not availability["topics_accessible"] or not availability["qrels_accessible"]:
        raise RuntimeError(f"Robust04 topics/qrels unavailable: {availability}")

    dataset = ir_datasets.load(dataset_id)
    output_dir.mkdir(parents=True, exist_ok=True)
    corpus_path = output_dir / "corpus.jsonl"
    queries_path = output_dir / "queries.tsv"
    qrels_path = output_dir / "qrels.txt"

    num_docs = 0
    doc_tokens = 0
    document_fields: set[str] = set()
    document_used: set[str] = set()
    document_unused: set[str] = set()
    with corpus_path.open("w", encoding="utf-8", newline="\n") as stream:
        for record in dataset.docs_iter():
            document_fields.update(_as_mapping(record))
            text, used, unused = document_text(record)
            document_used.update(used)
            document_unused.update(unused)
            doc_id = str(_field(record, "doc_id", "id"))
            stream.write(json.dumps({"doc_id": doc_id, "text": text}, ensure_ascii=True, separators=(",", ":")))
            stream.write("\n")
            num_docs += 1
            doc_tokens += len(text.split())

    query_ids: list[str] = []
    query_tokens = 0
    with queries_path.open("w", encoding="utf-8", newline="\n") as stream:
        for record in dataset.queries_iter():
            query_id = str(_field(record, "query_id", "id"))
            title = _title(record)
            stream.write(f"{query_id}\t{title}\n")
            query_ids.append(query_id)
            query_tokens += len(title.split())

    relevant: Counter[str] = Counter()
    relevance_histogram: Counter[int] = Counter()
    num_qrels = 0
    with qrels_path.open("w", encoding="utf-8", newline="\n") as stream:
        for record in dataset.qrels_iter():
            fields = _as_mapping(record)
            query_id = str(_field(record, "query_id"))
            doc_id = str(_field(record, "doc_id"))
            relevance = int(_field(record, "relevance"))
            iteration = str(fields.get("iteration", "0"))
            stream.write(f"{query_id} {iteration} {doc_id} {relevance}\n")
            relevance_histogram[relevance] += 1
            num_qrels += 1
            if relevance > 0:
                relevant[query_id] += 1

    evaluable_ids = [query_id for query_id in query_ids if relevant[query_id] > 0]
    rel_counts = [relevant[query_id] for query_id in evaluable_ids]
    declared_docs = availability["declared_docs"]
    if declared_docs is not None and num_docs != declared_docs:
        raise RuntimeError(f"full-corpus invariant failed: exported {num_docs}, expected {declared_docs}")

    meta = {
        "schema_version": 1,
        "exported_at_utc": datetime.now(timezone.utc).isoformat(),
        "ir_datasets_id": dataset_id,
        "num_docs": num_docs,
        "num_queries": len(query_ids),
        "num_evaluable_queries": len(evaluable_ids),
        "num_qrels": num_qrels,
        "mean_relevant_per_evaluable_query": statistics.mean(rel_counts) if rel_counts else 0.0,
        "median_relevant_per_evaluable_query": statistics.median(rel_counts) if rel_counts else 0.0,
        # Compatibility with the generic transfer tools.
        "mean_relevant_per_query": statistics.mean(rel_counts) if rel_counts else 0.0,
        "median_relevant_per_query": statistics.median(rel_counts) if rel_counts else 0.0,
        "mean_doc_tokens": doc_tokens / num_docs if num_docs else 0.0,
        "mean_query_tokens": query_tokens / len(query_ids) if query_ids else 0.0,
        "relevance_histogram": dict(sorted(relevance_histogram.items())),
        "query_text_policy": "title only; description and narrative excluded",
        "document_text_policy": "ir_datasets no-CR document text; deterministic document_text fallback",
        "source_fields": {
            "documents": sorted(document_fields),
            "documents_used": sorted(document_used),
            "documents_unused": sorted(document_unused - document_used),
            "queries": availability.get("query_fields", []),
            "queries_used": ["title"],
            "queries_unused": [
                field for field in availability.get("query_fields", [])
                if field not in {"query_id", "title"}
            ],
        },
        "full_corpus_required": True,
        "files": {},
    }
    for path in (corpus_path, queries_path, qrels_path):
        meta["files"][path.name] = {"bytes": path.stat().st_size, "sha256": _sha256(path)}
    (output_dir / "meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-id", default=DATASET_ID)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--probe-output", type=Path)
    args = parser.parse_args()
    if args.probe:
        result = probe(args.dataset_id)
        if args.probe_output is not None:
            args.probe_output.parent.mkdir(parents=True, exist_ok=True)
            args.probe_output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=2, sort_keys=True))
        if not result["documents_accessible"]:
            sys.exit(2)
        return
    if args.output_dir is None:
        parser.error("--output-dir is required unless --probe is used")
    print(json.dumps(export(args.dataset_id, args.output_dir), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
