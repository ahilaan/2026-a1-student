#!/usr/bin/env python
"""Export an ``ir_datasets`` collection into the assignment file format.

Downloaded source data stays under ``ir_datasets``' cache and the converted
files stay under ignored ``data/generalization/``.  Document text follows the
audit's deterministic BEIR policy: ``title + '. ' + text`` when a non-empty
title exists, otherwise the text field alone.  Any source fields not used are
listed in ``meta.json`` rather than being silently discarded.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics
from typing import Any, Iterable

import ir_datasets


def _as_mapping(record: Any) -> dict[str, Any]:
    if hasattr(record, "_asdict"):
        return dict(record._asdict())
    if hasattr(record, "__dict__"):
        return dict(vars(record))
    raise TypeError(f"unsupported ir_datasets record type: {type(record)!r}")


def document_text(record: Any) -> tuple[str, list[str], list[str]]:
    fields = _as_mapping(record)
    title = str(fields.get("title") or "").strip()
    body = str(fields.get("text") or "").strip()
    used = [name for name in ("title", "text") if name in fields]
    if title and body:
        text = f"{title}. {body}"
    else:
        text = title or body
    if not text:
        fallback = [
            str(value).strip()
            for name, value in fields.items()
            if name not in {"doc_id", "id"} and isinstance(value, str) and value.strip()
        ]
        text = " ".join(fallback)
        used = [
            name
            for name, value in fields.items()
            if name not in {"doc_id", "id"} and isinstance(value, str) and value.strip()
        ]
    unused = sorted(set(fields) - {"doc_id", "id"} - set(used))
    return text, sorted(used), unused


def query_text(record: Any) -> tuple[str, list[str], list[str]]:
    fields = _as_mapping(record)
    if isinstance(fields.get("text"), str) and fields["text"].strip():
        used = ["text"]
        text = fields["text"].strip()
    else:
        used = [
            name
            for name, value in fields.items()
            if name not in {"query_id", "id"} and isinstance(value, str) and value.strip()
        ]
        text = " ".join(str(fields[name]).strip() for name in used)
    unused = sorted(set(fields) - {"query_id", "id"} - set(used))
    return text, sorted(used), unused


def _field(record: Any, *names: str) -> Any:
    fields = _as_mapping(record)
    for name in names:
        if name in fields:
            return fields[name]
    raise KeyError(f"none of {names!r} present in {sorted(fields)}")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _mean(values: Iterable[int]) -> float:
    values = list(values)
    return statistics.mean(values) if values else 0.0


def export_dataset(dataset_id: str, output_dir: Path) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    corpus_path = output_dir / "corpus.jsonl"
    queries_path = output_dir / "queries.tsv"
    qrels_path = output_dir / "qrels.txt"
    meta_path = output_dir / "meta.json"

    dataset = ir_datasets.load(dataset_id)
    doc_token_total = 0
    query_token_total = 0
    num_docs = 0
    num_queries = 0
    doc_fields: set[str] = set()
    doc_used: set[str] = set()
    doc_unused: set[str] = set()
    query_fields: set[str] = set()
    query_used: set[str] = set()
    query_unused: set[str] = set()
    query_ids: list[str] = []

    with corpus_path.open("w", encoding="utf-8", newline="\n") as stream:
        for record in dataset.docs_iter():
            fields = _as_mapping(record)
            doc_fields.update(fields)
            text, used, unused = document_text(record)
            doc_used.update(used)
            doc_unused.update(unused)
            doc_id = str(_field(record, "doc_id", "id"))
            stream.write(json.dumps({"doc_id": doc_id, "text": text}, ensure_ascii=True, separators=(",", ":")))
            stream.write("\n")
            num_docs += 1
            doc_token_total += len(text.split())

    with queries_path.open("w", encoding="utf-8", newline="\n") as stream:
        for record in dataset.queries_iter():
            fields = _as_mapping(record)
            query_fields.update(fields)
            text, used, unused = query_text(record)
            query_used.update(used)
            query_unused.update(unused)
            query_id = str(_field(record, "query_id", "id"))
            if "\t" in text or "\n" in text or "\r" in text:
                text = " ".join(text.split())
            stream.write(f"{query_id}\t{text}\n")
            query_ids.append(query_id)
            num_queries += 1
            query_token_total += len(text.split())

    relevant_per_query: Counter[str] = Counter()
    num_qrels = 0
    relevance_histogram: Counter[int] = Counter()
    with qrels_path.open("w", encoding="utf-8", newline="\n") as stream:
        for record in dataset.qrels_iter():
            query_id = str(_field(record, "query_id"))
            doc_id = str(_field(record, "doc_id"))
            relevance = int(_field(record, "relevance"))
            iteration = str(_as_mapping(record).get("iteration", "0"))
            stream.write(f"{query_id} {iteration} {doc_id} {relevance}\n")
            num_qrels += 1
            relevance_histogram[relevance] += 1
            if relevance > 0:
                relevant_per_query[query_id] += 1

    rel_counts = [relevant_per_query[query_id] for query_id in query_ids]
    meta = {
        "schema_version": 1,
        "exported_at_utc": datetime.now(timezone.utc).isoformat(),
        "ir_datasets_id": dataset_id,
        "num_docs": num_docs,
        "num_queries": num_queries,
        "num_qrels": num_qrels,
        "mean_relevant_per_query": _mean(rel_counts),
        "median_relevant_per_query": statistics.median(rel_counts) if rel_counts else 0.0,
        "relevance_histogram": dict(sorted(relevance_histogram.items())),
        "mean_doc_tokens": doc_token_total / num_docs if num_docs else 0.0,
        "mean_query_tokens": query_token_total / num_queries if num_queries else 0.0,
        "token_count_policy": "Unicode-whitespace split; descriptive only, not the engine analyzer",
        "document_text_policy": (
            "title + '. ' + text when title is non-empty; otherwise text/title; "
            "if both are empty, concatenate remaining non-ID string fields"
        ),
        "query_text_policy": "text field; fallback concatenates non-ID string fields",
        "source_fields": {
            "documents": sorted(doc_fields),
            "documents_used": sorted(doc_used),
            "documents_unused": sorted(doc_unused - doc_used),
            "queries": sorted(query_fields),
            "queries_used": sorted(query_used),
            "queries_unused": sorted(query_unused - query_used),
        },
        "files": {},
    }
    for path in (corpus_path, queries_path, qrels_path):
        meta["files"][path.name] = {"bytes": path.stat().st_size, "sha256": _sha256(path)}
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-id", required=True)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    meta = export_dataset(args.dataset_id, args.output_dir)
    print(json.dumps(meta, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
