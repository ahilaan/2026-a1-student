#!/usr/bin/env python
"""
scripts/error_analysis.py — idea 8 in NEXT_RETRIEVAL_OPTIMIZATIONS.md:
inspect the worst-performing dev topics under the tuned BM25 config
before adding any more features, so the next feature (if any) is chosen
because the data shows a concrete failure mode, not because it sounds
sophisticated.

For each of the worst N topics by nDCG@10: raw + analyzed query, each
analyzed term's df/idf, the top-10 retrieved docs (score, relevance
judgment, doc length, coverage, matched-term tf breakdown, and the
minimum proximity span between any two matched query terms), and the
judged-relevant documents that did NOT make the top-10 (same detail,
plus an explicit vocabulary-mismatch flag when a missed relevant doc
shares zero analyzed terms with the query at all).

Every doc's term/position breakdown is computed by re-tokenizing its raw
text through index.analyze() -- the exact tokenizer the index itself
used -- rather than adding new C++ scoring machinery just for this
diagnostic. Reads corpus.jsonl directly for doc-id -> text lookups (the
index deliberately never persists raw text); this is dev tooling, not
part of the graded index/submission.

Usage:
    python scripts/error_analysis.py [--worst N]
"""
import argparse
import collections
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import math

from harness.metrics import ndcg_at_k
from harness.trec_io import read_qrels, read_queries
from submission.indexer import InvertedIndex

ANALYZER = {"remove_stopwords": True, "stem": True}
K1, B = 2.4, 0.6


def load_corpus_texts(path):
    texts = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            texts[obj["doc_id"]] = obj["text"]
    return texts


def doc_term_positions(cpp_index, text):
    """{term: [ascending positions]} for this doc's text, tokenized the
    same way the index was built (so results are directly comparable to
    what BM25 actually scored)."""
    positions = collections.defaultdict(list)
    for i, tok in enumerate(cpp_index.analyze(text)):
        positions[tok].append(i)
    return positions


def min_pair_span(term_positions, terms):
    matched = [t for t in terms if t in term_positions]
    if len(matched) < 2:
        return None
    best = None
    for i in range(len(matched)):
        for j in range(i + 1, len(matched)):
            pa, pb = term_positions[matched[i]], term_positions[matched[j]]
            for a in pa:
                for b in pb:
                    d = abs(a - b)
                    if best is None or d < best:
                        best = d
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", default="data/full/corpus.jsonl")
    parser.add_argument("--queries", default="data/full/queries_dev.tsv")
    parser.add_argument("--qrels", default="data/full/qrels_dev.txt")
    parser.add_argument("--worst", type=int, default=8)
    args = parser.parse_args()

    print("loading corpus text (diagnostic only, not part of the index)...", file=sys.stderr)
    texts = load_corpus_texts(args.corpus)

    queries = read_queries(args.queries)
    qrels = read_qrels(args.qrels)

    index = InvertedIndex()
    index.build_from_path(args.corpus, **ANALYZER)
    cpp = index._cpp
    N = cpp.num_docs()

    scored_queries = []
    for qid, text in queries:
        ranked = [doc_id for doc_id, _s in cpp.bm25_score(text, 10, K1, B)]
        nd = ndcg_at_k(ranked, qrels.get(qid, {}), k=10)
        scored_queries.append((nd, qid, text))
    scored_queries.sort()

    for nd, qid, raw_query in scored_queries[: args.worst]:
        print("\n" + "=" * 100)
        print(f"qid={qid}  nDCG@10={nd:.4f}")
        print(f"raw query: {raw_query!r}")

        analyzed_terms = cpp.analyze(raw_query)
        distinct_terms = sorted(set(analyzed_terms))
        print(f"analyzed:  {analyzed_terms}")
        print("per-term df/idf:")
        for t in distinct_terms:
            df = cpp.document_frequency(t)
            idf = math.log((N - df + 0.5) / (df + 0.5) + 1.0) if df > 0 else float("nan")
            flag = "  <-- OOV (df=0)" if df == 0 else ""
            print(f"    {t:20s} df={df:8d}  idf={idf:6.3f}{flag}")

        top10 = cpp.bm25_score(raw_query, 10, K1, B)
        qrels_for_q = qrels.get(qid, {})

        print("\ntop-10 retrieved:")
        for rank, (doc_id, score) in enumerate(top10, start=1):
            rel = qrels_for_q.get(doc_id, 0)
            doc_text = texts.get(doc_id, "")
            term_pos = doc_term_positions(cpp, doc_text)
            matched = {t: len(term_pos[t]) for t in distinct_terms if t in term_pos}
            coverage = f"{len(matched)}/{len(distinct_terms)}"
            span = min_pair_span(term_pos, distinct_terms)
            span_str = f"span={span}" if span is not None else "span=n/a"
            snippet = doc_text[:70].replace("\n", " ")
            print(f"  #{rank:2d} {doc_id:12s} score={score:8.3f}  rel={rel}  cov={coverage:5s} {span_str:10s} "
                  f"matched_tf={matched}  {snippet!r}")

        relevant_sorted = sorted(qrels_for_q.items(), key=lambda kv: -kv[1])
        retrieved_ids = {d for d, _s in top10}
        missed = [(doc_id, rel) for doc_id, rel in relevant_sorted if rel > 0 and doc_id not in retrieved_ids]
        print(f"\njudged-relevant docs NOT in top-10 ({len(missed)} total, showing up to 5, highest relevance first):")
        for doc_id, rel in missed[:5]:
            doc_text = texts.get(doc_id, "")
            term_pos = doc_term_positions(cpp, doc_text)
            matched = {t: len(term_pos[t]) for t in distinct_terms if t in term_pos}
            snippet = doc_text[:70].replace("\n", " ")
            vocab_flag = "  <-- VOCAB MISMATCH (shares 0 analyzed terms with query)" if not matched else ""
            print(f"    {doc_id:12s} rel={rel}  matched_tf={matched}{vocab_flag}")
            print(f"        {snippet!r}")
        if not missed:
            print("    (none -- every judged-relevant doc for this topic was retrieved, or none exist)")


if __name__ == "__main__":
    main()
