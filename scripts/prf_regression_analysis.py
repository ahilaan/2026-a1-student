#!/usr/bin/env python
"""
scripts/prf_regression_analysis.py — robustness pass on the frozen PRF
config (feedback_docs=60, expansion_terms=20, weight=0.25): inspects the
worst per-topic regressions vs. plain tuned BM25, showing exactly which
expansion terms were chosen, how many feedback documents supported each,
and the qrels-judged relevance of the top BM25 feedback docs -- so a
regression can be classified as genuine topic drift (feedback set was
off-topic) vs. something else, rather than guessed at.

Usage:
    python scripts/prf_regression_analysis.py
"""
import collections
import json
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from harness.metrics import ndcg_at_k
from harness.trec_io import read_qrels, read_queries
from submission.indexer import InvertedIndex

ANALYZER = {"remove_stopwords": True, "stem": True}
K1, B = 2.4, 0.6
FB, EXP, W = 60, 20, 0.25


def main():
    queries = dict(read_queries("data/full/queries_dev.tsv"))
    qrels = read_qrels("data/full/qrels_dev.txt")

    ablation = json.load(open("runs/prf_ablation.json"))
    worst = sorted(ablation["per_topic_deltas_at_best"], key=lambda r: r["delta"])[:5]

    index = InvertedIndex()
    index.build_from_path("data/full/corpus.jsonl", **ANALYZER)
    cpp = index._cpp
    N = cpp.num_docs()

    texts = {}
    with open("data/full/corpus.jsonl", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            texts[obj["doc_id"]] = obj["text"]

    for r in worst:
        qid, delta = r["qid"], r["delta"]
        query = queries[qid]
        qrels_q = qrels.get(qid, {})
        print("\n" + "=" * 100)
        print(f"qid={qid}  delta={delta:+.4f}  query={query!r}")

        orig_terms = set(cpp.analyze(query))
        bm25 = cpp.bm25_score(query, 10, K1, B)
        prf = cpp.prf_score(query, 10, K1, B, FB, EXP, W)
        bm25_ndcg = ndcg_at_k([d for d, _ in bm25], qrels_q, k=10)
        prf_ndcg = ndcg_at_k([d for d, _ in prf], qrels_q, k=10)
        print(f"bm25 nDCG@10={bm25_ndcg:.4f}  prf nDCG@10={prf_ndcg:.4f}")

        feedback = cpp.bm25_score(query, FB, K1, B)
        rels = [qrels_q.get(d, 0) for d, _s in feedback]
        n_rel = sum(1 for x in rels if x > 0)
        print(f"feedback set (top {FB} initial BM25): {n_rel}/{len(feedback)} judged relevant "
              f"(relevance counts: {collections.Counter(rels)})")

        # Recompute the expansion terms exactly as prf_score() would.
        doc_count = collections.Counter()
        for doc_id, _s in feedback:
            doc_count.update(set(cpp.analyze(texts[doc_id])))
        min_support = max(2, math.ceil(0.3 * FB))
        candidates = []
        for term, dc in doc_count.items():
            if term in orig_terms or dc < min_support or term.isdigit():
                continue
            df = cpp.document_frequency(term)
            if df == 0:
                continue
            idf = math.log((N - df + 0.5) / (df + 0.5) + 1.0)
            if idf <= 0:
                continue
            candidates.append((dc * idf, term, dc, df, round(idf, 2)))
        candidates.sort(reverse=True)
        print(f"top {EXP} expansion terms chosen (score, term, #feedback_docs_containing_it/{FB}, corpus_df, idf):")
        for c in candidates[:EXP]:
            print("   ", c)

        print("top-3 BM25 feedback docs (relevance, snippet):")
        for doc_id, _s in feedback[:3]:
            print(f"    rel={qrels_q.get(doc_id, 0)}  {texts[doc_id][:90].strip()!r}")


if __name__ == "__main__":
    main()
