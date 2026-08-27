#pragma once
#include <string>
#include <utility>
#include <vector>

#include "index.h"

namespace sparseidx {

// Okapi BM25 (assignment Section 4.1 / 4.3):
//     score(D,Q) = sum_i IDF(qi) * tf(qi,D)*(k1+1) / (tf(qi,D) + k1*(1-b+b*|D|/avgdl))
//     IDF(qi)    = ln( (N - df(qi) + 0.5) / (df(qi) + 0.5) + 1 )
// for query terms q1..qn, repeats included -- there's no k3/query-tf
// saturation term in this formula, so a term occurring twice in the
// query contributes its per-document term twice (see bm25.cpp: this is
// implemented as counting each unique term's query frequency and
// multiplying, which is the same sum without re-walking postings).
// IDF is computed per query term on demand (cheap: O(1) given N, df) —
// no whole-vocabulary IDF cache. Scoring uses a dense accumulator over
// only the documents actually touched by a query term's postings
// (InvertedIndex::score_scratch/touched_flags), then a partial_sort for
// the top k, so cost scales with postings visited, not corpus size.
std::vector<std::pair<std::string, double>> bm25_score(const InvertedIndex& index, const std::string& query,
                                                         int k, double k1, double b);

} // namespace sparseidx
