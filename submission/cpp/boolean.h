#pragma once
#include <string>
#include <vector>

#include "index.h"

namespace sparseidx {

// Unranked Boolean retrieval over `index`'s postings. `mode` must be
// exactly "and" (conjunctive) or "or" (disjunctive) -- anything else
// throws std::invalid_argument rather than silently falling back to one
// of the two. Query terms are analyzed with the same AnalyzerConfig the
// index was built with. For "and", postings lists are intersected
// rarest-first (Section 1.9's implementation principle) via a linear
// two-pointer merge; for "or", postings are unioned with duplicates
// removed and the result sorted by internal doc id before mapping back
// to external ids, so result order is a clean function of the corpus
// rather than incidentally following query-term/postings iteration
// order. An out-of-vocabulary term makes "and" return empty immediately;
// it is simply skipped for "or".
std::vector<std::string> boolean_search(const InvertedIndex& index, const std::string& query,
                                         const std::string& mode);

} // namespace sparseidx
