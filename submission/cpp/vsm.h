#pragma once
#include <string>
#include <utility>
#include <vector>

#include "index.h"

namespace sparseidx {

// TF-IDF cosine vector-space ranking (assignment Section 4.1). Weighting
// scheme (the "log-normalized TF-IDF" / SMART "ltc" family):
//     w(t, x) = (1 + log(tf(t, x))) * log(N / df(t))
// applied identically to the query and to each document, ranked by
// cosine similarity w(q).w(d) / (||q|| ||d||). Document norms are
// precomputed once over the whole vocabulary at load time
// (InvertedIndex::compute_doc_norms) — cosine similarity is only
// correct if ||d|| reflects the full document vector, not just the
// terms the query happens to touch.
std::vector<std::pair<std::string, double>> vsm_score(const InvertedIndex& index, const std::string& query,
                                                        int k);

} // namespace sparseidx
