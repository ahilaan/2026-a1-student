#pragma once
#include <string>
#include <utility>
#include <vector>

#include "index.h"

namespace sparseidx {

// submission/cpp/custom_scorer.{h,cpp} — optional, experimental scorers
// (assignment Section 4.1: "any linear or non-linear combination of the
// above signals... this is where separation in the leaderboard tends to
// happen"). bm25.cpp/bm25.h stay the exact required vanilla BM25
// implementation; every idea here is evaluated by scripts/tune_bm25.py's
// nested-CV methodology before anything is wired into retrieve.py's
// default -- see NEXT_RETRIEVAL_OPTIMIZATIONS.md for the rationale
// behind each one.

// Query-term coverage / coordination bonus on top of BM25: rewards a
// document for matching more of the query's DISTINCT terms, not just
// accumulating more weighted contribution from one or two of them.
//   coverage(d) = (# distinct query terms with >=1 posting for d) / |Q|
//   multiplicative: S = BM25 * (1 + lambda * coverage(d))
//   additive:       S = BM25 + lambda * max_j(BM25_j) * coverage(d)
// The additive form is normalized by the query's own max BM25 score
// (over the candidates actually touched) so a fixed lambda means the
// same relative thing across queries with very different BM25 score
// magnitudes -- an unnormalized additive constant would not.
std::vector<std::pair<std::string, double>> coverage_score(const InvertedIndex& index, const std::string& query,
                                                             int k, double k1, double b, double lambda,
                                                             bool multiplicative);

// BM25+ (Lv & Zhai, "Lower-bounding term frequency normalization", CIKM
// 2011): adds a small idf-scaled constant delta to every matched term's
// contribution, so a long document that genuinely contains a query term
// is never pushed arbitrarily close to zero by length normalization the
// way plain BM25 can. Same IDF as bm25.cpp (Robertson-Sparck-Jones,
// smoothed) -- only the added +delta term differs, to isolate that one
// variable rather than changing IDF and TF-normalization at once.
//   contribution = IDF(qi) * [ tf*(k1+1) / (k1*(1-b+b*dl/avgdl) + tf) + delta ]
std::vector<std::pair<std::string, double>> bm25plus_score(const InvertedIndex& index, const std::string& query,
                                                             int k, double k1, double b, double delta);

// BM25L (Lv & Zhai 2011): normalizes tf by document length BEFORE
// applying TF saturation, which reduces how harshly plain BM25 punishes
// long documents. Uses the paper's own non-negative IDF variant
// ln((N+1)/df) -- unlike bm25.cpp's smoothed Robertson-Sparck-Jones IDF,
// this can never go negative for very common terms, which matters here
// because BM25L's fix is specifically about not over-penalizing length.
//   tf_norm      = tf / (1 - b + b*dl/avgdl)
//   contribution = ln((N+1)/df) * (k1+1)*(tf_norm+delta) / (k1 + tf_norm + delta)
std::vector<std::pair<std::string, double>> bm25l_score(const InvertedIndex& index, const std::string& query, int k,
                                                          double k1, double b, double delta);

// BM25 + VSM fusion, linear combination of per-query max-normalized
// scores: S = alpha * (BM25/max BM25) + (1-alpha) * (VSM/max VSM).
// `candidate_pool` controls how many results each signal contributes
// before fusion (must be >= k to give the weaker signal any chance to
// promote a document BM25 alone wouldn't have ranked in the final k).
std::vector<std::pair<std::string, double>> fusion_linear_score(const InvertedIndex& index, const std::string& query,
                                                                  int k, double k1, double b, double alpha,
                                                                  int candidate_pool);

// BM25 + VSM fusion via Reciprocal Rank Fusion (Cormack et al. 2009):
// RRF(d) = 1/(C + rank_BM25(d)) + lambda / (C + rank_VSM(d)), using each
// signal's RANK rather than its raw score, which sidesteps score-scale
// compatibility entirely. C is RRF's standard stabilizing constant
// (60, per the original paper); lambda weights the VSM side, mirroring
// fusion_linear_score's alpha.
std::vector<std::pair<std::string, double>> fusion_rrf_score(const InvertedIndex& index, const std::string& query,
                                                               int k, double k1, double b, double lambda_vsm,
                                                               double c, int candidate_pool);

// Query-term proximity bonus on top of BM25, using the positional index
// (InvertedIndex::has_positions()/positions_at() -- requires the index
// to have been built with capture_positions=true and either kept
// in-process or saved/loaded with_positions=true; throws otherwise).
// For each pair of distinct matched query terms, finds the minimum
// distance between any occurrence of one and any occurrence of the
// other within the same document via a sorted two-pointer merge (a
// "closest distinct-term pair" proxy for phrase tightness, cheaper than
// full k-way window minimization over all matched terms at once); the
// smallest such distance across all term pairs is the document's span.
// Documents matching fewer than 2 distinct query terms get prox=0 (a
// span isn't defined with only one term).
//   mode="smooth":   prox(d,q) = 1 / (1 + span)
//   mode="discrete": span==1 -> 1.0; span<=3 -> 0.5; span<=8 -> 0.2; else 0
//   S(d,q) = BM25(d,q) + lambda * prox(d,q)
std::vector<std::pair<std::string, double>> proximity_score(const InvertedIndex& index, const std::string& query,
                                                              int k, double k1, double b, double lambda,
                                                              const std::string& mode);

// Pseudo-relevance feedback / query expansion (idea 9,
// NEXT_RETRIEVAL_OPTIMIZATIONS.md) -- justified by error_analysis.py
// showing vocabulary mismatch (e.g. "COVID-19" vs "SARS-CoV-2" vs
// "coronavirus" tokenizing to disjoint terms) as a recurring failure
// mode of the tuned BM25 baseline. Rocchio-style, three phases:
//   1. Run the original query, take the top `feedback_docs` results as
//      the pseudo-relevant set (BM25 has no way to know if they're
//      ACTUALLY relevant -- this is the "pseudo" and the whole source of
//      PRF's topic-drift risk).
//   2. Via the lazily-built forward index (InvertedIndex::
//      ensure_forward_index/forward_terms), score each candidate term by
//      (# distinct feedback docs containing it) * IDF -- distinct-doc
//      count rather than summed raw term frequency, so one feedback
//      document repeating a term many times (or, concretely, this
//      corpus's near-duplicate documents doubling a term's count) can't
//      alone manufacture a strong expansion candidate; a term needs to
//      recur across the feedback set to earn weight. Purely-numeric
//      tokens are excluded (never meaningful topical evidence), as are
//      terms already in the query and non-discriminating terms
//      (idf <= 0). Keep the top `expansion_terms` by that score.
//   3. Re-score with the original query terms at full weight plus the
//      expansion terms at `expansion_weight` (< 1: expansion evidence is
//      inherently less certain than the user's own words).
std::vector<std::pair<std::string, double>> prf_score(const InvertedIndex& index, const std::string& query, int k,
                                                        double k1, double b, int feedback_docs, int expansion_terms,
                                                        double expansion_weight);

} // namespace sparseidx
