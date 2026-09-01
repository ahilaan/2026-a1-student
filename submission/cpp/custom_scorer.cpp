#include "custom_scorer.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "bm25.h"
#include "vsm.h"

namespace sparseidx {
namespace {

// A size-k min-heap alternative
// to top_k_from_scored's std::partial_sort below was implemented and
// benchmarked (submission._core.Index.benchmark_topk_selection, since
// removed) on the real shipped PRF workload -- both are O(n log k)
// asymptotically, but std::partial_sort measured ~1.9x FASTER
// (candidate sets here average ~83K touched docs per query; 60us/call
// vs 114us/call for the heap, k=10). Confirmed this wasn't just an
// unfair function-pointer-vs-lambda inlining difference by fixing that
// and re-measuring (no change). std::priority_queue's push()+pop() pair
// on every replacement, plus its wrapper bookkeeping, has more overhead
// than libstdc++'s specifically-tuned partial_sort even at matching
// complexity -- exactly the "don't assume the theoretically nicer
// option wins" case. Kept std::partial_sort; the heap implementation
// was removed rather than left unused in the shipped code.
bool score_rank_before(const std::pair<uint32_t, double>& a, const std::pair<uint32_t, double>& b) {
    if (a.second != b.second) return a.second > b.second;
    return a.first < b.first;
}

std::vector<std::pair<std::string, double>> top_k_from_scored(std::vector<std::pair<uint32_t, double>>& scored,
                                                                const InvertedIndex& index, int k) {
    int kk = std::min<int>(k, static_cast<int>(scored.size()));
    std::partial_sort(scored.begin(), scored.begin() + kk, scored.end(), score_rank_before);
    scored.resize(kk);
    std::vector<std::pair<std::string, double>> out;
    out.reserve(scored.size());
    for (auto& ds : scored) out.emplace_back(index.external_id(ds.first), ds.second);
    return out;
}

// MaxScore (Turtle & Flood) exact top-k for weighted BM25 (PLAN P11).
// Returns internal (doc, score) pairs in the SAME (score desc, doc-id asc)
// order weighted_bm25_topk / top_k_from_scored produce, so the top k is
// bit-identical -- it just skips scoring documents that provably cannot
// enter the top k. Terms are ordered by their max possible weighted
// contribution; the low-contribution prefix whose masses sum below the
// running kth score is "non-essential" and only consulted by lookup.
std::vector<std::pair<uint32_t, double>> weighted_bm25_maxscore_internal(
        const InvertedIndex& index, const std::unordered_map<std::string, double>& weights,
        double k1, double b, int k) {
    if (k <= 0) return {};
    const std::vector<double>& Kd = index.bm25_doc_denom(k1, b);
    const std::vector<double>& ub = index.bm25_term_ub(k1, b);
    const double k1p1 = k1 + 1.0;

    struct Cur {
        const Posting* p;
        uint32_t df;
        uint32_t i;
        double widf;  // weight * idf
        double maxc;  // weight * per-term upper bound
    };
    std::vector<Cur> cur;
    cur.reserve(weights.size());
    for (const auto& kv : weights) {
        const int64_t id = index.term_id_for(kv.first);
        if (id < 0) continue;
        uint32_t cnt = 0;
        const Posting* ps = index.postings_for_id(static_cast<uint32_t>(id), cnt);
        if (cnt == 0) continue;
        cur.push_back(Cur{ps, cnt, 0, kv.second * index.term_idf(static_cast<uint32_t>(id)),
                          kv.second * ub[static_cast<uint32_t>(id)]});
    }
    if (cur.empty()) return {};
    std::sort(cur.begin(), cur.end(), [](const Cur& a, const Cur& b) { return a.maxc < b.maxc; });
    const int n = static_cast<int>(cur.size());

    const auto better = [](double sa, uint32_t da, double sb, uint32_t db) {
        if (sa != sb) return sa > sb;
        return da < db;
    };
    // Min-heap by (score, doc) using `better` as "less bad": front() is the
    // current worst of the kept k -- the eviction candidate.
    std::vector<std::pair<double, uint32_t>> heap;
    const auto worse = [&](const std::pair<double, uint32_t>& a, const std::pair<double, uint32_t>& b) {
        return better(a.first, a.second, b.first, b.second);
    };

    double theta = -std::numeric_limits<double>::infinity();  // kth-best score (pruning bound)
    int piv = 0;
    const auto update_pivot = [&]() {
        double s = 0.0;
        piv = 0;
        while (piv < n && s + cur[piv].maxc < theta) { s += cur[piv].maxc; ++piv; }
    };
    update_pivot();

    while (piv < n) {
        uint32_t d = UINT32_MAX;
        for (int j = piv; j < n; ++j)
            if (cur[j].i < cur[j].df) d = std::min(d, cur[j].p[cur[j].i].doc);
        if (d == UINT32_MAX) break;

        double score = 0.0;
        for (int j = piv; j < n; ++j) {
            if (cur[j].i < cur[j].df && cur[j].p[cur[j].i].doc == d) {
                const double tf = static_cast<double>(cur[j].p[cur[j].i].tf);
                score += cur[j].widf * (tf * k1p1) / (tf + Kd[d]);
                ++cur[j].i;
            }
        }
        double rem = 0.0;
        for (int j = 0; j < piv; ++j) rem += cur[j].maxc;
        for (int j = piv - 1; j >= 0; --j) {
            if (score + rem < theta) { score = -std::numeric_limits<double>::infinity(); break; }
            rem -= cur[j].maxc;
            while (cur[j].i < cur[j].df && cur[j].p[cur[j].i].doc < d) ++cur[j].i;
            if (cur[j].i < cur[j].df && cur[j].p[cur[j].i].doc == d) {
                const double tf = static_cast<double>(cur[j].p[cur[j].i].tf);
                score += cur[j].widf * (tf * k1p1) / (tf + Kd[d]);
            }
        }
        if (score == -std::numeric_limits<double>::infinity()) continue;

        if (static_cast<int>(heap.size()) < k) {
            heap.emplace_back(score, d);
            std::push_heap(heap.begin(), heap.end(), worse);
            if (static_cast<int>(heap.size()) == k) { theta = heap.front().first; update_pivot(); }
        } else if (better(score, d, heap.front().first, heap.front().second)) {
            std::pop_heap(heap.begin(), heap.end(), worse);
            heap.back() = {score, d};
            std::push_heap(heap.begin(), heap.end(), worse);
            theta = heap.front().first;
            update_pivot();
        }
    }

    std::vector<std::pair<uint32_t, double>> out;
    out.reserve(heap.size());
    for (const auto& hs : heap) out.emplace_back(hs.second, hs.first);
    std::sort(out.begin(), out.end(), [&](const std::pair<uint32_t, double>& a, const std::pair<uint32_t, double>& b) {
        return better(a.second, a.first, b.second, b.first);
    });
    return out;
}

// PLAN P9: extreme near-duplicate suppression in the final ranking. Take
// the top `pool` by score, walk them best-first, and multiply a
// candidate's score by (1 - penalty) once for every already-kept doc
// within Hamming `hamming` of it (64-bit SimHash). Then return the top k
// by the adjusted score. Tight thresholds only -- this is meant to swap a
// redundant reprint for another relevant doc, not to diversify.
std::vector<std::pair<std::string, double>> dedup_rerank(std::vector<std::pair<uint32_t, double>>& scored,
                                                          const InvertedIndex& index, int k, int hamming,
                                                          double penalty, int pool) {
    if (hamming <= 0 || penalty <= 0.0) return top_k_from_scored(scored, index, k);
    const int p = std::min<int>(pool, static_cast<int>(scored.size()));
    std::partial_sort(scored.begin(), scored.begin() + p, scored.end(), score_rank_before);
    scored.resize(p);
    index.ensure_simhash();
    std::vector<uint32_t> kept;
    kept.reserve(p);
    for (auto& ds : scored) {
        const uint64_t h = index.simhash(ds.first);
        int dups = 0;
        for (uint32_t a : kept)
            if (__builtin_popcountll(h ^ index.simhash(a)) <= hamming) ++dups;
        for (int i = 0; i < dups; ++i) ds.second *= (1.0 - penalty);
        kept.push_back(ds.first);
    }
    return top_k_from_scored(scored, index, k);
}

} // namespace

std::vector<std::pair<std::string, double>> coverage_score(const InvertedIndex& index, const std::string& query,
                                                             int k, double k1, double b, double lambda,
                                                             bool multiplicative) {
    std::vector<std::string> tokens = index.analyze(query);
    if (tokens.empty() || k <= 0) return {};

    std::unordered_map<std::string, uint32_t> qtf;
    for (auto& t : tokens) ++qtf[t];
    const double num_distinct_terms = static_cast<double>(qtf.size());

    const uint32_t N = index.num_docs();
    const double avgdl = index.avgdl();
    std::vector<double>& scratch = index.score_scratch();
    std::vector<uint8_t>& flags = index.touched_flags();
    std::vector<uint32_t>& match_count = index.match_count_scratch();
    std::vector<uint32_t> touched;

    for (auto& kv : qtf) {
        const std::string& term = kv.first;
        uint32_t query_tf = kv.second;
        uint32_t df = index.document_frequency(term);
        if (df == 0) continue;
        double idf = std::log((static_cast<double>(N) - df + 0.5) / (df + 0.5) + 1.0);

        uint32_t count = 0;
        const Posting* postings = index.postings_for(term, count);
        for (uint32_t i = 0; i < count; ++i) {
            uint32_t doc = postings[i].doc;
            uint32_t tf = postings[i].tf;
            double dl = static_cast<double>(index.doc_length(doc));
            double denom = tf + k1 * (1.0 - b + b * (dl / avgdl));
            double contribution = idf * (tf * (k1 + 1.0)) / denom;
            if (!flags[doc]) {
                flags[doc] = 1;
                touched.push_back(doc);
            }
            scratch[doc] += query_tf * contribution;
            // Each term's postings hold at most one entry per doc (built
            // from a per-document term-frequency map), so this fires
            // exactly once per (distinct query term, doc) pair actually
            // matched -- no double-counting risk.
            match_count[doc] += 1;
        }
    }

    double max_bm25 = 0.0;
    for (uint32_t doc : touched) max_bm25 = std::max(max_bm25, scratch[doc]);

    std::vector<std::pair<uint32_t, double>> scored;
    scored.reserve(touched.size());
    for (uint32_t doc : touched) {
        double base = scratch[doc];
        double coverage = num_distinct_terms > 0 ? static_cast<double>(match_count[doc]) / num_distinct_terms : 0.0;
        double final_score = multiplicative ? base * (1.0 + lambda * coverage)
                                             : base + lambda * max_bm25 * coverage;
        scored.emplace_back(doc, final_score);
    }
    for (uint32_t doc : touched) {
        scratch[doc] = 0.0;
        flags[doc] = 0;
        match_count[doc] = 0;
    }

    return top_k_from_scored(scored, index, k);
}

std::vector<std::pair<std::string, double>> bm25plus_score(const InvertedIndex& index, const std::string& query,
                                                             int k, double k1, double b, double delta) {
    std::vector<std::string> tokens = index.analyze(query);
    if (tokens.empty() || k <= 0) return {};

    std::unordered_map<std::string, uint32_t> qtf;
    for (auto& t : tokens) ++qtf[t];

    const uint32_t N = index.num_docs();
    const double avgdl = index.avgdl();
    std::vector<double>& scratch = index.score_scratch();
    std::vector<uint8_t>& flags = index.touched_flags();
    std::vector<uint32_t> touched;

    for (auto& kv : qtf) {
        const std::string& term = kv.first;
        uint32_t query_tf = kv.second;
        uint32_t df = index.document_frequency(term);
        if (df == 0) continue;
        double idf = std::log((static_cast<double>(N) - df + 0.5) / (df + 0.5) + 1.0);

        uint32_t count = 0;
        const Posting* postings = index.postings_for(term, count);
        for (uint32_t i = 0; i < count; ++i) {
            uint32_t doc = postings[i].doc;
            uint32_t tf = postings[i].tf;
            double dl = static_cast<double>(index.doc_length(doc));
            double denom = k1 * (1.0 - b + b * (dl / avgdl)) + tf;
            double contribution = idf * ((tf * (k1 + 1.0)) / denom + delta);
            if (!flags[doc]) {
                flags[doc] = 1;
                touched.push_back(doc);
            }
            scratch[doc] += query_tf * contribution;
        }
    }

    std::vector<std::pair<uint32_t, double>> scored;
    scored.reserve(touched.size());
    for (uint32_t doc : touched) scored.emplace_back(doc, scratch[doc]);
    for (uint32_t doc : touched) {
        scratch[doc] = 0.0;
        flags[doc] = 0;
    }

    return top_k_from_scored(scored, index, k);
}

std::vector<std::pair<std::string, double>> bm25l_score(const InvertedIndex& index, const std::string& query, int k,
                                                          double k1, double b, double delta) {
    std::vector<std::string> tokens = index.analyze(query);
    if (tokens.empty() || k <= 0) return {};

    std::unordered_map<std::string, uint32_t> qtf;
    for (auto& t : tokens) ++qtf[t];

    const uint32_t N = index.num_docs();
    const double avgdl = index.avgdl();
    std::vector<double>& scratch = index.score_scratch();
    std::vector<uint8_t>& flags = index.touched_flags();
    std::vector<uint32_t> touched;

    for (auto& kv : qtf) {
        const std::string& term = kv.first;
        uint32_t query_tf = kv.second;
        uint32_t df = index.document_frequency(term);
        if (df == 0) continue;
        double idf = std::log((static_cast<double>(N) + 1.0) / static_cast<double>(df));  // BM25L's non-negative IDF

        uint32_t count = 0;
        const Posting* postings = index.postings_for(term, count);
        for (uint32_t i = 0; i < count; ++i) {
            uint32_t doc = postings[i].doc;
            uint32_t tf = postings[i].tf;
            double dl = static_cast<double>(index.doc_length(doc));
            double tf_norm = tf / (1.0 - b + b * (dl / avgdl));
            double contribution = idf * ((k1 + 1.0) * (tf_norm + delta)) / (k1 + tf_norm + delta);
            if (!flags[doc]) {
                flags[doc] = 1;
                touched.push_back(doc);
            }
            scratch[doc] += query_tf * contribution;
        }
    }

    std::vector<std::pair<uint32_t, double>> scored;
    scored.reserve(touched.size());
    for (uint32_t doc : touched) scored.emplace_back(doc, scratch[doc]);
    for (uint32_t doc : touched) {
        scratch[doc] = 0.0;
        flags[doc] = 0;
    }

    return top_k_from_scored(scored, index, k);
}

std::vector<std::pair<std::string, double>> fusion_linear_score(const InvertedIndex& index, const std::string& query,
                                                                  int k, double k1, double b, double alpha,
                                                                  int candidate_pool) {
    auto bm25_results = bm25_score(index, query, candidate_pool, k1, b);
    auto vsm_results = vsm_score(index, query, candidate_pool);
    if (bm25_results.empty() && vsm_results.empty()) return {};

    double max_bm25 = bm25_results.empty() ? 0.0 : bm25_results.front().second;
    double max_vsm = vsm_results.empty() ? 0.0 : vsm_results.front().second;

    std::unordered_map<std::string, double> combined;
    if (max_bm25 > 0.0) {
        for (auto& ds : bm25_results) combined[ds.first] += alpha * (ds.second / max_bm25);
    }
    if (max_vsm > 0.0) {
        for (auto& ds : vsm_results) combined[ds.first] += (1.0 - alpha) * (ds.second / max_vsm);
    }

    std::vector<std::pair<std::string, double>> scored(combined.begin(), combined.end());
    int kk = std::min<int>(k, static_cast<int>(scored.size()));
    std::partial_sort(scored.begin(), scored.begin() + kk, scored.end(),
                       [](const auto& a, const auto& b) {
                           if (a.second != b.second) return a.second > b.second;
                           return a.first < b.first;
                       });
    scored.resize(kk);
    return scored;
}

std::vector<std::pair<std::string, double>> fusion_rrf_score(const InvertedIndex& index, const std::string& query,
                                                               int k, double k1, double b, double lambda_vsm,
                                                               double c, int candidate_pool) {
    auto bm25_results = bm25_score(index, query, candidate_pool, k1, b);
    auto vsm_results = vsm_score(index, query, candidate_pool);
    if (bm25_results.empty() && vsm_results.empty()) return {};

    std::unordered_map<std::string, double> combined;
    for (size_t i = 0; i < bm25_results.size(); ++i) {
        combined[bm25_results[i].first] += 1.0 / (c + static_cast<double>(i + 1));
    }
    for (size_t i = 0; i < vsm_results.size(); ++i) {
        combined[vsm_results[i].first] += lambda_vsm / (c + static_cast<double>(i + 1));
    }

    std::vector<std::pair<std::string, double>> scored(combined.begin(), combined.end());
    int kk = std::min<int>(k, static_cast<int>(scored.size()));
    std::partial_sort(scored.begin(), scored.begin() + kk, scored.end(),
                       [](const auto& a, const auto& b) {
                           if (a.second != b.second) return a.second > b.second;
                           return a.first < b.first;
                       });
    scored.resize(kk);
    return scored;
}

namespace {

uint32_t min_pair_distance(const uint32_t* a, uint32_t na, const uint32_t* b, uint32_t nb) {
    uint32_t best = std::numeric_limits<uint32_t>::max();
    uint32_t i = 0, j = 0;
    while (i < na && j < nb) {
        uint32_t diff = a[i] > b[j] ? a[i] - b[j] : b[j] - a[i];
        if (diff < best) best = diff;
        if (a[i] < b[j]) ++i; else ++j;
    }
    return best;
}

double discrete_bonus(uint32_t span) {
    if (span == 1) return 1.0;
    if (span <= 3) return 0.5;
    if (span <= 8) return 0.2;
    return 0.0;
}

}  // namespace

std::vector<std::pair<std::string, double>> proximity_score(const InvertedIndex& index, const std::string& query,
                                                              int k, double k1, double b, double lambda,
                                                              const std::string& mode) {
    if (!index.has_positions())
        throw std::runtime_error("proximity_score: index has no positional data (build with "
                                  "capture_positions=true and save/load with_positions=true)");

    std::vector<std::string> tokens = index.analyze(query);
    if (tokens.empty() || k <= 0) return {};

    std::unordered_map<std::string, uint32_t> qtf;
    for (auto& t : tokens) ++qtf[t];
    std::vector<std::string> distinct_terms;
    distinct_terms.reserve(qtf.size());
    for (auto& kv : qtf) distinct_terms.push_back(kv.first);
    const size_t num_terms = distinct_terms.size();

    const uint32_t N = index.num_docs();
    const double avgdl = index.avgdl();
    std::vector<double>& scratch = index.score_scratch();
    std::vector<uint8_t>& flags = index.touched_flags();
    std::vector<uint32_t> touched;

    // term index -> {doc -> (positions ptr, count)}, gathered while
    // computing BM25 so the postings are only walked once.
    std::vector<std::unordered_map<uint32_t, std::pair<const uint32_t*, uint32_t>>> term_doc_positions(num_terms);

    for (size_t ti = 0; ti < num_terms; ++ti) {
        const std::string& term = distinct_terms[ti];
        uint32_t query_tf = qtf[term];
        uint32_t df = index.document_frequency(term);
        if (df == 0) continue;
        double idf = std::log((static_cast<double>(N) - df + 0.5) / (df + 0.5) + 1.0);

        uint32_t count = 0;
        const Posting* postings = index.postings_for(term, count);
        for (uint32_t i = 0; i < count; ++i) {
            uint32_t doc = postings[i].doc;
            uint32_t tf = postings[i].tf;
            double dl = static_cast<double>(index.doc_length(doc));
            double denom = tf + k1 * (1.0 - b + b * (dl / avgdl));
            double contribution = idf * (tf * (k1 + 1.0)) / denom;
            if (!flags[doc]) {
                flags[doc] = 1;
                touched.push_back(doc);
            }
            scratch[doc] += query_tf * contribution;

            term_doc_positions[ti][doc] = {index.positions_at(postings, i), tf};
        }
    }

    std::vector<std::pair<uint32_t, double>> scored;
    scored.reserve(touched.size());
    for (uint32_t doc : touched) {
        uint32_t best_span = std::numeric_limits<uint32_t>::max();
        for (size_t a = 0; a < num_terms; ++a) {
            auto ita = term_doc_positions[a].find(doc);
            if (ita == term_doc_positions[a].end()) continue;
            for (size_t bi = a + 1; bi < num_terms; ++bi) {
                auto itb = term_doc_positions[bi].find(doc);
                if (itb == term_doc_positions[bi].end()) continue;
                uint32_t d = min_pair_distance(ita->second.first, ita->second.second, itb->second.first, itb->second.second);
                if (d < best_span) best_span = d;
            }
        }
        double prox = 0.0;
        if (best_span != std::numeric_limits<uint32_t>::max()) {
            prox = (mode == "discrete") ? discrete_bonus(best_span) : 1.0 / (1.0 + static_cast<double>(best_span));
        }
        scored.emplace_back(doc, scratch[doc] + lambda * prox);
    }
    for (uint32_t doc : touched) {
        scratch[doc] = 0.0;
        flags[doc] = 0;
    }

    return top_k_from_scored(scored, index, k);
}

namespace {

// Runs one BM25 accumulation pass, adding `weight * contribution` (not
// just `query_tf * contribution`) for each term in `term_weights`
// (term -> weight) into `scratch`/`touched`/`flags`. Shared by both
// passes of prf_score() below (original-query terms at weight=query_tf,
// expansion terms at weight=expansion_weight) so the two passes can't
// drift apart.
void accumulate_bm25(const InvertedIndex& index, const std::unordered_map<std::string, double>& term_weights,
                      double k1, double b, std::vector<double>& scratch, std::vector<uint8_t>& flags,
                      std::vector<uint32_t>& touched, double plus_delta = 0.0) {
    const uint32_t N = index.num_docs();
    // K_d = k1*(1-b+b*dl/avgdl) precomputed once per doc (PLAN P12 §17.4):
    // the matched-posting denominator is then just tf + Kd[doc].
    const std::vector<double>& Kd = index.bm25_doc_denom(k1, b);
    const double k1p1 = k1 + 1.0;
    for (auto& kv : term_weights) {
        const std::string& term = kv.first;
        const double weight = kv.second;
        uint32_t df = index.document_frequency(term);
        if (df == 0) continue;
        const double idf_w = weight * std::log((static_cast<double>(N) - df + 0.5) / (df + 0.5) + 1.0);

        uint32_t count = 0;
        const Posting* postings = index.postings_for(term, count);
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t doc = postings[i].doc;
            const double tf = static_cast<double>(postings[i].tf);
            if (!flags[doc]) {
                flags[doc] = 1;
                touched.push_back(doc);
            }
            // BM25+ (Lv & Zhai 2011): a flat delta added to the normalised
            // tf component for every matched term, lower-bounding a match's
            // contribution regardless of document length. The base term is
            // written exactly as before so plus_delta == 0 is bit-identical
            // to Okapi BM25 (the fusion byte-identity test depends on this).
            scratch[doc] += idf_w * (tf * k1p1) / (tf + Kd[doc]);
            if (plus_delta != 0.0) scratch[doc] += idf_w * plus_delta;
        }
    }
}

}  // namespace

std::vector<std::pair<std::string, double>> prf_score(const InvertedIndex& index, const std::string& query, int k,
                                                        double k1, double b, int feedback_docs, int expansion_terms,
                                                        double expansion_weight, int dedup_hamming,
                                                        int final_dedup_hamming, double final_dedup_penalty,
                                                        double alias_weight, int engine) {
    std::vector<std::string> orig_tokens = index.analyze(query);
    if (orig_tokens.empty() || k <= 0) return {};

    std::unordered_map<std::string, uint32_t> orig_qtf;
    for (auto& t : orig_tokens) ++orig_qtf[t];
    std::unordered_map<std::string, double> orig_weights;
    for (auto& kv : orig_qtf) orig_weights[kv.first] = static_cast<double>(kv.second);

    // PLAN P10: corpus-derived acronym alias expansion (never replaces a
    // query term, added at a low weight so it can't dominate).
    if (alias_weight > 0.0 && !index.aliases().empty()) {
        std::vector<std::string> add;
        for (const auto& kv : orig_qtf)
            if (const auto* ph = index.alias_for(kv.first))
                for (const auto& t : *ph) add.push_back(t);
        for (const auto& akv : index.aliases()) {
            bool all_present = !akv.second.empty();
            for (const auto& t : akv.second)
                if (!orig_qtf.count(t)) { all_present = false; break; }
            if (all_present) add.push_back(akv.first);
        }
        for (const auto& t : add)
            if (!orig_qtf.count(t) && !orig_weights.count(t)) orig_weights[t] = alias_weight;
    }

    const uint32_t N = index.num_docs();
    std::vector<double>& scratch = index.score_scratch();
    std::vector<uint8_t>& flags = index.touched_flags();
    std::vector<uint32_t> touched;

    // ---- Phase 1: initial retrieval, internal ids (avoids an
    // ---- external<->internal round trip before phase 2 needs them). ----
    // engine 0: exhaustive dense accumulator. engine 1: MaxScore top-k
    // (PLAN P11) -- proven to return the identical top-k, just faster.
    std::vector<std::pair<uint32_t, double>> initial;
    if (engine == 1) {
        const int scan = dedup_hamming > 0 ? std::max(feedback_docs * 6, feedback_docs + 60) : feedback_docs;
        initial = weighted_bm25_maxscore_internal(index, orig_weights, k1, b, scan);
    } else {
        accumulate_bm25(index, orig_weights, k1, b, scratch, flags, touched);
        initial.reserve(touched.size());
        for (uint32_t doc : touched) initial.emplace_back(doc, scratch[doc]);
        for (uint32_t doc : touched) {
            scratch[doc] = 0.0;
            flags[doc] = 0;
        }
        touched.clear();
    }

    int fb_k = std::min<int>(feedback_docs, static_cast<int>(initial.size()));
    if (fb_k == 0) return {};

    const auto score_cmp = [](const std::pair<uint32_t, double>& a, const std::pair<uint32_t, double>& b) {
        if (a.second != b.second) return a.second > b.second;
        return a.first < b.first;
    };

    // Select the fb_k feedback docs. Default: the top fb_k by score.
    // dedup_hamming > 0 (PLAN P2 §7.1): walk further down the ranking and
    // skip any doc whose 64-bit SimHash is within `dedup_hamming` of an
    // already-accepted feedback doc, so a cluster of near-duplicate papers
    // contributes its vocabulary once, not fb_k times.
    std::vector<uint32_t> fb_docs;
    fb_docs.reserve(fb_k);
    if (dedup_hamming <= 0) {
        std::partial_sort(initial.begin(), initial.begin() + fb_k, initial.end(), score_cmp);
        for (int i = 0; i < fb_k; ++i) fb_docs.push_back(initial[i].first);
    } else {
        index.ensure_simhash();
        const int scan = std::min<int>(static_cast<int>(initial.size()), std::max(fb_k * 6, fb_k + 60));
        std::partial_sort(initial.begin(), initial.begin() + scan, initial.end(), score_cmp);
        for (int i = 0; i < scan && static_cast<int>(fb_docs.size()) < fb_k; ++i) {
            const uint64_t h = index.simhash(initial[i].first);
            bool dup = false;
            for (uint32_t a : fb_docs)
                if (__builtin_popcountll(h ^ index.simhash(a)) <= dedup_hamming) { dup = true; break; }
            if (!dup) fb_docs.push_back(initial[i].first);
        }
    }
    fb_k = static_cast<int>(fb_docs.size());

    // ---- Phase 2: candidate expansion terms from the feedback set. ----
    // Distinct-feedback-doc count, not summed raw term frequency: a term
    // needs to recur ACROSS the feedback set to score well, so one
    // document repeating a term many times can't alone manufacture a
    // strong candidate (concretely: this corpus has near-duplicate
    // documents, which was otherwise letting one paper's incidental
    // details -- e.g. a country name mentioned in its title -- look like
    // a topically important expansion term).
    index.ensure_forward_index();
    std::unordered_map<uint32_t, uint32_t> feedback_doc_count;  // term_id -> # feedback docs containing it
    for (uint32_t doc : fb_docs) {
        for (auto& term_tf : index.forward_terms(doc)) {
            feedback_doc_count[term_tf.first] += 1;
        }
    }

    // A term needs to recur across roughly a third of the feedback set to
    // even be considered -- without this, an extremely rare corpus-wide
    // term (very high IDF) can dominate purely by coincidentally
    // appearing in 2 of the feedback docs, which is weak evidence, not
    // strong: e.g. "treemap"/"voronoi" (corpus df=2-4, idf>11, one
    // feedback document happens to use those visualization terms) scored
    // higher than "wuhan"/"pandem" (idf~2-4 but present in half the
    // feedback set) before this threshold was added.
    uint32_t min_doc_support = std::max(2u, static_cast<uint32_t>(std::ceil(0.3 * fb_k)));

    std::vector<std::pair<uint32_t, double>> candidates;  // term_id, informativeness
    candidates.reserve(feedback_doc_count.size());
    for (auto& kv : feedback_doc_count) {
        if (kv.second < min_doc_support) continue;
        const std::string& term_str = index.term_for_id(kv.first);
        if (orig_qtf.count(term_str)) continue;  // don't "expand" with a term already in the query
        bool all_digits = !term_str.empty() &&
                           std::all_of(term_str.begin(), term_str.end(), [](char c) { return c >= '0' && c <= '9'; });
        if (all_digits) continue;  // numeric tokens are essentially never meaningful expansion evidence
        uint32_t df = index.document_frequency(term_str);
        if (df == 0) continue;
        double idf = std::log((static_cast<double>(N) - df + 0.5) / (df + 0.5) + 1.0);
        if (idf <= 0.0) continue;  // near-universal term, no discriminative value
        candidates.emplace_back(kv.first, static_cast<double>(kv.second) * idf);
    }
    int m = std::min<int>(expansion_terms, static_cast<int>(candidates.size()));
    std::partial_sort(candidates.begin(), candidates.begin() + m, candidates.end(),
                       [](const auto& a, const auto& b) { return a.second > b.second; });
    candidates.resize(m);

    // ---- Phase 3: re-score with original + expansion terms. ----
    std::unordered_map<std::string, double> final_weights = orig_weights;
    for (auto& term_id_score : candidates) {
        final_weights[index.term_for_id(term_id_score.first)] = expansion_weight;
    }

    const int need = final_dedup_hamming > 0 ? std::max(k, 60) : k;
    std::vector<std::pair<uint32_t, double>> scored;
    if (engine == 1) {
        scored = weighted_bm25_maxscore_internal(index, final_weights, k1, b, need);
    } else {
        accumulate_bm25(index, final_weights, k1, b, scratch, flags, touched);
        scored.reserve(touched.size());
        for (uint32_t doc : touched) scored.emplace_back(doc, scratch[doc]);
        for (uint32_t doc : touched) {
            scratch[doc] = 0.0;
            flags[doc] = 0;
        }
    }

    return dedup_rerank(scored, index, k, final_dedup_hamming, final_dedup_penalty, 60);
}

namespace {

// Shared phase 1 for rm3_score/bo1_score: run plain BM25 over the original
// analyzed query terms and return the top `feedback_docs` (internal doc
// id, score) pairs, score-descending. Leaves scratch/flags clean.
std::vector<std::pair<uint32_t, double>> feedback_set(const InvertedIndex& index,
                                                      const std::unordered_map<std::string, uint32_t>& orig_qtf,
                                                      double k1, double b, int feedback_docs,
                                                      double plus_delta = 0.0,
                                                      const LeadUpstream* lead = nullptr) {
    std::unordered_map<std::string, double> orig_weights;
    for (auto& kv : orig_qtf) orig_weights[kv.first] = static_cast<double>(kv.second);

    std::vector<double>& scratch = index.score_scratch();
    std::vector<uint8_t>& flags = index.touched_flags();
    std::vector<uint32_t> touched;
    accumulate_bm25(index, orig_weights, k1, b, scratch, flags, touched, plus_delta);

    // PHASE 1: additive upstream lead/title bonus on the first-pass BM25
    // score, before feedback-doc selection. A query term in lead(d) is by
    // construction a term of d, so d is already in `touched` -- no new
    // docs enter the pool, only their scores move.
    if (lead && lead->w != 0.0 && lead->q_mass > 0.0 && !lead->q_ids.empty() && index.has_lead_terms()) {
        const double scale = lead->w / lead->q_mass;
        for (uint32_t doc : touched) {
            const std::vector<uint32_t>& lt = index.lead_terms(doc);
            if (lt.empty()) continue;
            double hit = 0.0;
            for (std::size_t j = 0; j < lead->q_ids.size(); ++j)
                if (std::binary_search(lt.begin(), lt.end(), lead->q_ids[j])) hit += lead->q_idf[j];
            if (hit != 0.0) scratch[doc] += scale * hit;
        }
    }

    std::vector<std::pair<uint32_t, double>> initial;
    initial.reserve(touched.size());
    for (uint32_t doc : touched) initial.emplace_back(doc, scratch[doc]);
    for (uint32_t doc : touched) {
        scratch[doc] = 0.0;
        flags[doc] = 0;
    }

    int fb_k = std::min<int>(feedback_docs, static_cast<int>(initial.size()));
    if (fb_k <= 0) return {};
    std::partial_sort(initial.begin(), initial.begin() + fb_k, initial.end(),
                       [](const auto& a, const auto& b) {
                           if (a.second != b.second) return a.second > b.second;
                           return a.first < b.first;
                       });
    initial.resize(fb_k);
    return initial;
}

// Final ranking pass shared by rm3_score/bo1_score: weighted BM25 over
// `weights` (term string -> weight), top k by external id.
std::vector<std::pair<std::string, double>> weighted_bm25_topk(const InvertedIndex& index,
                                                               const std::unordered_map<std::string, double>& weights,
                                                               double k1, double b, int k, double plus_delta = 0.0) {
    std::vector<double>& scratch = index.score_scratch();
    std::vector<uint8_t>& flags = index.touched_flags();
    std::vector<uint32_t> touched;
    accumulate_bm25(index, weights, k1, b, scratch, flags, touched, plus_delta);

    std::vector<std::pair<uint32_t, double>> scored;
    scored.reserve(touched.size());
    for (uint32_t doc : touched) scored.emplace_back(doc, scratch[doc]);
    for (uint32_t doc : touched) {
        scratch[doc] = 0.0;
        flags[doc] = 0;
    }
    return top_k_from_scored(scored, index, k);
}

// Weighted BM25 over a fixed candidate `pool` only: for each pooled doc,
// walk its forward-index terms once and sum the contributions of the
// terms present in `weights`. Identical BM25 arithmetic to
// weighted_bm25_topk (K_d precompute, same tie-break) -- it just never
// touches a document outside `pool`. O(pool * avg distinct terms/doc)
// instead of O(sum of weight-term postings).
// Score every doc in `pool` by weighted BM25 (see weighted_bm25_pool) and
// return the internal (doc, score) pairs, score-descending, doc-id tie-
// break -- no external-id conversion, no top-k cut. Used by
// feedback_lab_score's fused-seed construction.
std::vector<std::pair<uint32_t, double>> weighted_bm25_pool_internal(
        const InvertedIndex& index, const std::unordered_map<std::string, double>& weights,
        double k1, double b, const std::vector<uint32_t>& pool) {
    index.ensure_forward_index();
    const std::vector<double>& Kd = index.bm25_doc_denom(k1, b);
    const double k1p1 = k1 + 1.0;
    std::unordered_map<uint32_t, double> widf;
    widf.reserve(weights.size());
    for (const auto& kv : weights) {
        const int64_t id = index.term_id_for(kv.first);
        if (id < 0) continue;
        widf[static_cast<uint32_t>(id)] = kv.second * index.term_idf(static_cast<uint32_t>(id));
    }
    std::vector<std::pair<uint32_t, double>> scored;
    scored.reserve(pool.size());
    for (uint32_t doc : pool) {
        double s = 0.0;
        for (const auto& term_tf : index.forward_terms(doc)) {
            auto it = widf.find(term_tf.first);
            if (it == widf.end()) continue;
            const double tf = static_cast<double>(term_tf.second);
            s += it->second * (tf * k1p1) / (tf + Kd[doc]);
        }
        scored.emplace_back(doc, s);
    }
    std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) {
        if (a.second != b.second) return a.second > b.second;
        return a.first < b.first;
    });
    return scored;
}

std::vector<std::pair<std::string, double>> weighted_bm25_pool(
        const InvertedIndex& index, const std::unordered_map<std::string, double>& weights,
        double k1, double b, int k, const std::vector<uint32_t>& pool, double plus_delta = 0.0) {
    index.ensure_forward_index();
    const std::vector<double>& Kd = index.bm25_doc_denom(k1, b);
    const double k1p1 = k1 + 1.0;
    std::unordered_map<uint32_t, double> widf;  // term_id -> weight * idf
    widf.reserve(weights.size());
    for (const auto& kv : weights) {
        const int64_t id = index.term_id_for(kv.first);
        if (id < 0) continue;
        widf[static_cast<uint32_t>(id)] = kv.second * index.term_idf(static_cast<uint32_t>(id));
    }
    std::vector<std::pair<uint32_t, double>> scored;
    scored.reserve(pool.size());
    for (uint32_t doc : pool) {
        double s = 0.0;
        for (const auto& term_tf : index.forward_terms(doc)) {
            auto it = widf.find(term_tf.first);
            if (it == widf.end()) continue;
            const double tf = static_cast<double>(term_tf.second);
            s += it->second * (tf * k1p1) / (tf + Kd[doc]);
            if (plus_delta != 0.0) s += it->second * plus_delta;
        }
        scored.emplace_back(doc, s);
    }
    return top_k_from_scored(scored, index, k);
}

bool is_all_digits(const std::string& s) {
    return !s.empty() && std::all_of(s.begin(), s.end(), [](char c) { return c >= '0' && c <= '9'; });
}

// Dense O(1) replacement for an unordered_map<term_id, double> that is
// filled with a handful of entries per query and then probed once per
// forward-index posting of every pooled document (tens of thousands of
// probes). Generation-stamped: a slot counts as "set this query" only
// when gen_[tid] == cur_, so there is no per-query O(vocab) clear. Held
// as a function-local static on the single-threaded query path; re-sized
// and zeroed only when the backing index (hence vocab) changes.
struct TermWeightScratch {
    const void* owner = nullptr;
    uint32_t cur = 0;
    std::vector<uint32_t> gen;
    std::vector<double> val;
    void begin(const InvertedIndex& index) {
        const uint32_t V = index.vocab_size();
        if (owner != &index || gen.size() != V) {
            owner = &index;
            gen.assign(V, 0);
            val.assign(V, 0.0);
            cur = 0;
        }
        if (++cur == 0) {  // 2^32-query wrap (never in practice) -- restamp
            std::fill(gen.begin(), gen.end(), 0);
            cur = 1;
        }
    }
    void set(uint32_t tid, double v) {
        gen[tid] = cur;
        val[tid] = v;
    }
    bool get(uint32_t tid, double& v) const {
        if (gen[tid] != cur) return false;
        v = val[tid];
        return true;
    }
};

}  // namespace

std::vector<std::pair<std::string, double>> rm3_score(const InvertedIndex& index, const std::string& query, int k,
                                                        double k1, double b, int feedback_docs, int feedback_terms,
                                                        double lambda_orig, double mu, double temp,
                                                        bool rank_weight, double rank_c,
                                                        double idf_weight, double min_support, int rescore_pool,
                                                        int adapt_target) {
    std::vector<std::string> orig_tokens = index.analyze(query);
    if (orig_tokens.empty() || k <= 0) return {};

    std::unordered_map<std::string, uint32_t> orig_qtf;
    for (auto& t : orig_tokens) ++orig_qtf[t];
    const double total_q = static_cast<double>(orig_tokens.size());

    // rescore_pool > 0 (PLAN P11 / latency): the final weighted-BM25 pass
    // scores only the first-pass BM25 top-`rescore_pool` documents (looked
    // up through the forward index) instead of walking every expansion
    // term's whole postings list. Exact BM25 for every pooled doc; only
    // docs the original query barely matched are omitted, and RM3 would
    // not rank those highly anyway. Used by the shipped PRF ⊕ RM3 fusion.
    const int pool_n = rescore_pool > 0 ? std::max(feedback_docs, rescore_pool) : feedback_docs;
    auto initial = feedback_set(index, orig_qtf, k1, b, pool_n);

    // No feedback docs -> fall back to plain (unexpanded) weighted BM25.
    std::unordered_map<std::string, double> final_weights;
    for (auto& kv : orig_qtf) final_weights[kv.first] = static_cast<double>(kv.second);
    if (initial.empty())
        return weighted_bm25_topk(index, final_weights, k1, b, k);

    const int F = std::min<int>(feedback_docs, static_cast<int>(initial.size()));

    // ---- feedback-doc posterior P(d|q) ----
    std::vector<double> pdq(F);
    if (rank_weight) {
        double s = 0.0;
        for (int i = 0; i < F; ++i) { pdq[i] = 1.0 / (rank_c + i + 1.0); s += pdq[i]; }
        for (int i = 0; i < F; ++i) pdq[i] /= s;
    } else {
        const double max_score = initial[0].second;
        const double t = temp > 1e-9 ? temp : 1e-9;
        double s = 0.0;
        for (int i = 0; i < F; ++i) { pdq[i] = std::exp((initial[i].second - max_score) / t); s += pdq[i]; }
        for (int i = 0; i < F; ++i) pdq[i] /= s;
    }

    // ---- relevance model P(w|R) = sum_d P(w|d) P(d|q) ----
    index.ensure_forward_index();  // also ensures term ids / CTF
    const double C = static_cast<double>(index.total_tokens());
    // Factor the Dirichlet model into a document-specific observed-TF
    // part and one collection-background part shared by every candidate:
    //
    //   sum_d P(d|q) * (tf(w,d) + mu*P(w|C)) / (dl(d)+mu)
    // = sum_d P(d|q) * tf(w,d)/(dl(d)+mu)
    //   + P(w|C) * sum_d P(d|q) * mu/(dl(d)+mu).
    //
    // Iterating only a document's forward terms is important for speed,
    // but the previous implementation also added the background only in
    // documents where w was present.  That silently omitted the smoothed
    // contribution from every feedback document with tf(w,d)==0.  The
    // factorisation below includes those absent-term contributions in
    // O(total feedback-document terms + candidate terms), rather than
    // O(feedback documents * vocabulary).
    std::unordered_map<uint32_t, double> pwr_observed;    // term_id -> sum_d P(d|q)*tf/(dl+mu)
    std::unordered_map<uint32_t, uint32_t> doc_support;   // term_id -> # feedback docs containing it
    double background_mass = 0.0;                        // sum_d P(d|q)*mu/(dl+mu)
    for (int i = 0; i < F; ++i) {
        const uint32_t doc = initial[i].first;
        const double dl = static_cast<double>(index.doc_length(doc));
        const double denom = dl + mu;
        const double wd = pdq[i];
        background_mass += wd * mu / denom;
        for (auto& term_tf : index.forward_terms(doc)) {
            const uint32_t tid = term_tf.first;
            pwr_observed[tid] += wd * static_cast<double>(term_tf.second) / denom;
            doc_support[tid] += 1;
        }
    }

    // ---- candidate filtering + top `feedback_terms` ----
    // Selection score = P(w|R) * IDF(w)^idf_weight. idf_weight=0 is
    // textbook RM3; idf_weight>0 pulls the model toward the same
    // collection-rarity signal that makes the heuristic prf_score strong
    // on this corpus. min_support (fraction of the F feedback docs a term
    // must appear in) is the PRF topic-drift guard, off at 0.
    const uint32_t min_sup = min_support > 0.0
        ? std::max(1u, static_cast<uint32_t>(std::ceil(min_support * F)))
        : 1u;
    std::vector<std::pair<uint32_t, double>> cands;
    cands.reserve(pwr_observed.size());
    for (auto& kv : pwr_observed) {
        if (doc_support[kv.first] < min_sup) continue;
        const std::string& s = index.term_for_id(kv.first);
        if (s.size() <= 1) continue;
        if (orig_qtf.count(s)) continue;          // query terms carried by the original model
        if (is_all_digits(s)) continue;
        const double idf = index.term_idf(kv.first);
        if (idf <= 0.0) continue;
        const double pwc = static_cast<double>(index.term_ctf(kv.first)) / C;
        const double pwr = kv.second + pwc * background_mass;
        double sel = pwr;
        if (idf_weight > 0.0) sel *= std::pow(idf, idf_weight);
        cands.emplace_back(kv.first, sel);
    }
    const int M = std::min<int>(feedback_terms, static_cast<int>(cands.size()));
    if (M > 0) {
        std::partial_sort(cands.begin(), cands.begin() + M, cands.end(),
                           [](const auto& a, const auto& b) { return a.second > b.second; });
        cands.resize(M);
    } else {
        cands.clear();
    }

    double rsum = 0.0;
    for (auto& c : cands) rsum += c.second;
    if (rsum <= 0.0) rsum = 1.0;

    // ---- adaptive original-query preservation (generalization endgame) ----
    // When the feedback set yields far fewer than `adapt_target` surviving
    // expansion candidates, its evidence is thin (this is the terse /
    // sparse-relevance failure mode -- e.g. Quora, where the support gate
    // leaves 1-2 candidates while every richer workload keeps all 15). The
    // rescale below otherwise puts a fixed |Q|*(1-lambda)/lambda units of
    // expansion mass on those 1-2 terms regardless of how few there are.
    // Shrinking (1-lambda) toward 0 as M/adapt_target -> 0 makes RM3 fall
    // back to the (rescaled) original query. adapt_target=0 disables it,
    // and M >= adapt_target is byte-identical to the frozen model.
    double lambda_eff = lambda_orig;
    if (adapt_target > 0) {
        const double shrink = std::min(1.0, static_cast<double>(M) / static_cast<double>(adapt_target));
        lambda_eff = 1.0 - (1.0 - lambda_orig) * shrink;
    }

    // ---- RM3 interpolation ----
    for (auto& kv : orig_qtf) {
        const double porig = static_cast<double>(kv.second) / total_q;
        final_weights[kv.first] = lambda_eff * porig;
    }
    for (auto& c : cands) {
        const double prm = c.second / rsum;
        final_weights[index.term_for_id(c.first)] += (1.0 - lambda_eff) * prm;
    }
    // Scale so the original-query weight mass == |Q| (BM25 score magnitude
    // stays comparable across queries; ranking within a query is
    // scale-invariant but stable magnitudes matter once this is fused).
    double omass = 0.0;
    for (auto& kv : orig_qtf) omass += final_weights[kv.first];
    const double scale = omass > 1e-12 ? total_q / omass : 1.0;
    for (auto& kv : final_weights) kv.second *= scale;

    if (rescore_pool > 0) {
        std::vector<uint32_t> pool;
        const int np = std::min<int>(rescore_pool, static_cast<int>(initial.size()));
        pool.reserve(np);
        for (int i = 0; i < np; ++i) pool.push_back(initial[i].first);
        return weighted_bm25_pool(index, final_weights, k1, b, k, pool);
    }
    return weighted_bm25_topk(index, final_weights, k1, b, k);
}

std::vector<std::pair<std::string, double>> rm3_lab(
        const InvertedIndex& index, const std::string& query, int k, double k1f, double bf, double k1n, double bn,
        int feedback_docs, int feedback_terms, double lambda_orig, double mu, int posterior_mode, double temp,
        double rank_c, double idf_weight, double min_support, int adapt_target, bool qmass_rescale,
        int min_df, double max_df_frac, double weight_cap, int first_pass_depth, int rescore_pool,
        int fb_terms_per_doc, double bmp_delta) {
    std::vector<std::string> orig_tokens = index.analyze(query);
    if (orig_tokens.empty() || k <= 0) return {};
    std::unordered_map<std::string, uint32_t> orig_qtf;
    for (auto& t : orig_tokens) ++orig_qtf[t];
    const double total_q = static_cast<double>(orig_tokens.size());

    const int depth = std::max({feedback_docs, first_pass_depth, rescore_pool});
    auto initial = feedback_set(index, orig_qtf, k1f, bf, depth, bmp_delta);

    std::unordered_map<std::string, double> final_weights;
    for (auto& kv : orig_qtf) final_weights[kv.first] = static_cast<double>(kv.second);
    if (initial.empty()) return weighted_bm25_topk(index, final_weights, k1n, bn, k, bmp_delta);

    const int F = std::min<int>(feedback_docs, static_cast<int>(initial.size()));
    std::vector<double> pdq(F);
    if (posterior_mode == 1) {
        double s = 0.0;
        for (int i = 0; i < F; ++i) { pdq[i] = 1.0 / (rank_c + i + 1.0); s += pdq[i]; }
        for (int i = 0; i < F; ++i) pdq[i] /= s;
    } else if (posterior_mode == 2) {
        for (int i = 0; i < F; ++i) pdq[i] = 1.0 / F;
    } else if (posterior_mode == 3) {
        // raw first-pass-score proportional: w_i = max(s_i,0) / sum_j max(s_j,0)
        // (raw feedback-document weighting -- no softmax exponentiation).
        double s = 0.0;
        for (int i = 0; i < F; ++i) { pdq[i] = std::max(0.0, initial[i].second); s += pdq[i]; }
        if (s > 1e-12) { for (int i = 0; i < F; ++i) pdq[i] /= s; }
        else { for (int i = 0; i < F; ++i) pdq[i] = 1.0 / F; }
    } else {
        const double mx = initial[0].second;
        const double t = temp > 1e-9 ? temp : 1e-9;
        double s = 0.0;
        for (int i = 0; i < F; ++i) { pdq[i] = std::exp((initial[i].second - mx) / t); s += pdq[i]; }
        for (int i = 0; i < F; ++i) pdq[i] /= s;
    }

    index.ensure_forward_index();
    const double C = static_cast<double>(index.total_tokens());
    const double N = static_cast<double>(index.num_docs());
    std::unordered_map<uint32_t, double> pwr_observed;
    std::unordered_map<uint32_t, uint32_t> doc_support;
    double background_mass = 0.0;
    for (int i = 0; i < F; ++i) {
        const uint32_t doc = initial[i].first;
        const double denom = static_cast<double>(index.doc_length(doc)) + mu;
        const double wd = pdq[i];
        background_mass += wd * mu / denom;
        const auto& fwd = index.forward_terms(doc);
        if (fb_terms_per_doc > 0 && static_cast<int>(fwd.size()) > fb_terms_per_doc) {
            // Phase C: this feedback doc contributes only its top
            // `fb_terms_per_doc` terms by tf * idf (a per-document
            // salient-term restriction), instead of its whole vocabulary.
            std::vector<std::pair<uint32_t, double>> salient;
            salient.reserve(fwd.size());
            for (auto& tt : fwd) {
                const double idf = index.term_idf(tt.first);
                salient.emplace_back(tt.first, static_cast<double>(tt.second) * std::max(0.0, idf));
            }
            std::partial_sort(salient.begin(), salient.begin() + fb_terms_per_doc, salient.end(),
                               [](const auto& a, const auto& b) { return a.second > b.second; });
            std::unordered_map<uint32_t, uint32_t> keep;
            for (int j = 0; j < fb_terms_per_doc; ++j) keep[salient[j].first] = 1;
            for (auto& tt : fwd) {
                if (!keep.count(tt.first)) continue;
                pwr_observed[tt.first] += wd * static_cast<double>(tt.second) / denom;
                doc_support[tt.first] += 1;
            }
        } else {
            for (auto& tt : fwd) {
                pwr_observed[tt.first] += wd * static_cast<double>(tt.second) / denom;
                doc_support[tt.first] += 1;
            }
        }
    }

    const uint32_t min_sup = min_support > 0.0
        ? std::max(1u, static_cast<uint32_t>(std::ceil(min_support * F))) : 1u;
    std::vector<std::pair<uint32_t, double>> cands;
    cands.reserve(pwr_observed.size());
    for (auto& kv : pwr_observed) {
        if (doc_support[kv.first] < min_sup) continue;
        const std::string& s = index.term_for_id(kv.first);
        if (s.size() <= 1 || orig_qtf.count(s) || is_all_digits(s)) continue;
        const double idf = index.term_idf(kv.first);
        if (idf <= 0.0) continue;
        const uint64_t df = index.document_frequency(s);
        if (min_df > 0 && df < static_cast<uint64_t>(min_df)) continue;
        if (max_df_frac > 0.0 && static_cast<double>(df) > max_df_frac * N) continue;
        const double pwc = static_cast<double>(index.term_ctf(kv.first)) / C;
        double sel = kv.second + pwc * background_mass;
        if (idf_weight > 0.0) sel *= std::pow(idf, idf_weight);
        cands.emplace_back(kv.first, sel);
    }
    const int M = std::min<int>(feedback_terms, static_cast<int>(cands.size()));
    if (M > 0) {
        std::partial_sort(cands.begin(), cands.begin() + M, cands.end(),
                           [](const auto& a, const auto& b) { return a.second > b.second; });
        cands.resize(M);
    } else {
        cands.clear();
    }
    double rsum = 0.0;
    for (auto& c : cands) rsum += c.second;
    if (rsum <= 0.0) rsum = 1.0;

    double lambda_eff = lambda_orig;
    if (adapt_target > 0) {
        const double shrink = std::min(1.0, static_cast<double>(M) / static_cast<double>(adapt_target));
        lambda_eff = 1.0 - (1.0 - lambda_orig) * shrink;
    }
    for (auto& kv : orig_qtf) {
        const double porig = static_cast<double>(kv.second) / total_q;
        final_weights[kv.first] = lambda_eff * porig;
    }
    for (auto& c : cands)
        final_weights[index.term_for_id(c.first)] += (1.0 - lambda_eff) * (c.second / rsum);

    if (qmass_rescale) {
        double omass = 0.0;
        for (auto& kv : orig_qtf) omass += final_weights[kv.first];
        const double scale = omass > 1e-12 ? total_q / omass : 1.0;
        for (auto& kv : final_weights) kv.second *= scale;
    }
    if (weight_cap > 0.0) {
        double omax = 0.0;
        for (auto& kv : orig_qtf) omax = std::max(omax, final_weights[kv.first]);
        const double cap = weight_cap * omax;
        for (auto& c : cands) {
            auto& w = final_weights[index.term_for_id(c.first)];
            if (w > cap) w = cap;
        }
    }

    if (rescore_pool > 0) {
        std::vector<uint32_t> pool;
        const int np = std::min<int>(rescore_pool, static_cast<int>(initial.size()));
        pool.reserve(np);
        for (int i = 0; i < np; ++i) pool.push_back(initial[i].first);
        return weighted_bm25_pool(index, final_weights, k1n, bn, k, pool, bmp_delta);
    }
    return weighted_bm25_topk(index, final_weights, k1n, bn, k, bmp_delta);
}

Rm3Diag rm3_diagnostics(const InvertedIndex& index, const std::string& query, double k1, double b, int feedback_docs,
                        int feedback_terms, double lambda_orig, double mu, double temp, bool rank_weight,
                        double rank_c, double idf_weight, double min_support, int rescore_pool, int adapt_target) {
    Rm3Diag out;
    out.lambda_orig = lambda_orig;
    out.lambda_eff = lambda_orig;
    out.expansion_shrink = 1.0;
    std::vector<std::string> orig_tokens = index.analyze(query);
    if (orig_tokens.empty()) return out;

    std::unordered_map<std::string, uint32_t> orig_qtf;
    for (auto& t : orig_tokens) ++orig_qtf[t];
    const double total_q = static_cast<double>(orig_tokens.size());
    out.total_query_tokens = total_q;

    // Original-query term stats + the term-id set for coverage.
    std::unordered_map<uint32_t, double> qterm_idf;  // term_id -> idf (for A(d,q))
    double q_idf_sum = 0.0;
    for (auto& kv : orig_qtf) {
        out.query_terms.push_back(kv.first);
        out.query_qtf.push_back(static_cast<int>(kv.second));
        const int64_t id = index.term_id_for(kv.first);
        const double idf = id >= 0 ? index.term_idf(static_cast<uint32_t>(id)) : 0.0;
        const uint64_t df = id >= 0 ? index.term_df(static_cast<uint32_t>(id)) : 0;
        out.query_idf.push_back(idf);
        out.query_df.push_back(df);
        if (id >= 0 && idf > 0.0) { qterm_idf[static_cast<uint32_t>(id)] = idf; q_idf_sum += idf; }
    }

    const int pool_n = rescore_pool > 0 ? std::max(feedback_docs, rescore_pool) : feedback_docs;
    auto initial = feedback_set(index, orig_qtf, k1, b, pool_n);
    if (initial.empty()) return out;

    for (int i = 0; i < std::min<int>(10, static_cast<int>(initial.size())); ++i)
        out.bm25_top10.push_back(index.external_id(initial[i].first));

    const int F = std::min<int>(feedback_docs, static_cast<int>(initial.size()));
    out.feedback_docs_used = F;

    std::vector<double> pdq(F);
    if (rank_weight) {
        double s = 0.0;
        for (int i = 0; i < F; ++i) { pdq[i] = 1.0 / (rank_c + i + 1.0); s += pdq[i]; }
        for (int i = 0; i < F; ++i) pdq[i] /= s;
    } else {
        const double max_score = initial[0].second;
        const double t = temp > 1e-9 ? temp : 1e-9;
        double s = 0.0;
        for (int i = 0; i < F; ++i) { pdq[i] = std::exp((initial[i].second - max_score) / t); s += pdq[i]; }
        for (int i = 0; i < F; ++i) pdq[i] /= s;
    }

    index.ensure_forward_index();
    const double C = static_cast<double>(index.total_tokens());
    out.collection_tokens = C;

    std::unordered_map<uint32_t, double> pwr_observed;
    std::unordered_map<uint32_t, uint32_t> doc_support;
    double background_mass = 0.0;
    for (int i = 0; i < F; ++i) {
        const uint32_t doc = initial[i].first;
        const double dl = static_cast<double>(index.doc_length(doc));
        const double denom = dl + mu;
        const double wd = pdq[i];
        background_mass += wd * mu / denom;
        double cov_idf = 0.0;
        for (auto& term_tf : index.forward_terms(doc)) {
            const uint32_t tid = term_tf.first;
            pwr_observed[tid] += wd * static_cast<double>(term_tf.second) / denom;
            doc_support[tid] += 1;
            auto qi = qterm_idf.find(tid);
            if (qi != qterm_idf.end()) cov_idf += qi->second;
        }
        out.fb_ext_ids.push_back(index.external_id(doc));
        out.fb_bm25.push_back(initial[i].second);
        out.fb_pdq.push_back(wd);
        out.fb_doclen.push_back(index.doc_length(doc));
        out.fb_qcoverage.push_back(q_idf_sum > 0.0 ? cov_idf / q_idf_sum : 0.0);
    }
    out.background_mass = background_mass;
    out.expansion_terms_scanned = static_cast<int>(pwr_observed.size());

    const uint32_t min_sup = min_support > 0.0
        ? std::max(1u, static_cast<uint32_t>(std::ceil(min_support * F)))
        : 1u;
    struct Cand { uint32_t tid; double sel, pwr, obs, pwc, idf; uint64_t df, ctf; uint32_t sup; };
    std::vector<Cand> cands;
    cands.reserve(pwr_observed.size());
    for (auto& kv : pwr_observed) {
        if (doc_support[kv.first] < min_sup) continue;
        const std::string& s = index.term_for_id(kv.first);
        if (s.size() <= 1) continue;
        if (orig_qtf.count(s)) continue;
        if (is_all_digits(s)) continue;
        const double idf = index.term_idf(kv.first);
        if (idf <= 0.0) continue;
        const double pwc = static_cast<double>(index.term_ctf(kv.first)) / C;
        const double pwr = kv.second + pwc * background_mass;
        double sel = pwr;
        if (idf_weight > 0.0) sel *= std::pow(idf, idf_weight);
        cands.push_back(Cand{kv.first, sel, pwr, kv.second, pwc, idf,
                             index.term_df(kv.first), index.term_ctf(kv.first), doc_support[kv.first]});
    }
    out.candidate_pool_size = static_cast<int>(cands.size());
    const int M = std::min<int>(feedback_terms, static_cast<int>(cands.size()));
    if (M > 0) {
        std::partial_sort(cands.begin(), cands.begin() + M, cands.end(),
                           [](const Cand& a, const Cand& b) { return a.sel > b.sel; });
        cands.resize(M);
    } else {
        cands.clear();
    }

    double rsum = 0.0;
    for (auto& c : cands) rsum += c.sel;
    if (rsum <= 0.0) rsum = 1.0;

    double lambda_eff = lambda_orig;
    if (adapt_target > 0) {
        out.expansion_shrink = std::min(1.0, static_cast<double>(M) / static_cast<double>(adapt_target));
        lambda_eff = 1.0 - (1.0 - lambda_orig) * out.expansion_shrink;
    }
    out.lambda_eff = lambda_eff;

    std::unordered_map<std::string, double> final_weights;
    for (auto& kv : orig_qtf) final_weights[kv.first] = lambda_eff * (static_cast<double>(kv.second) / total_q);
    for (auto& c : cands) final_weights[index.term_for_id(c.tid)] += (1.0 - lambda_eff) * (c.sel / rsum);
    double omass = 0.0;
    for (auto& kv : orig_qtf) omass += final_weights[kv.first];
    const double scale = omass > 1e-12 ? total_q / omass : 1.0;
    for (auto& kv : final_weights) kv.second *= scale;

    for (auto& c : cands) {
        out.exp_terms.push_back(index.term_for_id(c.tid));
        out.exp_sel.push_back(c.sel);
        out.exp_pwr.push_back(c.pwr);
        out.exp_pwr_observed.push_back(c.obs);
        out.exp_pwc.push_back(c.pwc);
        out.exp_idf.push_back(c.idf);
        out.exp_df.push_back(c.df);
        out.exp_ctf.push_back(c.ctf);
        out.exp_doc_support.push_back(c.sup);
        out.exp_prm.push_back(c.sel / rsum);
        out.exp_final_weight.push_back(final_weights[index.term_for_id(c.tid)]);
    }
    for (auto& kv : orig_qtf) out.orig_mass_final += final_weights[kv.first];
    for (auto& c : cands) out.exp_mass_final += final_weights[index.term_for_id(c.tid)];

    std::vector<std::pair<std::string, double>> ranking;
    if (rescore_pool > 0) {
        std::vector<uint32_t> pool;
        const int np = std::min<int>(rescore_pool, static_cast<int>(initial.size()));
        for (int i = 0; i < np; ++i) pool.push_back(initial[i].first);
        ranking = weighted_bm25_pool(index, final_weights, k1, b, 10, pool);
    } else {
        ranking = weighted_bm25_topk(index, final_weights, k1, b, 10);
    }
    for (auto& p : ranking) out.rm3_top10.push_back(p.first);
    return out;
}

std::vector<std::pair<std::string, double>> prf2_score(const InvertedIndex& index, const std::string& query, int k,
                                                        double k1, double b, int feedback_docs, int expansion_terms,
                                                        double expansion_weight, double support_frac,
                                                        bool rank_weight, double rank_c, bool tf_in_doc,
                                                        int weight_mode, int rescore_pool, double stab_demote,
                                                        double anchor_eta) {
    std::vector<std::string> orig_tokens = index.analyze(query);
    if (orig_tokens.empty() || k <= 0) return {};

    std::unordered_map<std::string, uint32_t> orig_qtf;
    for (auto& t : orig_tokens) ++orig_qtf[t];
    // Original-query IDF weights, for the feedback-doc anchor A(d,q).
    std::unordered_map<uint32_t, double> qterm_idf;
    double q_idf_sum = 0.0;
    if (anchor_eta > 0.0) {
        for (auto& kv : orig_qtf) {
            const int64_t id = index.term_id_for(kv.first);
            if (id < 0) continue;
            const double idf = index.term_idf(static_cast<uint32_t>(id));
            if (idf > 0.0) { qterm_idf[static_cast<uint32_t>(id)] = idf; q_idf_sum += idf; }
        }
    }

    const int pool_n = rescore_pool > 0 ? std::max(feedback_docs, rescore_pool) : feedback_docs;
    auto initial = feedback_set(index, orig_qtf, k1, b, pool_n);

    std::unordered_map<std::string, double> final_weights;
    for (auto& kv : orig_qtf) final_weights[kv.first] = static_cast<double>(kv.second);
    const auto finish = [&]() {
        if (rescore_pool > 0) {
            std::vector<uint32_t> pool;
            const int np = std::min<int>(rescore_pool, static_cast<int>(initial.size()));
            pool.reserve(np);
            for (int i = 0; i < np; ++i) pool.push_back(initial[i].first);
            return weighted_bm25_pool(index, final_weights, k1, b, k, pool);
        }
        return weighted_bm25_topk(index, final_weights, k1, b, k);
    };
    if (initial.empty())
        return weighted_bm25_topk(index, final_weights, k1, b, k);

    const int F = std::min<int>(feedback_docs, static_cast<int>(initial.size()));
    index.ensure_forward_index();

    // support signal: sum over feedback docs containing w of
    //   [rank_weight ? 1/(rank_c+rank) : 1] * [tf_in_doc ? 1+ln tf(w,d) : 1]
    // early_count: how many of the top feedback_docs/6 docs contain w --
    // the depth-stability signal (GENERALIZATION_AUDIT_LOG.md §L2). A term
    // present in >=2 of the very top feedback docs is topically central;
    // one that only appears once deeper feedback is admitted is demoted.
    std::unordered_map<uint32_t, double> support, anchored;
    std::unordered_map<uint32_t, uint32_t> doc_count;
    std::unordered_map<uint32_t, uint32_t> early_count;
    const int early_window = std::max(2, feedback_docs / 6);
    for (int i = 0; i < F; ++i) {
        const double dw = rank_weight ? 1.0 / (rank_c + i + 1.0) : 1.0;
        const bool early = i < early_window;
        const InvertedIndex::ForwardRow row = index.forward_terms(initial[i].first);
        double A = 1.0;
        if (anchor_eta > 0.0 && q_idf_sum > 0.0) {
            double cov = 0.0;
            for (auto& tt : row) {
                auto qi = qterm_idf.find(tt.first);
                if (qi != qterm_idf.end()) cov += qi->second;
            }
            A = cov / q_idf_sum;
        }
        for (auto& term_tf : row) {
            const double tw = tf_in_doc ? (1.0 + std::log(static_cast<double>(term_tf.second))) : 1.0;
            support[term_tf.first] += dw * tw;
            if (anchor_eta > 0.0) anchored[term_tf.first] += dw * tw * A;
            doc_count[term_tf.first] += 1;
            if (early) early_count[term_tf.first] += 1;
        }
    }

    const uint32_t min_sup = std::max(2u, static_cast<uint32_t>(std::ceil(support_frac * F)));
    std::vector<std::pair<uint32_t, double>> cands;
    cands.reserve(support.size());
    for (auto& kv : support) {
        if (doc_count[kv.first] < min_sup) continue;
        const std::string& s = index.term_for_id(kv.first);
        if (s.size() <= 1) continue;
        if (orig_qtf.count(s)) continue;
        if (is_all_digits(s)) continue;
        const double idf = index.term_idf(kv.first);
        if (idf <= 0.0) continue;
        double sel = kv.second * idf;
        if (anchor_eta > 0.0) {
            const double ratio = kv.second > 0.0 ? anchored[kv.first] / kv.second : 0.0;
            sel *= std::pow(0.15 + ratio, anchor_eta);
        }
        cands.emplace_back(kv.first, sel);
    }
    const int M = std::min<int>(expansion_terms, static_cast<int>(cands.size()));
    if (M <= 0)
        return finish();
    std::partial_sort(cands.begin(), cands.begin() + M, cands.end(),
                       [](const auto& a, const auto& b) { return a.second > b.second; });
    cands.resize(M);

    const double info_max = cands.front().second > 1e-12 ? cands.front().second : 1.0;
    for (auto& c : cands) {
        double w = weight_mode == 1 ? expansion_weight * (c.second / info_max) : expansion_weight;
        if (stab_demote < 1.0) {
            const auto it = early_count.find(c.first);
            if (it == early_count.end() || it->second < 2) w *= stab_demote;
        }
        final_weights[index.term_for_id(c.first)] = w;
    }
    return finish();
}

Prf2Diag prf2_diagnostics(const InvertedIndex& index, const std::string& query, double k1, double b,
                          int feedback_docs, int expansion_terms, double expansion_weight, double support_frac,
                          bool rank_weight, double rank_c, bool tf_in_doc, int weight_mode, int rescore_pool,
                          int hard_neg, double stab_demote) {
    Prf2Diag out;
    out.expansion_weight = expansion_weight;
    std::vector<std::string> orig_tokens = index.analyze(query);
    if (orig_tokens.empty()) return out;

    std::unordered_map<std::string, uint32_t> orig_qtf;
    for (auto& t : orig_tokens) ++orig_qtf[t];
    out.total_query_tokens = static_cast<double>(orig_tokens.size());

    std::unordered_map<uint32_t, double> qterm_idf;
    double q_idf_sum = 0.0;
    for (auto& kv : orig_qtf) {
        out.query_terms.push_back(kv.first);
        const int64_t id = index.term_id_for(kv.first);
        const double idf = id >= 0 ? index.term_idf(static_cast<uint32_t>(id)) : 0.0;
        out.query_idf.push_back(idf);
        out.query_df.push_back(id >= 0 ? index.term_df(static_cast<uint32_t>(id)) : 0);
        if (id >= 0 && idf > 0.0) { qterm_idf[static_cast<uint32_t>(id)] = idf; q_idf_sum += idf; }
    }

    const int pool_n = rescore_pool > 0 ? std::max(feedback_docs, rescore_pool) : feedback_docs;
    auto initial = feedback_set(index, orig_qtf, k1, b, pool_n);
    if (initial.empty()) return out;
    for (int i = 0; i < std::min<int>(10, static_cast<int>(initial.size())); ++i)
        out.bm25_top10.push_back(index.external_id(initial[i].first));

    index.ensure_forward_index();
    const int F = std::min<int>(feedback_docs, static_cast<int>(initial.size()));
    out.feedback_docs_used = F;
    const int hn_end = std::min<int>(F + std::max(0, hard_neg), static_cast<int>(initial.size()));
    out.hard_neg_docs_used = hn_end - F;

    // ---- positive feedback scan (mirrors prf2_score), with per-doc A(d,q),
    //      anchored support, and support/doc-count checkpoints at F=10/20/40/60 ----
    std::unordered_map<uint32_t, double> support, anchored;
    std::unordered_map<uint32_t, uint32_t> doc_count;
    std::unordered_map<uint32_t, double> sup_d[4];
    std::unordered_map<uint32_t, uint32_t> dc_d[4];
    const int ck[4] = {10, 20, 40, 60};
    for (int i = 0; i < F; ++i) {
        const uint32_t doc = initial[i].first;
        const double dw = rank_weight ? 1.0 / (rank_c + i + 1.0) : 1.0;
        double cov_idf = 0.0;
        for (auto& tt : index.forward_terms(doc)) {
            auto qi = qterm_idf.find(tt.first);
            if (qi != qterm_idf.end()) cov_idf += qi->second;
        }
        const double A = q_idf_sum > 0.0 ? cov_idf / q_idf_sum : 0.0;
        out.fb_ext_ids.push_back(index.external_id(doc));
        out.fb_bm25.push_back(initial[i].second);
        out.fb_rank_weight.push_back(dw);
        out.fb_qcoverage.push_back(A);
        out.fb_doclen.push_back(index.doc_length(doc));
        for (auto& tt : index.forward_terms(doc)) {
            const double tw = tf_in_doc ? (1.0 + std::log(static_cast<double>(tt.second))) : 1.0;
            support[tt.first] += dw * tw;
            anchored[tt.first] += dw * tw * A;
            doc_count[tt.first] += 1;
            for (int c = 0; c < 4; ++c)
                if (i < ck[c]) { sup_d[c][tt.first] += dw * tw; dc_d[c][tt.first] += 1; }
        }
    }

    // ---- hard-negative region scan (ranks F .. hn_end) ----
    std::unordered_map<uint32_t, double> hn_support;
    std::unordered_map<uint32_t, uint32_t> hn_doc_count;
    for (int i = F; i < hn_end; ++i) {
        const uint32_t doc = initial[i].first;
        const double dw = rank_weight ? 1.0 / (rank_c + i + 1.0) : 1.0;
        for (auto& tt : index.forward_terms(doc)) {
            const double tw = tf_in_doc ? (1.0 + std::log(static_cast<double>(tt.second))) : 1.0;
            hn_support[tt.first] += dw * tw;
            hn_doc_count[tt.first] += 1;
        }
    }

    // ---- candidates: exactly the shipped filter set, but keep ALL of them ----
    const uint32_t min_sup = std::max(2u, static_cast<uint32_t>(std::ceil(support_frac * F)));
    std::vector<std::pair<uint32_t, double>> cands;  // (tid, sel) -- for the shipped top-M
    for (auto& kv : support) {
        if (doc_count[kv.first] < min_sup) continue;
        const std::string& s = index.term_for_id(kv.first);
        if (s.size() <= 1 || orig_qtf.count(s) || is_all_digits(s)) continue;
        const double idf = index.term_idf(kv.first);
        if (idf <= 0.0) continue;
        cands.emplace_back(kv.first, kv.second * idf);
    }
    // shipped top-M
    const int M = std::min<int>(expansion_terms, static_cast<int>(cands.size()));
    std::unordered_map<uint32_t, int> selected;
    if (M > 0) {
        auto by_sel = cands;
        std::partial_sort(by_sel.begin(), by_sel.begin() + M, by_sel.end(),
                           [](const auto& a, const auto& b) { return a.second > b.second; });
        for (int i = 0; i < M; ++i) selected[by_sel[i].first] = 1;
    }
    out.shipped_M = M;

    for (auto& c : cands) {
        const uint32_t tid = c.first;
        out.cand_terms.push_back(index.term_for_id(tid));
        out.cand_support.push_back(support[tid]);
        out.cand_doc_count.push_back(doc_count[tid]);
        out.cand_idf.push_back(index.term_idf(tid));
        out.cand_df.push_back(index.term_df(tid));
        out.cand_ctf.push_back(index.term_ctf(tid));
        out.cand_sel.push_back(c.second);
        out.cand_selected.push_back(selected.count(tid) ? 1 : 0);
        out.cand_anchored_support.push_back(anchored[tid]);
        auto hs = hn_support.find(tid);
        out.cand_hardneg_support.push_back(hs != hn_support.end() ? hs->second : 0.0);
        auto hd = hn_doc_count.find(tid);
        out.cand_hardneg_doc_count.push_back(hd != hn_doc_count.end() ? hd->second : 0u);
        out.cand_support_d10.push_back(sup_d[0].count(tid) ? sup_d[0][tid] : 0.0);
        out.cand_support_d20.push_back(sup_d[1].count(tid) ? sup_d[1][tid] : 0.0);
        out.cand_support_d40.push_back(sup_d[2].count(tid) ? sup_d[2][tid] : 0.0);
        out.cand_support_d60.push_back(sup_d[3].count(tid) ? sup_d[3][tid] : 0.0);
        out.cand_dc_d10.push_back(dc_d[0].count(tid) ? dc_d[0][tid] : 0u);
        out.cand_dc_d20.push_back(dc_d[1].count(tid) ? dc_d[1][tid] : 0u);
        out.cand_dc_d40.push_back(dc_d[2].count(tid) ? dc_d[2][tid] : 0u);
        out.cand_dc_d60.push_back(dc_d[3].count(tid) ? dc_d[3][tid] : 0u);
    }

    // ---- shipped ranking ----
    std::unordered_map<std::string, double> final_weights;
    for (auto& kv : orig_qtf) final_weights[kv.first] = static_cast<double>(kv.second);
    if (M > 0) {
        std::vector<std::pair<uint32_t, double>> by_sel = cands;
        std::partial_sort(by_sel.begin(), by_sel.begin() + M, by_sel.end(),
                           [](const auto& a, const auto& b) { return a.second > b.second; });
        by_sel.resize(M);
        const double info_max = by_sel.front().second > 1e-12 ? by_sel.front().second : 1.0;
        for (auto& c : by_sel) {
            double w = weight_mode == 1 ? expansion_weight * (c.second / info_max) : expansion_weight;
            if (stab_demote < 1.0 && (dc_d[0].count(c.first) ? dc_d[0][c.first] : 0u) < 2u) w *= stab_demote;
            final_weights[index.term_for_id(c.first)] = w;
        }
    }
    for (auto& kv : orig_qtf) out.orig_mass_final += final_weights[kv.first];
    for (auto& kv : final_weights)
        if (!orig_qtf.count(kv.first)) out.exp_mass_final += kv.second;

    std::vector<std::pair<std::string, double>> ranking;
    if (rescore_pool > 0) {
        std::vector<uint32_t> pool;
        const int np = std::min<int>(rescore_pool, static_cast<int>(initial.size()));
        for (int i = 0; i < np; ++i) pool.push_back(initial[i].first);
        ranking = weighted_bm25_pool(index, final_weights, k1, b, 10, pool);
    } else {
        ranking = weighted_bm25_topk(index, final_weights, k1, b, 10);
    }
    for (auto& p : ranking) out.prf2_top10.push_back(p.first);
    return out;
}

std::vector<std::pair<std::string, double>> rescore_query(const InvertedIndex& index, const std::string& query,
                                                          const std::vector<std::pair<std::string, double>>& weights,
                                                          int k, double k1, double b, int rescore_pool) {
    std::vector<std::string> orig_tokens = index.analyze(query);
    if (orig_tokens.empty() || k <= 0) return {};
    std::unordered_map<std::string, uint32_t> orig_qtf;
    for (auto& t : orig_tokens) ++orig_qtf[t];
    const int pool_n = rescore_pool > 0 ? rescore_pool : 500;
    auto initial = feedback_set(index, orig_qtf, k1, b, pool_n);
    if (initial.empty()) return {};
    std::unordered_map<std::string, double> wmap(weights.begin(), weights.end());
    std::vector<uint32_t> pool;
    const int np = std::min<int>(pool_n, static_cast<int>(initial.size()));
    for (int i = 0; i < np; ++i) pool.push_back(initial[i].first);
    return weighted_bm25_pool(index, wmap, k1, b, k, pool);
}

// Shared-work fusion of prf2_score's heuristic arm and rm3_score's
// relevance-model arm (the shipped PRF2 ⊕ RM3 reciprocal-rank fusion,
// submission/retrieve.py). Returns the two depth-`k` rankings the RRF
// step consumes. Every value is bit-identical to calling prf2_score()
// and rm3_score() separately with the same parameters and rescore_pool
// -- this just does the three pieces of work the two arms share exactly
// once instead of twice:
//   * one analyze()
//   * one first-pass BM25 + partial_sort feedback set (the dominant cost)
//   * one forward scan of the (union of the two arms') feedback documents
//   * one forward traversal of the shared re-score pool
// prf2 params are prefixed p_, rm3 params r_. rescore_pool must be > 0
// and is shared (both arms pool the same first-pass top-`rescore_pool`).
std::tuple<std::vector<std::pair<std::string, double>>, std::vector<std::pair<std::string, double>>,
           std::vector<std::pair<std::string, double>>>
prf2_rm3_fusion_score(const InvertedIndex& index, const std::string& query, int k, double k1, double b,
                      int p_feedback_docs, int p_expansion_terms, double p_expansion_weight, double p_support_frac,
                      bool p_rank_weight, double p_rank_c, bool p_tf_in_doc, int p_weight_mode,
                      int r_feedback_docs, int r_feedback_terms, double r_lambda_orig, double r_mu, double r_temp,
                      bool r_rank_weight, double r_rank_c, double r_idf_weight, double r_min_support,
                      int rescore_pool, int r_adapt_target, double p_stab_demote, double p_anchor_eta,
                      double p_exp_cap_rho, double p_bm25_reg_beta, double p_cov_gamma,
                      const LeadUpstream* lead_upstream, double bmp_delta, bool r_raw_posterior) {
    using Ranking = std::vector<std::pair<std::string, double>>;
    // FINAL_PRF2_ROBUSTNESS_PASS result-side regularizers. P1 (cap) and P3
    // (coverage) both need each pooled doc's PRF2 score split into an
    // original-query part and an expansion part; P2 is a pure rank-list op.
    const bool p_decomp = p_exp_cap_rho > 0.0 || p_cov_gamma > 0.0;
    std::vector<std::string> orig_tokens = index.analyze(query);
    if (orig_tokens.empty() || k <= 0) return {Ranking{}, Ranking{}, Ranking{}};

    std::unordered_map<std::string, uint32_t> orig_qtf;
    for (auto& t : orig_tokens) ++orig_qtf[t];
    const double total_q = static_cast<double>(orig_tokens.size());

    // ---- shared phase 1: one first-pass BM25 feedback set ----
    // Both arms would call feedback_set() with pool_n = max(their
    // feedback_docs, rescore_pool); calling it once with the larger pool
    // and taking the sorted prefix each arm needs is identical (partial_sort
    // puts the top-N in fully sorted order, so any shorter prefix matches
    // what the shorter call would have produced).
    const int pool_n_p = rescore_pool > 0 ? std::max(p_feedback_docs, rescore_pool) : p_feedback_docs;
    const int pool_n_r = rescore_pool > 0 ? std::max(r_feedback_docs, rescore_pool) : r_feedback_docs;
    // PHASE 1/3: the first-pass BM25 that feeds feedback selection. `bmp_delta`
    // (>0) makes it BM25+; `lead_upstream` (w != 0) adds the IDF lead-coverage
    // bonus. Both perturb `initial` -- and thus the BM25 arm, the RM3
    // posterior, both arms' feedback docs and the rescore pool. Zero => inert.
    auto initial = feedback_set(index, orig_qtf, k1, b, std::max(pool_n_p, pool_n_r), bmp_delta, lead_upstream);

    std::unordered_map<std::string, double> orig_as_double;
    for (auto& kv : orig_qtf) orig_as_double[kv.first] = static_cast<double>(kv.second);
    if (initial.empty()) {
        auto r = weighted_bm25_topk(index, orig_as_double, k1, b, k);
        return {r, r, r};
    }

    // BM25 arm (student-competition fusion): the depth-k prefix of the
    // already-sorted first-pass feedback ranking, converted to external ids.
    Ranking bm25_ranking;
    {
        const int nb = std::min<int>(k, static_cast<int>(initial.size()));
        bm25_ranking.reserve(nb);
        for (int i = 0; i < nb; ++i)
            bm25_ranking.emplace_back(index.external_id(initial[i].first), initial[i].second);
    }

    index.ensure_forward_index();  // doc -> [(term_id, tf)], term ids / CTF
    const int F_p = std::min<int>(p_feedback_docs, static_cast<int>(initial.size()));
    const int F_r = std::min<int>(r_feedback_docs, static_cast<int>(initial.size()));
    const int F_max = std::max(F_p, F_r);

    // ---- rm3 feedback-doc posterior P(d|q) over its F_r docs ----
    std::vector<double> pdq(F_r);
    if (r_raw_posterior && F_r > 0) {
        // lead-architecture campaign Phase 4: an alternative feedback-doc
        // weighting -- w_i = max(s_i,0) / Σ_j max(s_j,0), the raw
        // (title-aware) first-pass score, NOT a softmax. Tested on the
        // title-aware first pass so the score distribution has the same
        // structural ingredients.
        double s = 0.0;
        for (int i = 0; i < F_r; ++i) { pdq[i] = std::max(0.0, initial[i].second); s += pdq[i]; }
        if (s > 1e-12) { for (int i = 0; i < F_r; ++i) pdq[i] /= s; }
        else { for (int i = 0; i < F_r; ++i) pdq[i] = 1.0 / F_r; }
    } else if (r_rank_weight) {
        double s = 0.0;
        for (int i = 0; i < F_r; ++i) { pdq[i] = 1.0 / (r_rank_c + i + 1.0); s += pdq[i]; }
        for (int i = 0; i < F_r; ++i) pdq[i] /= s;
    } else if (F_r > 0) {
        const double max_score = initial[0].second;
        const double t = r_temp > 1e-9 ? r_temp : 1e-9;
        double s = 0.0;
        for (int i = 0; i < F_r; ++i) { pdq[i] = std::exp((initial[i].second - max_score) / t); s += pdq[i]; }
        for (int i = 0; i < F_r; ++i) pdq[i] /= s;
    }

    // ---- shared feedback scan: one pass over initial[0 .. F_max) ----
    // prf2 accumulators (support signal + distinct-doc count + a count
    // restricted to the top p_feedback_docs/6 docs -- the depth-stability
    // signal, see prf2_score / GENERALIZATION_AUDIT_LOG.md §L2):
    std::unordered_map<uint32_t, double> p_support, p_anchored;
    std::unordered_map<uint32_t, uint32_t> p_doc_count;
    std::unordered_map<uint32_t, uint32_t> p_early_count;
    const int p_early_window = std::max(2, p_feedback_docs / 6);
    // rm3 accumulators (observed relevance mass + support + background):
    std::unordered_map<uint32_t, double> r_pwr_observed;
    std::unordered_map<uint32_t, uint32_t> r_doc_support;
    double r_background_mass = 0.0;
    // original-query IDF weights: used both by the P3 result-side coverage
    // C(d,q) and by the anchor A(d,q) feedback-doc weighting.
    std::unordered_map<uint32_t, double> p_qterm_idf;
    double p_q_idf_sum = 0.0;
    if (p_anchor_eta > 0.0 || p_cov_gamma > 0.0) {
        for (auto& kv : orig_qtf) {
            const int64_t id = index.term_id_for(kv.first);
            if (id < 0) continue;
            const double idf = index.term_idf(static_cast<uint32_t>(id));
            if (idf > 0.0) { p_qterm_idf[static_cast<uint32_t>(id)] = idf; p_q_idf_sum += idf; }
        }
    }
    for (int i = 0; i < F_max; ++i) {
        const uint32_t doc = initial[i].first;
        const InvertedIndex::ForwardRow fterms = index.forward_terms(doc);
        if (i < F_r) {
            const double dl = static_cast<double>(index.doc_length(doc));
            const double denom = dl + r_mu;
            const double wd = pdq[i];
            r_background_mass += wd * r_mu / denom;
            for (auto& tt : fterms) {
                r_pwr_observed[tt.first] += wd * static_cast<double>(tt.second) / denom;
                r_doc_support[tt.first] += 1;
            }
        }
        if (i < F_p) {
            const double dw = p_rank_weight ? 1.0 / (p_rank_c + i + 1.0) : 1.0;
            const bool p_early = i < p_early_window;
            double A = 1.0;
            if (p_anchor_eta > 0.0 && p_q_idf_sum > 0.0) {
                double cov = 0.0;
                for (auto& tt : fterms) {
                    auto qi = p_qterm_idf.find(tt.first);
                    if (qi != p_qterm_idf.end()) cov += qi->second;
                }
                A = cov / p_q_idf_sum;
            }
            for (auto& tt : fterms) {
                const double tw = p_tf_in_doc ? (1.0 + std::log(static_cast<double>(tt.second))) : 1.0;
                p_support[tt.first] += dw * tw;
                if (p_anchor_eta > 0.0) p_anchored[tt.first] += dw * tw * A;
                p_doc_count[tt.first] += 1;
                if (p_early) p_early_count[tt.first] += 1;
            }
        }
    }

    const double C = static_cast<double>(index.total_tokens());

    // ---- prf2 candidate selection (identical to prf2_score) ----
    std::unordered_map<std::string, double> p_final = orig_as_double;
    {
        const uint32_t min_sup = std::max(2u, static_cast<uint32_t>(std::ceil(p_support_frac * F_p)));
        std::vector<std::pair<uint32_t, double>> cands;
        cands.reserve(p_support.size());
        for (auto& kv : p_support) {
            if (p_doc_count[kv.first] < min_sup) continue;
            const std::string& s = index.term_for_id(kv.first);
            if (s.size() <= 1) continue;
            if (orig_qtf.count(s)) continue;
            if (is_all_digits(s)) continue;
            const double idf = index.term_idf(kv.first);
            if (idf <= 0.0) continue;
            double sel = kv.second * idf;
            if (p_anchor_eta > 0.0) {
                const double ratio = kv.second > 0.0 ? p_anchored[kv.first] / kv.second : 0.0;
                sel *= std::pow(0.15 + ratio, p_anchor_eta);
            }
            cands.emplace_back(kv.first, sel);
        }
        const int M = std::min<int>(p_expansion_terms, static_cast<int>(cands.size()));
        if (M > 0) {
            std::partial_sort(cands.begin(), cands.begin() + M, cands.end(),
                               [](const auto& a, const auto& b) { return a.second > b.second; });
            cands.resize(M);
            const double info_max = cands.front().second > 1e-12 ? cands.front().second : 1.0;
            for (auto& c : cands) {
                double w =
                    p_weight_mode == 1 ? p_expansion_weight * (c.second / info_max) : p_expansion_weight;
                if (p_stab_demote < 1.0) {
                    const auto it = p_early_count.find(c.first);
                    if (it == p_early_count.end() || it->second < 2) w *= p_stab_demote;
                }
                p_final[index.term_for_id(c.first)] = w;
            }
        }
    }

    // ---- rm3 candidate selection + interpolation (identical to rm3_score) ----
    std::unordered_map<std::string, double> r_final;
    {
        const uint32_t min_sup = r_min_support > 0.0
            ? std::max(1u, static_cast<uint32_t>(std::ceil(r_min_support * F_r)))
            : 1u;
        std::vector<std::pair<uint32_t, double>> cands;
        cands.reserve(r_pwr_observed.size());
        for (auto& kv : r_pwr_observed) {
            if (r_doc_support[kv.first] < min_sup) continue;
            const std::string& s = index.term_for_id(kv.first);
            if (s.size() <= 1) continue;
            if (orig_qtf.count(s)) continue;
            if (is_all_digits(s)) continue;
            const double idf = index.term_idf(kv.first);
            if (idf <= 0.0) continue;
            const double pwc = static_cast<double>(index.term_ctf(kv.first)) / C;
            const double pwr = kv.second + pwc * r_background_mass;
            double sel = pwr;
            if (r_idf_weight > 0.0) sel *= std::pow(idf, r_idf_weight);
            cands.emplace_back(kv.first, sel);
        }
        const int M = std::min<int>(r_feedback_terms, static_cast<int>(cands.size()));
        if (M > 0) {
            std::partial_sort(cands.begin(), cands.begin() + M, cands.end(),
                               [](const auto& a, const auto& b) { return a.second > b.second; });
            cands.resize(M);
        } else {
            cands.clear();
        }
        double rsum = 0.0;
        for (auto& c : cands) rsum += c.second;
        if (rsum <= 0.0) rsum = 1.0;
        // Adaptive original-query preservation: shrink (1-lambda) toward 0
        // when the feedback set produced far fewer than r_adapt_target
        // surviving expansion candidates (see rm3_score). r_adapt_target=0
        // disables it; M >= r_adapt_target is byte-identical to the frozen
        // model. See ROBUST_PRF_GENERALIZATION_LOG.md.
        double r_lambda_eff = r_lambda_orig;
        if (r_adapt_target > 0) {
            const double shrink = std::min(1.0, static_cast<double>(M) / static_cast<double>(r_adapt_target));
            r_lambda_eff = 1.0 - (1.0 - r_lambda_orig) * shrink;
        }
        for (auto& kv : orig_qtf) {
            const double porig = static_cast<double>(kv.second) / total_q;
            r_final[kv.first] = r_lambda_eff * porig;
        }
        for (auto& c : cands) {
            const double prm = c.second / rsum;
            r_final[index.term_for_id(c.first)] += (1.0 - r_lambda_eff) * prm;
        }
        double omass = 0.0;
        for (auto& kv : orig_qtf) omass += r_final[kv.first];
        const double scale = omass > 1e-12 ? total_q / omass : 1.0;
        for (auto& kv : r_final) kv.second *= scale;
    }

    // ---- shared re-score pool: one forward traversal per pooled doc ----
    const int np = rescore_pool > 0 ? std::min<int>(rescore_pool, static_cast<int>(initial.size()))
                                    : static_cast<int>(initial.size());
    const std::vector<double>& Kd = index.bm25_doc_denom(k1, b);
    const double k1p1 = k1 + 1.0;
    // term_id -> weight*idf for each arm; dense generation-stamped lookup
    // (the map version rebuilt per query was probed ~30K times/query here).
    static TermWeightScratch p_widf, r_widf, p_qflag;
    p_widf.begin(index);
    r_widf.begin(index);
    for (const auto& kv : p_final) {
        const int64_t id = index.term_id_for(kv.first);
        if (id >= 0) p_widf.set(static_cast<uint32_t>(id), kv.second * index.term_idf(static_cast<uint32_t>(id)));
    }
    for (const auto& kv : r_final) {
        const int64_t id = index.term_id_for(kv.first);
        if (id >= 0) r_widf.set(static_cast<uint32_t>(id), kv.second * index.term_idf(static_cast<uint32_t>(id)));
    }
    // P1/P3: mark each original-query term-id (value = its IDF, may be <= 0)
    // so the re-score traversal can split S_orig from S_exp and accumulate
    // the coverage numerator with a single dense O(1) probe -- no per-term
    // hashing on the hot loop.
    if (p_decomp) {
        p_qflag.begin(index);
        for (auto& kv : orig_qtf) {
            const int64_t id = index.term_id_for(kv.first);
            if (id >= 0) p_qflag.set(static_cast<uint32_t>(id), index.term_idf(static_cast<uint32_t>(id)));
        }
    }
    std::vector<std::pair<uint32_t, double>> p_scored, r_scored;
    p_scored.reserve(np);
    r_scored.reserve(np);
    const double p_eps_q = p_exp_cap_rho > 0.0 ? 0.01 * initial[0].second : 0.0;  // P1 query-relative floor
    for (int i = 0; i < np; ++i) {
        const uint32_t doc = initial[i].first;
        const double kd = Kd[doc];
        double sp = 0.0, sr = 0.0;
        double sp_orig = 0.0, sp_exp = 0.0, cov = 0.0;  // P1/P3 decomposition
        for (const auto& tt : index.forward_terms(doc)) {
            double wp = 0.0, wr = 0.0;
            const bool hp = p_widf.get(tt.first, wp);
            const bool hr = r_widf.get(tt.first, wr);
            if (!(hp || hr)) continue;  // most forward terms are in neither weight set
            const double tf = static_cast<double>(tt.second);
            const double num = tf * k1p1;
            const double den = tf + kd;
            if (hp) {
                const double contrib = wp * num / den;  // == (wp * (tf*k1p1)) / (tf+Kd[doc]) as before
                if (!p_decomp) {
                    sp += contrib;
                } else {
                    double qidf = 0.0;
                    if (p_qflag.get(tt.first, qidf)) {  // original-query term
                        sp_orig += contrib;
                        if (qidf > 0.0) cov += qidf;
                    } else {  // expansion term
                        sp_exp += contrib;
                    }
                }
            }
            if (hr) sr += wr * num / den;
        }
        if (p_decomp) {
            double sexp = sp_exp;
            if (p_cov_gamma > 0.0 && sexp != 0.0) {
                double cdq = p_q_idf_sum > 0.0 ? cov / p_q_idf_sum : 0.0;
                if (cdq > 1.0) cdq = 1.0;
                sexp *= 0.5 + 0.5 * std::pow(cdq, p_cov_gamma);  // eps_c = 0.5
            }
            if (p_exp_cap_rho > 0.0) {
                const double cap = p_exp_cap_rho * (sp_orig + p_eps_q);
                if (sexp > cap) sexp = cap;
            }
            sp = sp_orig + sexp;
        }
        p_scored.emplace_back(doc, sp);
        r_scored.emplace_back(doc, sr);
    }

    // P2: regularize ONLY the PRF2 arm with a small BM25-rank prior before
    // it is fused with the RM3 arm. p_scored[i] was built in first-pass
    // BM25 order, so doc i's BM25 rank is i+1; its PRF2 rank comes from
    // sorting p_scored (same score-desc, doc-id-asc tie-break as the final
    // top-k). New key R*(d) = 1/(60 + r_PRF2) + beta/(60 + r_BM25).
    if (p_bm25_reg_beta > 0.0 && !p_scored.empty()) {
        const int n = static_cast<int>(p_scored.size());
        std::vector<int> ord(n);
        std::iota(ord.begin(), ord.end(), 0);
        std::sort(ord.begin(), ord.end(), [&](int a, int c) {
            if (p_scored[a].second != p_scored[c].second) return p_scored[a].second > p_scored[c].second;
            return p_scored[a].first < p_scored[c].first;
        });
        std::vector<double> rstar(n);
        for (int r = 0; r < n; ++r) {
            const int i = ord[r];
            rstar[i] = 1.0 / (60.0 + (r + 1)) + p_bm25_reg_beta / (60.0 + (i + 1));
        }
        for (int i = 0; i < n; ++i) p_scored[i].second = rstar[i];
    }

    return {top_k_from_scored(p_scored, index, k), top_k_from_scored(r_scored, index, k),
            std::move(bm25_ranking)};
}

std::vector<std::pair<std::string, double>> sdm_score(const InvertedIndex& index, const std::string& query, int k,
                                                        double k1, double b, double lambda_ordered,
                                                        double lambda_unordered, int ordered_window,
                                                        int unordered_window, int pool, bool base_prf,
                                                        int prf_feedback_docs, int prf_expansion_terms,
                                                        double prf_expansion_weight) {
    if (!index.has_positions())
        throw std::runtime_error("sdm_score: index has no positional data (build with capture_positions=true)");
    std::vector<std::string> qtoks = index.analyze(query);  // ordered, repeats kept
    if (qtoks.size() < 2 || k <= 0) return {};

    auto base = base_prf
        ? prf_score(index, query, pool, k1, b, prf_feedback_docs, prf_expansion_terms, prf_expansion_weight,
                    0, 0, 0.0, 0.0)
        : bm25_score(index, query, pool, k1, b);
    if (base.empty()) return {};
    std::unordered_map<std::string, double> base_score;
    for (auto& p : base) base_score[p.first] = p.second;

    const uint32_t N = index.num_docs();
    std::vector<std::string> distinct;
    std::unordered_map<std::string, double> idf;
    for (const auto& t : qtoks) {
        if (idf.count(t)) continue;
        const uint32_t df = index.document_frequency(t);
        idf[t] = df ? std::log((static_cast<double>(N) - df + 0.5) / (df + 0.5) + 1.0) : 0.0;
        distinct.push_back(t);
    }

    // term -> {internal doc in the base pool -> (positions ptr, count)}
    std::unordered_map<std::string, std::unordered_map<uint32_t, std::pair<const uint32_t*, uint32_t>>> tpos;
    std::unordered_map<uint32_t, const std::string*> pool_docs;
    for (const auto& t : distinct) {
        uint32_t cnt = 0;
        const Posting* ps = index.postings_for(t, cnt);
        auto& m = tpos[t];
        for (uint32_t i = 0; i < cnt; ++i) {
            const std::string& ext = index.external_id(ps[i].doc);
            if (!base_score.count(ext)) continue;
            m[ps[i].doc] = {index.positions_at(ps, i), ps[i].tf};
            pool_docs[ps[i].doc] = &ext;
        }
    }

    std::unordered_map<uint32_t, double> ord, unord;
    for (size_t p = 0; p + 1 < qtoks.size(); ++p) {
        const std::string& a = qtoks[p];
        const std::string& bb = qtoks[p + 1];
        if (a == bb) continue;
        const double pair_idf = idf[a] + idf[bb];
        auto ita = tpos.find(a), itb = tpos.find(bb);
        if (ita == tpos.end() || itb == tpos.end()) continue;
        for (const auto& kv : ita->second) {
            auto jt = itb->second.find(kv.first);
            if (jt == itb->second.end()) continue;
            const uint32_t* pa = kv.second.first;
            const uint32_t na = kv.second.second;
            const uint32_t* pb = jt->second.first;
            const uint32_t nb = jt->second.second;
            uint32_t oc = 0, uc = 0;
            for (uint32_t x = 0; x < na; ++x)
                for (uint32_t y = 0; y < nb; ++y) {
                    const int d = static_cast<int>(pb[y]) - static_cast<int>(pa[x]);
                    if (d > 0 && d <= ordered_window) ++oc;
                    if (std::abs(d) <= unordered_window) ++uc;
                }
            if (oc) ord[kv.first] += pair_idf * std::log(1.0 + static_cast<double>(oc));
            if (uc) unord[kv.first] += pair_idf * std::log(1.0 + static_cast<double>(uc));
        }
    }

    std::vector<std::pair<uint32_t, double>> scored;
    scored.reserve(pool_docs.size());
    for (const auto& kv : pool_docs) {
        double s = base_score[*kv.second];
        auto io = ord.find(kv.first);
        if (io != ord.end()) s += lambda_ordered * io->second;
        auto iu = unord.find(kv.first);
        if (iu != unord.end()) s += lambda_unordered * iu->second;
        scored.emplace_back(kv.first, s);
    }
    return top_k_from_scored(scored, index, k);
}

namespace {

// Analyzed query as (term_id, qtf) pairs, dropping OOV terms.
std::vector<std::pair<uint32_t, uint32_t>> query_term_ids(const InvertedIndex& index, const std::string& query) {
    std::unordered_map<uint32_t, uint32_t> qtf;
    for (const auto& tok : index.analyze(query)) {
        int64_t id = index.term_id_for(tok);
        if (id >= 0) ++qtf[static_cast<uint32_t>(id)];
    }
    return {qtf.begin(), qtf.end()};
}

// BM25 top-`pool` internal doc ids (score-descending) as a candidate set
// for the rerankers below -- reuses feedback_set()'s internal-id BM25 so
// there is no external<->internal round trip.
std::vector<uint32_t> bm25_pool(const InvertedIndex& index, const std::string& query, double k1, double b, int pool) {
    std::unordered_map<std::string, uint32_t> qtf;
    for (const auto& tok : index.analyze(query)) ++qtf[tok];
    auto ranked = feedback_set(index, qtf, k1, b, pool);
    std::vector<uint32_t> ids;
    ids.reserve(ranked.size());
    for (auto& ds : ranked) ids.push_back(ds.first);
    return ids;
}

}  // namespace

std::vector<std::pair<std::string, double>> qld_score(const InvertedIndex& index, const std::string& query, int k,
                                                        double k1, double b, double mu, int pool) {
    if (k <= 0) return {};
    auto qterms = query_term_ids(index, query);
    if (qterms.empty()) return {};
    index.ensure_forward_index();
    auto cand = bm25_pool(index, query, k1, b, std::max(pool, k));
    if (cand.empty()) return {};

    const double C = static_cast<double>(index.total_tokens());
    // P(t|C) per query term
    std::vector<double> pc(qterms.size());
    double qsum = 0.0;
    for (size_t i = 0; i < qterms.size(); ++i) {
        pc[i] = static_cast<double>(index.term_ctf(qterms[i].first)) / C;
        qsum += qterms[i].second;
    }

    std::unordered_map<uint32_t, uint32_t> qidx;
    for (size_t i = 0; i < qterms.size(); ++i) qidx[qterms[i].first] = static_cast<uint32_t>(i);

    std::vector<std::pair<uint32_t, double>> scored;
    scored.reserve(cand.size());
    for (uint32_t doc : cand) {
        const double dl = static_cast<double>(index.doc_length(doc));
        std::vector<double> tf(qterms.size(), 0.0);
        for (auto& tt : index.forward_terms(doc)) {
            auto it = qidx.find(tt.first);
            if (it != qidx.end()) tf[it->second] = static_cast<double>(tt.second);
        }
        double s = 0.0;
        for (size_t i = 0; i < qterms.size(); ++i)
            s += qterms[i].second * std::log((tf[i] + mu * pc[i]) / (dl + mu));
        scored.emplace_back(doc, s);
    }
    return top_k_from_scored(scored, index, k);
}

std::vector<std::pair<std::string, double>> dph_score(const InvertedIndex& index, const std::string& query, int k,
                                                        double k1, double b, int pool) {
    if (k <= 0) return {};
    auto qterms = query_term_ids(index, query);
    if (qterms.empty()) return {};
    index.ensure_forward_index();
    auto cand = bm25_pool(index, query, k1, b, std::max(pool, k));
    if (cand.empty()) return {};

    const double N = static_cast<double>(index.num_docs());
    const double avgdl = index.avgdl();

    std::unordered_map<uint32_t, uint32_t> qidx;
    for (size_t i = 0; i < qterms.size(); ++i) qidx[qterms[i].first] = static_cast<uint32_t>(i);

    std::vector<std::pair<uint32_t, double>> scored;
    scored.reserve(cand.size());
    for (uint32_t doc : cand) {
        const double dl = static_cast<double>(index.doc_length(doc));
        std::vector<double> tf(qterms.size(), 0.0);
        for (auto& tt : index.forward_terms(doc)) {
            auto it = qidx.find(tt.first);
            if (it != qidx.end()) tf[it->second] = static_cast<double>(tt.second);
        }
        double s = 0.0;
        for (size_t i = 0; i < qterms.size(); ++i) {
            const double f = tf[i];
            if (f <= 0.0) continue;
            // At f==dl, x=(1-f/dl) is zero.  Although the literal
            // expression below contains x^2*log2(x) (0 * -inf), its
            // continuous limit is exactly zero.  A document consisting
            // entirely of one query term therefore contributes 0, not
            // NaN.  f>dl is impossible for valid postings, and shares
            // the defensive zero-limit branch.
            if (f >= dl) continue;
            const double F = static_cast<double>(index.term_ctf(qterms[i].first));
            const double norm = (1.0 - f / dl) * (1.0 - f / dl) / (f + 1.0);
            const double inner = f * std::log2((f * avgdl / dl) * (N / F)) +
                                 0.5 * std::log2(2.0 * M_PI * f * (1.0 - f / dl));
            s += qterms[i].second * norm * inner;
        }
        scored.emplace_back(doc, s);
    }
    return top_k_from_scored(scored, index, k);
}

namespace {

// prf2-style expansion weights (term_id -> flat expansion_weight) from a
// given internal feedback-doc list -- the heuristic arm's term selection,
// factored out so feedback_lab_score can build a fused seed.
std::unordered_map<uint32_t, double> prf2_expansion(const InvertedIndex& index,
                                                     const std::unordered_map<std::string, uint32_t>& orig_qtf,
                                                     const std::vector<uint32_t>& fb, int expansion_terms,
                                                     double expansion_weight, double support_frac, double rank_c) {
    std::unordered_map<uint32_t, double> support;
    std::unordered_map<uint32_t, uint32_t> doc_count;
    const int F = static_cast<int>(fb.size());
    for (int i = 0; i < F; ++i) {
        const double dw = 1.0 / (rank_c + i + 1.0);
        for (auto& tt : index.forward_terms(fb[i])) {
            support[tt.first] += dw * (1.0 + std::log(static_cast<double>(tt.second)));
            doc_count[tt.first] += 1;
        }
    }
    const uint32_t min_sup = std::max(2u, static_cast<uint32_t>(std::ceil(support_frac * F)));
    std::vector<std::pair<uint32_t, double>> cands;
    for (auto& kv : support) {
        if (doc_count[kv.first] < min_sup) continue;
        const std::string& s = index.term_for_id(kv.first);
        if (s.size() <= 1 || orig_qtf.count(s) || is_all_digits(s)) continue;
        const double idf = index.term_idf(kv.first);
        if (idf <= 0.0) continue;
        cands.emplace_back(kv.first, kv.second * idf);
    }
    const int M = std::min<int>(expansion_terms, static_cast<int>(cands.size()));
    std::unordered_map<uint32_t, double> out;
    if (M <= 0) return out;
    std::partial_sort(cands.begin(), cands.begin() + M, cands.end(),
                       [](const auto& a, const auto& b) { return a.second > b.second; });
    for (int i = 0; i < M; ++i) out[cands[i].first] = expansion_weight;
    return out;
}

// RRF-fuse two internal (doc, score) rankings (prf2 arm weighted 1,
// rm3 arm weighted w) into a fused internal-id list, best first.
std::vector<uint32_t> rrf_internal(const std::vector<std::pair<uint32_t, double>>& a,
                                    const std::vector<std::pair<uint32_t, double>>& bb, double w, double c) {
    std::unordered_map<uint32_t, double> agg;
    for (size_t i = 0; i < a.size(); ++i) agg[a[i].first] += 1.0 / (c + static_cast<double>(i) + 1.0);
    for (size_t i = 0; i < bb.size(); ++i) agg[bb[i].first] += w / (c + static_cast<double>(i) + 1.0);
    std::vector<std::pair<uint32_t, double>> v(agg.begin(), agg.end());
    std::sort(v.begin(), v.end(), [](const auto& x, const auto& y) {
        if (x.second != y.second) return x.second > y.second;
        return x.first < y.first;
    });
    std::vector<uint32_t> out;
    out.reserve(v.size());
    for (auto& p : v) out.push_back(p.first);
    return out;
}

}  // namespace

// feedback_lab_score (post-audit endgame, Workstream C) -- one entry point
// for four query-expansion experiments evaluated against the shipped
// PRF2 ⊕ RM3 fusion baseline. NOT wired into retrieve.py; driven by
// scripts/codex_quality_c.py under repeated nested topic CV.
//
//   method 0  RM3 relevance model (same math as rm3_score)
//   method 1  prf2 heuristic support*idf selection
//   method 2  KL-divergence term selection: rank candidates by
//             P(w|F) * log(P(w|F) / P(w|C)), P(w|F) = feedback-set
//             relative frequency (Ponte-style, the KL query model)
//   method 3  Rocchio with pseudo-negative feedback: per term
//             mean_{d in top F}(tf*idf) - neg_weight * mean_{d in
//             ranks [neg_start, neg_start+neg_docs)}(tf*idf); keep the
//             positives, top `feedback_terms`.
//
//   seed_mode 0  feedback docs = first-pass BM25 top F
//   seed_mode 1  feedback docs = PRF2 ⊕ RM3 fused top F (second round)
std::vector<std::pair<std::string, double>> feedback_lab_score(
        const InvertedIndex& index, const std::string& query, int k, double k1, double b, int method, int seed_mode,
        int feedback_docs, int feedback_terms, double expansion_weight, double lambda_orig, double mu,
        double idf_weight, double support_frac, double rank_c, int neg_start, int neg_docs, double neg_weight,
        int rescore_pool) {
    std::vector<std::string> orig_tokens = index.analyze(query);
    if (orig_tokens.empty() || k <= 0) return {};
    std::unordered_map<std::string, uint32_t> orig_qtf;
    for (auto& t : orig_tokens) ++orig_qtf[t];
    const double total_q = static_cast<double>(orig_tokens.size());

    const int pool_n = rescore_pool > 0 ? std::max({feedback_docs, neg_start + neg_docs, rescore_pool})
                                        : std::max(feedback_docs, neg_start + neg_docs);
    auto initial = feedback_set(index, orig_qtf, k1, b, pool_n);
    std::unordered_map<std::string, double> final_weights;
    for (auto& kv : orig_qtf) final_weights[kv.first] = static_cast<double>(kv.second);
    if (initial.empty()) return weighted_bm25_topk(index, final_weights, k1, b, k);
    index.ensure_forward_index();

    const double C = static_cast<double>(index.total_tokens());
    const int poolN = std::min<int>(std::max(rescore_pool, feedback_docs), static_cast<int>(initial.size()));
    std::vector<uint32_t> pool;
    pool.reserve(poolN);
    for (int i = 0; i < poolN; ++i) pool.push_back(initial[i].first);

    // ---- resolve the feedback-doc set ----
    std::vector<uint32_t> fb;
    if (seed_mode == 1) {
        // Build a PRF2 ⊕ RM3 fused ranking over the pool and take its top F.
        auto p_terms = prf2_expansion(index, orig_qtf, [&] {
            std::vector<uint32_t> f0;
            const int F0 = std::min<int>(60, static_cast<int>(initial.size()));
            for (int i = 0; i < F0; ++i) f0.push_back(initial[i].first);
            return f0;
        }(), 30, 0.20, 0.20, 10.0);
        // rm3 expansion for the seed: reuse method-0 math inline below via a
        // lambda over a helper set; simpler: approximate the seed's rm3 arm
        // with prf2 alone is too weak, so run a compact rm3 here.
        std::unordered_map<uint32_t, double> r_terms;
        {
            const int F0 = std::min<int>(50, static_cast<int>(initial.size()));
            const double max_s = initial[0].second;
            std::vector<double> pdq(F0);
            double ps = 0.0;
            for (int i = 0; i < F0; ++i) { pdq[i] = std::exp(initial[i].second - max_s); ps += pdq[i]; }
            for (int i = 0; i < F0; ++i) pdq[i] /= ps;
            std::unordered_map<uint32_t, double> obs;
            std::unordered_map<uint32_t, uint32_t> sup;
            double bg = 0.0;
            for (int i = 0; i < F0; ++i) {
                const double dl = static_cast<double>(index.doc_length(initial[i].first));
                const double denom = dl + mu;
                bg += pdq[i] * mu / denom;
                for (auto& tt : index.forward_terms(initial[i].first)) {
                    obs[tt.first] += pdq[i] * static_cast<double>(tt.second) / denom;
                    sup[tt.first] += 1;
                }
            }
            std::vector<std::pair<uint32_t, double>> rc;
            for (auto& kv : obs) {
                if (sup[kv.first] < 1) continue;
                const std::string& s = index.term_for_id(kv.first);
                if (s.size() <= 1 || orig_qtf.count(s) || is_all_digits(s)) continue;
                const double idf = index.term_idf(kv.first);
                if (idf <= 0.0) continue;
                const double pwr = kv.second + (static_cast<double>(index.term_ctf(kv.first)) / C) * bg;
                rc.emplace_back(kv.first, pwr * std::pow(idf, 0.5));
            }
            const int RM = std::min<int>(15, static_cast<int>(rc.size()));
            if (RM > 0) {
                std::partial_sort(rc.begin(), rc.begin() + RM, rc.end(),
                                   [](const auto& a, const auto& b) { return a.second > b.second; });
                double rsum = 0.0;
                for (int i = 0; i < RM; ++i) rsum += rc[i].second;
                if (rsum <= 0.0) rsum = 1.0;
                for (int i = 0; i < RM; ++i) r_terms[rc[i].first] = 0.5 * (rc[i].second / rsum);
            }
        }
        std::unordered_map<std::string, double> pw, rw;
        for (auto& kv : orig_qtf) { pw[kv.first] = kv.second; rw[kv.first] = kv.second; }
        for (auto& kv : p_terms) pw[index.term_for_id(kv.first)] = kv.second;
        for (auto& kv : r_terms) rw[index.term_for_id(kv.first)] += kv.second;
        auto pr = weighted_bm25_pool_internal(index, pw, k1, b, pool);
        auto rr = weighted_bm25_pool_internal(index, rw, k1, b, pool);
        auto fused = rrf_internal(pr, rr, 0.4, 60.0);
        const int F = std::min<int>(feedback_docs, static_cast<int>(fused.size()));
        for (int i = 0; i < F; ++i) fb.push_back(fused[i]);
    } else {
        const int F = std::min<int>(feedback_docs, static_cast<int>(initial.size()));
        for (int i = 0; i < F; ++i) fb.push_back(initial[i].first);
    }
    const int F = static_cast<int>(fb.size());
    if (F == 0) return weighted_bm25_topk(index, final_weights, k1, b, k);

    // ---- candidate term selection by method ----
    std::vector<std::pair<uint32_t, double>> cands;
    bool rm3_interp = false;

    if (method == 0) {  // RM3
        rm3_interp = true;
        const double max_s = initial[0].second;
        std::vector<double> pdq(F);
        double ps = 0.0;
        for (int i = 0; i < F; ++i) { pdq[i] = std::exp(initial[std::min<int>(i, static_cast<int>(initial.size()) - 1)].second - max_s); ps += pdq[i]; }
        for (int i = 0; i < F; ++i) pdq[i] /= ps;
        std::unordered_map<uint32_t, double> obs;
        std::unordered_map<uint32_t, uint32_t> sup;
        double bg = 0.0;
        for (int i = 0; i < F; ++i) {
            const double dl = static_cast<double>(index.doc_length(fb[i]));
            const double denom = dl + mu;
            bg += pdq[i] * mu / denom;
            for (auto& tt : index.forward_terms(fb[i])) {
                obs[tt.first] += pdq[i] * static_cast<double>(tt.second) / denom;
                sup[tt.first] += 1;
            }
        }
        const uint32_t min_sup = std::max(1u, static_cast<uint32_t>(std::ceil(support_frac * F)));
        for (auto& kv : obs) {
            if (sup[kv.first] < min_sup) continue;
            const std::string& s = index.term_for_id(kv.first);
            if (s.size() <= 1 || orig_qtf.count(s) || is_all_digits(s)) continue;
            const double idf = index.term_idf(kv.first);
            if (idf <= 0.0) continue;
            double sel = kv.second + (static_cast<double>(index.term_ctf(kv.first)) / C) * bg;
            if (idf_weight > 0.0) sel *= std::pow(idf, idf_weight);
            cands.emplace_back(kv.first, sel);
        }
    } else if (method == 1) {  // prf2 heuristic
        std::unordered_map<uint32_t, double> support;
        std::unordered_map<uint32_t, uint32_t> doc_count;
        for (int i = 0; i < F; ++i) {
            const double dw = 1.0 / (rank_c + i + 1.0);
            for (auto& tt : index.forward_terms(fb[i])) {
                support[tt.first] += dw * (1.0 + std::log(static_cast<double>(tt.second)));
                doc_count[tt.first] += 1;
            }
        }
        const uint32_t min_sup = std::max(2u, static_cast<uint32_t>(std::ceil(support_frac * F)));
        for (auto& kv : support) {
            if (doc_count[kv.first] < min_sup) continue;
            const std::string& s = index.term_for_id(kv.first);
            if (s.size() <= 1 || orig_qtf.count(s) || is_all_digits(s)) continue;
            const double idf = index.term_idf(kv.first);
            if (idf <= 0.0) continue;
            cands.emplace_back(kv.first, kv.second * idf);
        }
    } else if (method == 2) {  // KL-divergence query model
        std::unordered_map<uint32_t, uint64_t> tfsum;
        std::unordered_map<uint32_t, uint32_t> doc_count;
        uint64_t dlsum = 0;
        for (int i = 0; i < F; ++i) {
            dlsum += index.doc_length(fb[i]);
            for (auto& tt : index.forward_terms(fb[i])) {
                tfsum[tt.first] += tt.second;
                doc_count[tt.first] += 1;
            }
        }
        const double Ftok = dlsum > 0 ? static_cast<double>(dlsum) : 1.0;
        const uint32_t min_sup = std::max(2u, static_cast<uint32_t>(std::ceil(support_frac * F)));
        for (auto& kv : tfsum) {
            if (doc_count[kv.first] < min_sup) continue;
            const std::string& s = index.term_for_id(kv.first);
            if (s.size() <= 1 || orig_qtf.count(s) || is_all_digits(s)) continue;
            const double idf = index.term_idf(kv.first);
            if (idf <= 0.0) continue;
            const uint64_t ctf = index.term_ctf(kv.first);
            if (ctf == 0) continue;
            const double pF = static_cast<double>(kv.second) / Ftok;
            const double pC = static_cast<double>(ctf) / C;
            if (pF <= pC) continue;  // only terms over-represented in the feedback set
            cands.emplace_back(kv.first, pF * std::log(pF / pC));
        }
    } else if (method == 4) {  // PRF2 / RM3 consensus: keep only terms both
        // arms would select, scored by the product of their normalised ranks.
        // prf2 support*idf ranking:
        std::unordered_map<uint32_t, double> support;
        std::unordered_map<uint32_t, uint32_t> doc_count;
        for (int i = 0; i < F; ++i) {
            const double dw = 1.0 / (rank_c + i + 1.0);
            for (auto& tt : index.forward_terms(fb[i])) {
                support[tt.first] += dw * (1.0 + std::log(static_cast<double>(tt.second)));
                doc_count[tt.first] += 1;
            }
        }
        // rm3 pwr*idf^w ranking (reuse the method-0 accumulation):
        const double max_s = initial[0].second;
        std::vector<double> pdq(F);
        double ps = 0.0;
        for (int i = 0; i < F; ++i) {
            pdq[i] = std::exp(initial[std::min<int>(i, static_cast<int>(initial.size()) - 1)].second - max_s);
            ps += pdq[i];
        }
        for (int i = 0; i < F; ++i) pdq[i] /= ps;
        std::unordered_map<uint32_t, double> obs;
        double bg = 0.0;
        for (int i = 0; i < F; ++i) {
            const double denom = static_cast<double>(index.doc_length(fb[i])) + mu;
            bg += pdq[i] * mu / denom;
            for (auto& tt : index.forward_terms(fb[i]))
                obs[tt.first] += pdq[i] * static_cast<double>(tt.second) / denom;
        }
        const uint32_t min_sup = std::max(2u, static_cast<uint32_t>(std::ceil(support_frac * F)));
        auto sortdesc = [](std::vector<std::pair<uint32_t, double>>& v) {
            std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) {
                if (a.second != b.second) return a.second > b.second;
                return a.first < b.first;
            });
        };
        std::vector<std::pair<uint32_t, double>> pr, rr;
        for (auto& kv : support) {
            if (doc_count[kv.first] < min_sup) continue;
            const std::string& s = index.term_for_id(kv.first);
            if (s.size() <= 1 || orig_qtf.count(s) || is_all_digits(s)) continue;
            const double idf = index.term_idf(kv.first);
            if (idf <= 0.0) continue;
            pr.emplace_back(kv.first, kv.second * idf);
            double sel = obs[kv.first] + (static_cast<double>(index.term_ctf(kv.first)) / C) * bg;
            if (idf_weight > 0.0) sel *= std::pow(idf, idf_weight);
            rr.emplace_back(kv.first, sel);
        }
        sortdesc(pr);
        sortdesc(rr);
        const int cut = std::max(feedback_terms * 2, feedback_terms + 5);
        std::unordered_map<uint32_t, int> prank;
        for (int i = 0; i < static_cast<int>(pr.size()) && i < cut; ++i) prank[pr[i].first] = i + 1;
        for (int i = 0; i < static_cast<int>(rr.size()) && i < cut; ++i) {
            auto it = prank.find(rr[i].first);
            if (it == prank.end()) continue;  // not in prf2's top -> no consensus
            cands.emplace_back(rr[i].first, 1.0 / (static_cast<double>(it->second) * (i + 1)));
        }
    } else {  // method 3: Rocchio + pseudo-negatives
        std::unordered_map<uint32_t, double> pos, neg;
        std::unordered_map<uint32_t, uint32_t> doc_count;
        for (int i = 0; i < F; ++i)
            for (auto& tt : index.forward_terms(fb[i])) {
                const double idf = index.term_idf(tt.first);
                pos[tt.first] += static_cast<double>(tt.second) * (idf > 0.0 ? idf : 0.0);
                doc_count[tt.first] += 1;
            }
        int ns = 0;
        const int neg_lo = std::max(neg_start, F);
        for (int i = neg_lo; i < neg_lo + neg_docs && i < static_cast<int>(initial.size()); ++i, ++ns)
            for (auto& tt : index.forward_terms(initial[i].first)) {
                const double idf = index.term_idf(tt.first);
                neg[tt.first] += static_cast<double>(tt.second) * (idf > 0.0 ? idf : 0.0);
            }
        const double invF = 1.0 / F;
        const double invN = ns > 0 ? 1.0 / ns : 0.0;
        const uint32_t min_sup = std::max(2u, static_cast<uint32_t>(std::ceil(support_frac * F)));
        for (auto& kv : pos) {
            if (doc_count[kv.first] < min_sup) continue;
            const std::string& s = index.term_for_id(kv.first);
            if (s.size() <= 1 || orig_qtf.count(s) || is_all_digits(s)) continue;
            const double idf = index.term_idf(kv.first);
            if (idf <= 0.0) continue;
            double sel = kv.second * invF;
            auto it = neg.find(kv.first);
            if (it != neg.end()) sel -= neg_weight * it->second * invN;
            if (sel <= 0.0) continue;
            cands.emplace_back(kv.first, sel);
        }
    }

    const int M = std::min<int>(feedback_terms, static_cast<int>(cands.size()));
    if (M <= 0) return weighted_bm25_pool(index, final_weights, k1, b, k, pool);
    std::partial_sort(cands.begin(), cands.begin() + M, cands.end(),
                       [](const auto& a, const auto& b) {
                           if (a.second != b.second) return a.second > b.second;
                           return a.first < b.first;
                       });
    cands.resize(M);

    if (rm3_interp) {
        double rsum = 0.0;
        for (auto& c : cands) rsum += c.second;
        if (rsum <= 0.0) rsum = 1.0;
        for (auto& kv : orig_qtf) final_weights[kv.first] = lambda_orig * (static_cast<double>(kv.second) / total_q);
        for (auto& c : cands) final_weights[index.term_for_id(c.first)] += (1.0 - lambda_orig) * (c.second / rsum);
        double omass = 0.0;
        for (auto& kv : orig_qtf) omass += final_weights[kv.first];
        const double scale = omass > 1e-12 ? total_q / omass : 1.0;
        for (auto& kv : final_weights) kv.second *= scale;
    } else {
        for (auto& c : cands) final_weights[index.term_for_id(c.first)] = expansion_weight;
    }
    return weighted_bm25_pool(index, final_weights, k1, b, k, pool);
}

std::vector<std::pair<std::string, double>> bo1_score(const InvertedIndex& index, const std::string& query, int k,
                                                        double k1, double b, int feedback_docs, int feedback_terms,
                                                        double expansion_weight) {
    std::vector<std::string> orig_tokens = index.analyze(query);
    if (orig_tokens.empty() || k <= 0) return {};

    std::unordered_map<std::string, uint32_t> orig_qtf;
    for (auto& t : orig_tokens) ++orig_qtf[t];

    auto initial = feedback_set(index, orig_qtf, k1, b, feedback_docs);

    std::unordered_map<std::string, double> final_weights;
    for (auto& kv : orig_qtf) final_weights[kv.first] = static_cast<double>(kv.second);
    if (initial.empty())
        return weighted_bm25_topk(index, final_weights, k1, b, k);

    index.ensure_forward_index();
    const double Ndocs = static_cast<double>(index.num_docs());

    // tf_x(w): total frequency of w across the feedback set.
    std::unordered_map<uint32_t, uint64_t> tfx;
    for (auto& ds : initial)
        for (auto& term_tf : index.forward_terms(ds.first))
            tfx[term_tf.first] += term_tf.second;

    std::vector<std::pair<uint32_t, double>> cands;
    cands.reserve(tfx.size());
    for (auto& kv : tfx) {
        const std::string& s = index.term_for_id(kv.first);
        if (s.size() <= 1) continue;
        if (orig_qtf.count(s)) continue;
        if (is_all_digits(s)) continue;
        if (index.term_idf(kv.first) <= 0.0) continue;
        const uint64_t ctf = index.term_ctf(kv.first);
        if (ctf == 0) continue;
        const double Pn = static_cast<double>(ctf) / Ndocs;
        const double tf_x = static_cast<double>(kv.second);
        const double w = tf_x * std::log2((1.0 + Pn) / Pn) + std::log2(1.0 + Pn);
        cands.emplace_back(kv.first, w);
    }
    const int M = std::min<int>(feedback_terms, static_cast<int>(cands.size()));
    if (M <= 0)
        return weighted_bm25_topk(index, final_weights, k1, b, k);
    std::partial_sort(cands.begin(), cands.begin() + M, cands.end(),
                       [](const auto& a, const auto& b) { return a.second > b.second; });
    cands.resize(M);

    const double wmax = cands.front().second > 1e-12 ? cands.front().second : 1.0;
    for (auto& c : cands)
        final_weights[index.term_for_id(c.first)] += expansion_weight * (c.second / wmax);

    return weighted_bm25_topk(index, final_weights, k1, b, k);
}

} // namespace sparseidx
