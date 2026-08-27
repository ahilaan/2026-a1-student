#include "bm25.h"

#include <algorithm>
#include <cmath>
#include <unordered_map>

namespace sparseidx {

std::vector<std::pair<std::string, double>> bm25_score(const InvertedIndex& index, const std::string& query,
                                                         int k, double k1, double b) {
    std::vector<std::string> tokens = index.analyze(query);
    if (tokens.empty() || k <= 0) return {};

    // The documented formula sums over query terms q1..qn as given,
    // repeats included (no k3/query-tf saturation term) — so a term
    // occurring twice in the query contributes its per-document term
    // twice. Counting per-term query frequency and multiplying is
    // mathematically identical to that repeated summation, without
    // walking a matched term's postings list more than once.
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
        if (df == 0) continue;  // out-of-vocabulary query term contributes nothing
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
        }
    }

    std::vector<std::pair<uint32_t, double>> scored;
    scored.reserve(touched.size());
    for (uint32_t doc : touched) scored.emplace_back(doc, scratch[doc]);
    for (uint32_t doc : touched) {
        scratch[doc] = 0.0;
        flags[doc] = 0;
    }

    int kk = std::min<int>(k, static_cast<int>(scored.size()));
    std::partial_sort(scored.begin(), scored.begin() + kk, scored.end(),
                       [](const auto& a, const auto& b) {
                           if (a.second != b.second) return a.second > b.second;
                           return a.first < b.first;
                       });
    scored.resize(kk);

    std::vector<std::pair<std::string, double>> out;
    out.reserve(scored.size());
    for (auto& ds : scored) out.emplace_back(index.external_id(ds.first), ds.second);
    return out;
}

} // namespace sparseidx
