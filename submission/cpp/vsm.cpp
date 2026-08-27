#include "vsm.h"

#include <algorithm>
#include <cmath>
#include <unordered_map>

namespace sparseidx {

std::vector<std::pair<std::string, double>> vsm_score(const InvertedIndex& index, const std::string& query,
                                                        int k) {
    std::vector<std::string> tokens = index.analyze(query);
    if (tokens.empty() || k <= 0) return {};

    std::unordered_map<std::string, uint32_t> qtf;
    for (auto& t : tokens) ++qtf[t];

    const uint32_t N = index.num_docs();
    std::vector<double>& scratch = index.score_scratch();
    std::vector<uint8_t>& flags = index.touched_flags();
    std::vector<uint32_t> touched;

    double q_norm_sq = 0.0;

    for (auto& kv : qtf) {
        const std::string& term = kv.first;
        uint32_t tf_q = kv.second;
        uint32_t df = index.document_frequency(term);
        if (df == 0) continue;  // out-of-vocabulary query term: no evidence, skip

        double idf = std::log(static_cast<double>(N) / static_cast<double>(df));
        double wq = (1.0 + std::log(static_cast<double>(tf_q))) * idf;
        q_norm_sq += wq * wq;
        if (wq == 0.0) continue;

        uint32_t count = 0;
        const Posting* postings = index.postings_for(term, count);
        for (uint32_t i = 0; i < count; ++i) {
            uint32_t doc = postings[i].doc;
            uint32_t tf_d = postings[i].tf;
            double wd = (1.0 + std::log(static_cast<double>(tf_d))) * idf;
            if (!flags[doc]) {
                flags[doc] = 1;
                touched.push_back(doc);
            }
            scratch[doc] += wq * wd;
        }
    }

    double q_norm = std::sqrt(q_norm_sq);

    std::vector<std::pair<uint32_t, double>> scored;
    scored.reserve(touched.size());
    if (q_norm > 0.0) {
        for (uint32_t doc : touched) {
            double dn = index.doc_norm(doc);
            double sim = (dn > 0.0) ? scratch[doc] / (q_norm * dn) : 0.0;
            scored.emplace_back(doc, sim);
        }
    }
    for (uint32_t doc : touched) {
        scratch[doc] = 0.0;
        flags[doc] = 0;
    }

    int kk = std::min<int>(k, static_cast<int>(scored.size()));
    std::partial_sort(scored.begin(), scored.begin() + kk, scored.end(),
                       [](const auto& a, const auto& b) {
                           if (a.second != b.second) return a.second > b.second;
                           return a.first < b.first;  // deterministic tiebreak
                       });
    scored.resize(kk);

    std::vector<std::pair<std::string, double>> out;
    out.reserve(scored.size());
    for (auto& ds : scored) out.emplace_back(index.external_id(ds.first), ds.second);
    return out;
}

} // namespace sparseidx
