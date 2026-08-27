#include "boolean.h"

#include <algorithm>
#include <stdexcept>
#include <unordered_set>

namespace sparseidx {
namespace {

std::vector<uint32_t> intersect_sorted(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
    std::vector<uint32_t> out;
    out.reserve(std::min(a.size(), b.size()));
    size_t i = 0, j = 0;
    while (i < a.size() && j < b.size()) {
        if (a[i] == b[j]) {
            out.push_back(a[i]);
            ++i;
            ++j;
        } else if (a[i] < b[j]) {
            ++i;
        } else {
            ++j;
        }
    }
    return out;
}

std::vector<std::string> unique_terms(const InvertedIndex& index, const std::string& query) {
    std::vector<std::string> tokens = index.analyze(query);
    std::sort(tokens.begin(), tokens.end());
    tokens.erase(std::unique(tokens.begin(), tokens.end()), tokens.end());
    return tokens;
}

} // namespace

std::vector<std::string> boolean_search(const InvertedIndex& index, const std::string& query,
                                         const std::string& mode) {
    if (mode != "and" && mode != "or")
        throw std::invalid_argument("boolean_search: mode must be \"and\" or \"or\", got \"" + mode + "\"");

    std::vector<std::string> terms = unique_terms(index, query);
    if (terms.empty()) return {};

    bool is_and = (mode == "and");

    if (is_and) {
        std::vector<std::vector<uint32_t>> lists;
        lists.reserve(terms.size());
        for (auto& t : terms) {
            uint32_t count = 0;
            const Posting* p = index.postings_for(t, count);
            if (count == 0) return {};  // any missing term empties a conjunction
            std::vector<uint32_t> docs;
            docs.reserve(count);
            for (uint32_t i = 0; i < count; ++i) docs.push_back(p[i].doc);
            lists.push_back(std::move(docs));
        }
        // Rarest list first so early intersections shrink the working set fast.
        std::sort(lists.begin(), lists.end(),
                  [](const auto& a, const auto& b) { return a.size() < b.size(); });

        std::vector<uint32_t> acc = std::move(lists[0]);
        for (size_t i = 1; i < lists.size() && !acc.empty(); ++i) {
            acc = intersect_sorted(acc, lists[i]);
        }
        std::vector<std::string> out;
        out.reserve(acc.size());
        for (uint32_t d : acc) out.push_back(index.external_id(d));
        return out;
    }

    // Disjunctive: union across all terms' postings, deduplicated, then
    // sorted by internal doc id so the result order doesn't depend on
    // query term order / which term's postings happened to be walked
    // first (still an unranked set per the interface, just deterministic
    // in a way that doesn't leak iteration incidentals).
    std::unordered_set<uint32_t> seen;
    std::vector<uint32_t> matched;
    for (auto& t : terms) {
        uint32_t count = 0;
        const Posting* p = index.postings_for(t, count);
        for (uint32_t i = 0; i < count; ++i) {
            if (seen.insert(p[i].doc).second) matched.push_back(p[i].doc);
        }
    }
    std::sort(matched.begin(), matched.end());
    std::vector<std::string> out;
    out.reserve(matched.size());
    for (uint32_t d : matched) out.push_back(index.external_id(d));
    return out;
}

} // namespace sparseidx
