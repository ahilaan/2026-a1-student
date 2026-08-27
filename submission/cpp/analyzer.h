#pragma once
#include <string>
#include <vector>

namespace sparseidx {

// Which normalization steps the tokenizer applies. Persisted verbatim
// into the index (see index.h/.cpp, meta.bin) so load_index() can
// reconstruct the exact analyzer build_index() used — query analysis
// must match index-time analysis or lexical lookups silently miss.
struct AnalyzerConfig {
    bool remove_stopwords = false;
    bool stem = false;
};

// Tokenize `text`: ASCII-lowercase, split into maximal runs of [a-z0-9],
// matching the starter repo's original `[a-z0-9]+` regex over lowercased
// text. Non-ASCII bytes act as separators in both this and the original
// Python tokenizer, which is fine given the assignment's "documents are
// in English" guarantee. Optionally drops stopwords and/or stems the
// remaining tokens (stopword check happens on the surface form, before
// stemming, since stemming a stopword is meaningless).
std::vector<std::string> tokenize(const std::string& text, const AnalyzerConfig& cfg);

bool is_stopword(const std::string& token);

} // namespace sparseidx
