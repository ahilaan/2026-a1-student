#pragma once
#include <string>
#include <unordered_map>
#include <vector>

namespace sparseidx {

// Optional surface-form -> Porter-stem memo. The stemmer is a pure
// function of its input, and index-time tokenization stems ~100x more
// tokens than there are distinct surface forms, so build_index() passes
// one of these through tokenize() to skip re-stemming repeats. Not used
// on the (tiny) query path. Safe to reuse across documents and across
// indexes; never affects the tokens produced.
using StemCache = std::unordered_map<std::string, std::string>;

// Which normalization steps the tokenizer applies. Persisted verbatim
// into the index (see index.h/.cpp, meta.bin) so load_index() can
// reconstruct the exact analyzer build_index() used — query analysis
// must match index-time analysis or lexical lookups silently miss.
struct AnalyzerConfig {
    bool remove_stopwords = false;
    bool stem = false;
    // PLAN P7 §12: for a hyphen/slash-connected run of 2+ alphanumeric
    // segments (COVID-19, SARS-CoV-2, alpha/beta), also emit one joined
    // compound token prefixed with '#' (which the plain tokenizer can
    // never produce): "#covid19", "#sarscov2", "#alphabeta". The compound
    // is lower-cased, never Porter-stemmed, length-capped. Applied
    // identically to documents and queries.
    bool emit_compounds = false;
    // When emit_compounds is on: skip emitting a standalone token for a
    // segment that is a bare 1-2 digit number AND part of a compound
    // (the "19" in COVID-19) -- it carries almost no information on its
    // own but should stay inside the compound. §12.2.
    bool drop_compound_digits = false;
};

// Tokenize `text`: ASCII-lowercase, split into maximal runs of [a-z0-9],
// matching the starter repo's original `[a-z0-9]+` regex over lowercased
// text. Non-ASCII bytes act as separators in both this and the original
// Python tokenizer, which is fine given the assignment's "documents are
// in English" guarantee. Optionally drops stopwords and/or stems the
// remaining tokens (stopword check happens on the surface form, before
// stemming, since stemming a stopword is meaningless).
std::vector<std::string> tokenize(const std::string& text, const AnalyzerConfig& cfg);

// As above, but memoize Porter stems through `stem_cache` (nullptr = no
// caching, identical to the two-argument form). Output is byte-for-byte
// the same either way.
std::vector<std::string> tokenize(const std::string& text, const AnalyzerConfig& cfg, StemCache* stem_cache);

bool is_stopword(const std::string& token);

} // namespace sparseidx
