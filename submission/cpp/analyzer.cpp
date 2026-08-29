#include "analyzer.h"
#include "porter_stemmer.h"
#include <cstdint>
#include <unordered_set>

namespace sparseidx {
namespace {

// Standard English stopword list (NLTK-style), normalized to the same
// alphanumeric-only shape our tokenizer produces — e.g. "don't" is
// tokenized as "don","t", so both fragments are listed rather than the
// apostrophe form, which would never match a token.
const std::unordered_set<std::string>& stopword_set() {
    static const std::unordered_set<std::string> words = {
        "a","about","above","after","again","against","all","am","an","and","any","are","as","at",
        "be","because","been","before","being","below","between","both","but","by",
        "can","cannot","could",
        "did","do","does","doing","down","during",
        "each","few","for","from","further",
        "had","has","have","having","he","her","here","hers","herself","him","himself","his","how",
        "i","if","in","into","is","it","its","itself",
        "just",
        "me","more","most","my","myself",
        "no","nor","not","now",
        "of","off","on","once","only","or","other","our","ours","ourselves","out","over","own",
        "s","same","she","should","so","some","such",
        "t","than","that","the","their","theirs","them","themselves","then","there","these","they",
        "this","those","through","to","too",
        "under","until","up",
        "very",
        "was","we","were","what","when","where","which","while","who","whom","why","will","with",
        "would",
        "you","your","yours","yourself","yourselves",
        // apostrophe-contraction remnants left over once the tokenizer
        // strips punctuation ("don't" -> "don","t"; "we're" -> "we","re")
        "don","ll","re","ve","d","m","o","y","ain","aren","couldn","didn","doesn","hadn","hasn",
        "haven","isn","ma","mightn","mustn","needn","shan","shouldn","wasn","weren","won","wouldn",
    };
    return words;
}

} // namespace

bool is_stopword(const std::string& token) {
    return stopword_set().count(token) != 0;
}

namespace {

bool is_short_number(const std::string& s) {
    if (s.empty() || s.size() > 2) return false;
    for (char c : s)
        if (c < '0' || c > '9') return false;
    return true;
}

constexpr size_t kMaxCompoundLen = 40;

// Emit a segment as an ordinary analyzed token (stopword filter + stem).
void emit_segment(std::vector<std::string>& tokens, const std::string& seg, const AnalyzerConfig& cfg,
                   StemCache* stem_cache) {
    if (cfg.remove_stopwords && is_stopword(seg)) return;
    if (!cfg.stem) {
        tokens.push_back(seg);
        return;
    }
    if (stem_cache != nullptr) {
        auto it = stem_cache->find(seg);
        if (it != stem_cache->end()) {
            tokens.push_back(it->second);
            return;
        }
        std::string stemmed = porter_stem(seg);
        tokens.push_back(stemmed);
        stem_cache->emplace(seg, std::move(stemmed));
        return;
    }
    tokens.push_back(porter_stem(seg));
}

}  // namespace

std::vector<std::string> tokenize(const std::string& text, const AnalyzerConfig& cfg) {
    return tokenize(text, cfg, nullptr);
}

std::vector<std::string> tokenize(const std::string& text, const AnalyzerConfig& cfg, StemCache* stem_cache) {
    std::vector<std::string> tokens;

    if (!cfg.emit_compounds) {
        // Fast path: the original char-by-char tokenizer.
        std::string current;
        current.reserve(16);
        auto flush = [&]() {
            if (!current.empty()) {
                emit_segment(tokens, current, cfg, stem_cache);
                current.clear();
            }
        };
        for (unsigned char c : text) {
            char lc = 0;
            if (c >= 'A' && c <= 'Z') lc = static_cast<char>(c - 'A' + 'a');
            else if (c >= 'a' && c <= 'z') lc = static_cast<char>(c);
            else if (c >= '0' && c <= '9') lc = static_cast<char>(c);
            if (lc) current.push_back(lc);
            else flush();
        }
        flush();
        return tokens;
    }

    // Compound-aware path: collect alphanumeric segments plus the joiner
    // between each pair (a single '-' or '/' is a "soft" join; anything
    // else -- whitespace, a period, multiple punctuation chars -- is a
    // hard break, joiner 0). Then emit each segment normally, and for each
    // maximal soft-joined run of >=2 segments emit one '#'-prefixed joined
    // compound.
    std::vector<std::string> seg;
    std::vector<char> joiner;  // joiner[i] connects seg[i] to seg[i+1]; last entry unused
    std::string current;
    std::string sepbuf;
    for (unsigned char c : text) {
        char lc = 0;
        if (c >= 'A' && c <= 'Z') lc = static_cast<char>(c - 'A' + 'a');
        else if (c >= 'a' && c <= 'z') lc = static_cast<char>(c);
        else if (c >= '0' && c <= '9') lc = static_cast<char>(c);

        if (lc) {
            if (current.empty() && !seg.empty()) {
                char j = 0;
                if (sepbuf.size() == 1 && (sepbuf[0] == '-' || sepbuf[0] == '/')) j = sepbuf[0];
                joiner.back() = j;
            }
            current.push_back(lc);
            sepbuf.clear();
        } else {
            if (!current.empty()) {
                seg.push_back(current);
                joiner.push_back(0);
                current.clear();
            }
            sepbuf.push_back(static_cast<char>(c));
        }
    }
    if (!current.empty()) {
        seg.push_back(current);
        joiner.push_back(0);
    }

    // Which segments belong to a soft-joined compound of size >= 2.
    std::vector<uint8_t> in_compound(seg.size(), 0);
    for (size_t i = 0; i + 1 < seg.size(); ++i) {
        if (joiner[i] == '-' || joiner[i] == '/') {
            in_compound[i] = 1;
            in_compound[i + 1] = 1;
        }
    }

    for (size_t i = 0; i < seg.size(); ++i) {
        if (cfg.drop_compound_digits && in_compound[i] && is_short_number(seg[i])) continue;
        emit_segment(tokens, seg[i], cfg, stem_cache);
    }

    size_t i = 0;
    while (i < seg.size()) {
        size_t j = i;
        std::string compound = seg[i];
        while (j + 1 < seg.size() && (joiner[j] == '-' || joiner[j] == '/')) {
            compound += seg[j + 1];
            ++j;
        }
        if (j > i && compound.size() <= kMaxCompoundLen) {
            tokens.push_back("#" + compound);
        }
        i = j + 1;
    }
    return tokens;
}

} // namespace sparseidx
