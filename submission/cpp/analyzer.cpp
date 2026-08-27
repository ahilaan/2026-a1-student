#include "analyzer.h"
#include "porter_stemmer.h"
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

std::vector<std::string> tokenize(const std::string& text, const AnalyzerConfig& cfg) {
    std::vector<std::string> tokens;
    std::string current;
    current.reserve(16);

    auto flush = [&]() {
        if (!current.empty()) {
            if (!(cfg.remove_stopwords && is_stopword(current))) {
                tokens.push_back(cfg.stem ? porter_stem(current) : current);
            }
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

} // namespace sparseidx
