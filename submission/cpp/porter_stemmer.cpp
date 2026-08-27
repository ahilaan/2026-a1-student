#include "porter_stemmer.h"
#include <utility>

namespace sparseidx {
namespace {

bool is_vowel_char(char c) {
    return c == 'a' || c == 'e' || c == 'i' || c == 'o' || c == 'u';
}

// cons(w, i): true if w[i] is a consonant. Porter's Y rule: Y is a
// consonant when it is the first letter of the word or follows a vowel;
// it behaves as a vowel when it follows a consonant.
bool cons(const std::string& w, int i) {
    char c = w[i];
    if (is_vowel_char(c)) return false;
    if (c == 'y') {
        if (i == 0) return true;
        return !cons(w, i - 1);
    }
    return true;
}

// measure(w, upto): Porter's "m" — the number of VC sequences in the
// [C](VC)^m[V] decomposition of w[0..upto] inclusive.
int measure(const std::string& w, int upto) {
    int i = 0;
    int m = 0;
    while (i <= upto && cons(w, i)) ++i;
    while (i <= upto) {
        while (i <= upto && !cons(w, i)) ++i;
        if (i > upto) break;
        while (i <= upto && cons(w, i)) ++i;
        ++m;
    }
    return m;
}

bool contains_vowel(const std::string& w, int upto) {
    for (int i = 0; i <= upto && i < static_cast<int>(w.size()); ++i)
        if (!cons(w, i)) return true;
    return false;
}

bool ends_double_consonant(const std::string& w) {
    int n = static_cast<int>(w.size());
    if (n < 2) return false;
    if (w[n - 1] != w[n - 2]) return false;
    return cons(w, n - 1);
}

// cvc(w): word ends consonant-vowel-consonant, and the final consonant is
// not w, x, or y (Porter's *o condition).
bool ends_cvc(const std::string& w) {
    int n = static_cast<int>(w.size());
    if (n < 3) return false;
    int i = n - 1;
    if (!cons(w, i)) return false;
    char last = w[i];
    if (last == 'w' || last == 'x' || last == 'y') return false;
    if (cons(w, i - 1)) return false;
    if (!cons(w, i - 2)) return false;
    return true;
}

bool ends_with(const std::string& w, const std::string& suffix) {
    if (suffix.size() > w.size()) return false;
    return w.compare(w.size() - suffix.size(), suffix.size(), suffix) == 0;
}

std::string strip_suffix(const std::string& w, size_t suffix_len) {
    return w.substr(0, w.size() - suffix_len);
}

} // namespace

std::string porter_stem(const std::string& input) {
    if (input.size() <= 2) return input;
    std::string w = input;

    // Step 1a
    {
        struct { const char* s; const char* r; } rules[] = {
            {"sses", "ss"}, {"ies", "i"}, {"ss", "ss"}, {"s", ""},
        };
        for (auto& r : rules) {
            std::string suf(r.s);
            if (ends_with(w, suf)) { w = strip_suffix(w, suf.size()) + r.r; break; }
        }
    }

    // Step 1b (+ the cleanup that follows a successful ed/ing removal)
    {
        if (ends_with(w, "eed")) {
            std::string stem = strip_suffix(w, 3);
            if (measure(stem, (int)stem.size() - 1) > 0) w = stem + "ee";
        } else {
            bool applied = false;
            if (ends_with(w, "ed")) {
                std::string stem = strip_suffix(w, 2);
                if (contains_vowel(stem, (int)stem.size() - 1)) { w = stem; applied = true; }
            } else if (ends_with(w, "ing")) {
                std::string stem = strip_suffix(w, 3);
                if (contains_vowel(stem, (int)stem.size() - 1)) { w = stem; applied = true; }
            }
            if (applied) {
                if (ends_with(w, "at") || ends_with(w, "bl") || ends_with(w, "iz")) {
                    w += "e";
                } else if (ends_double_consonant(w) &&
                           !(w.back() == 'l' || w.back() == 's' || w.back() == 'z')) {
                    w.pop_back();
                } else if (measure(w, (int)w.size() - 1) == 1 && ends_cvc(w)) {
                    w += "e";
                }
            }
        }
    }

    // Step 1c
    if (ends_with(w, "y")) {
        std::string stem = strip_suffix(w, 1);
        if (contains_vowel(stem, (int)stem.size() - 1)) w = stem + "i";
    }

    // Step 2 (m > 0) — longer/overlapping suffixes listed before the
    // shorter suffixes they contain (e.g. "ational" before "tional"),
    // so the first textual match found is also the longest one.
    {
        static const std::pair<const char*, const char*> rules[] = {
            {"ational", "ate"}, {"tional", "tion"}, {"enci", "ence"}, {"anci", "ance"},
            {"izer", "ize"}, {"abli", "able"}, {"alli", "al"}, {"entli", "ent"},
            {"eli", "e"}, {"ousli", "ous"}, {"ization", "ize"}, {"ation", "ate"},
            {"ator", "ate"}, {"alism", "al"}, {"iveness", "ive"}, {"fulness", "ful"},
            {"ousness", "ous"}, {"aliti", "al"}, {"iviti", "ive"}, {"biliti", "ble"},
        };
        for (auto& r : rules) {
            std::string suf(r.first);
            if (ends_with(w, suf)) {
                std::string stem = strip_suffix(w, suf.size());
                if (measure(stem, (int)stem.size() - 1) > 0) w = stem + r.second;
                break;
            }
        }
    }

    // Step 3 (m > 0)
    {
        static const std::pair<const char*, const char*> rules[] = {
            {"icate", "ic"}, {"ative", ""}, {"alize", "al"}, {"iciti", "ic"},
            {"ical", "ic"}, {"ful", ""}, {"ness", ""},
        };
        for (auto& r : rules) {
            std::string suf(r.first);
            if (ends_with(w, suf)) {
                std::string stem = strip_suffix(w, suf.size());
                if (measure(stem, (int)stem.size() - 1) > 0) w = stem + r.second;
                break;
            }
        }
    }

    // Step 4 (m > 1); "ion" additionally requires the stem end in s or t.
    {
        static const std::pair<const char*, const char*> rules[] = {
            {"al", ""}, {"ance", ""}, {"ence", ""}, {"er", ""}, {"ic", ""}, {"able", ""},
            {"ible", ""}, {"ant", ""}, {"ement", ""}, {"ment", ""}, {"ent", ""},
            {"ion", ""}, {"ou", ""}, {"ism", ""}, {"ate", ""}, {"iti", ""}, {"ous", ""},
            {"ive", ""}, {"ize", ""},
        };
        for (auto& r : rules) {
            std::string suf(r.first);
            if (ends_with(w, suf)) {
                std::string stem = strip_suffix(w, suf.size());
                if (suf == "ion" && !(!stem.empty() && (stem.back() == 's' || stem.back() == 't')))
                    break; // longest match found; its condition failed -> no removal this step
                if (measure(stem, (int)stem.size() - 1) > 1) w = stem + r.second;
                break;
            }
        }
    }

    // Step 5a
    if (ends_with(w, "e")) {
        std::string stem = strip_suffix(w, 1);
        int m = measure(stem, (int)stem.size() - 1);
        if (m > 1 || (m == 1 && !ends_cvc(stem))) w = stem;
    }

    // Step 5b
    if (measure(w, (int)w.size() - 1) > 1 && ends_double_consonant(w) && !w.empty() && w.back() == 'l') {
        w.pop_back();
    }

    return w;
}

} // namespace sparseidx
