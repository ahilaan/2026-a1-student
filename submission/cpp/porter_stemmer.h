#pragma once
#include <string>

namespace sparseidx {

// Classic Porter (1980) stemmer, implemented from scratch against the
// algorithm description (M.F. Porter, "An algorithm for suffix
// stripping", Program 14(3), 1980) — not a wrapped third-party library.
// Operates on lowercase ASCII tokens (matches this project's tokenizer
// output); undefined-but-harmless on anything else.
std::string porter_stem(const std::string& word);

} // namespace sparseidx
