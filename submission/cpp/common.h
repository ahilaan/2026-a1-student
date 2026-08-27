#pragma once
#include <cstdint>

namespace sparseidx {

// One posting: which document, how many times the term occurred in it.
// Fixed-width for now (index-size format v1) — see index.h/.cpp for the
// on-disk layout and the compression upgrade path (delta+varint) noted
// there.
struct Posting {
    uint32_t doc;
    uint32_t tf;
};

} // namespace sparseidx
