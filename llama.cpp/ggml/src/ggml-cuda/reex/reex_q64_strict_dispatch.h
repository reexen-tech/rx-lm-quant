#pragma once

#include <cstring>

// Pure host classifier for the fixed Qwen3.5 vision W8A8 contract.
// The accepted set is exactly 2 projector weights plus 27 blocks * 3 weights.
static inline bool reex_q64_is_strict_vision_w8a8_name(const char * name) {
    if (name == nullptr) {
        return false;
    }

    if (std::strcmp(name, "mm.0.weight") == 0 || std::strcmp(name, "mm.2.weight") == 0) {
        return true;
    }

    constexpr char prefix[] = "v.blk.";
    if (std::strncmp(name, prefix, sizeof(prefix) - 1) != 0) {
        return false;
    }

    const char * cursor = name + sizeof(prefix) - 1;
    if (*cursor < '0' || *cursor > '9') {
        return false;
    }

    int block = *cursor++ - '0';
    if (*cursor >= '0' && *cursor <= '9') {
        if (block == 0) {
            return false; // no leading zeroes
        }
        block = block * 10 + (*cursor++ - '0');
        if (*cursor >= '0' && *cursor <= '9') {
            return false; // the strict range needs at most two digits
        }
    }
    if (block > 26 || *cursor++ != '.') {
        return false;
    }

    return std::strcmp(cursor, "attn_qkv.weight") == 0 ||
           std::strcmp(cursor, "attn_out.weight") == 0 ||
           std::strcmp(cursor, "ffn_up.weight") == 0;
}
