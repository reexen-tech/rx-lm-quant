#pragma once

// MUL_MAT reserves src[2] and src[3] for operand scales. The Sage mask
// must remain a graph dependency without triggering either scale pass.
constexpr int REEX_SAGE_MM_MASK_SRC = 4;
