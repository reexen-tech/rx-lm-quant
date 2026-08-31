#pragma once

#include "llama.h"

// === REEX BEGIN: private Q64 llama_ftype IDs ===
// Keep custom file types private to the upper-layer migration so the public
// llama.h ABI remains identical to official ece963f.
static constexpr llama_ftype LLAMA_FTYPE_MOSTLY_Q4_0_64  = (llama_ftype) 516;
static constexpr llama_ftype LLAMA_FTYPE_MOSTLY_Q8_0_64  = (llama_ftype) 517;
static constexpr llama_ftype LLAMA_FTYPE_MOSTLY_Q4_1_64  = (llama_ftype) 518;
static constexpr llama_ftype LLAMA_FTYPE_MOSTLY_Q5_0_64  = (llama_ftype) 519;
static constexpr llama_ftype LLAMA_FTYPE_MOSTLY_Q5_1_64  = (llama_ftype) 520;
static constexpr llama_ftype LLAMA_FTYPE_MOSTLY_Q8_1_64  = (llama_ftype) 521;
static constexpr llama_ftype LLAMA_FTYPE_MOSTLY_Q4_K_64  = (llama_ftype) 522;
static constexpr llama_ftype LLAMA_FTYPE_MOSTLY_Q2_K_64  = (llama_ftype) 523;
static constexpr llama_ftype LLAMA_FTYPE_MOSTLY_Q3_K_64  = (llama_ftype) 524;
static constexpr llama_ftype LLAMA_FTYPE_MOSTLY_Q5_K_64  = (llama_ftype) 525;
static constexpr llama_ftype LLAMA_FTYPE_MOSTLY_Q6_K_64  = (llama_ftype) 526;
static constexpr llama_ftype LLAMA_FTYPE_MOSTLY_Q5_K_64S = (llama_ftype) 527;
static constexpr llama_ftype LLAMA_FTYPE_MOSTLY_Q4_K_64S = (llama_ftype) 528;
static constexpr llama_ftype LLAMA_FTYPE_MOSTLY_Q2_K_64S = (llama_ftype) 529;
// === REEX END: private Q64 llama_ftype IDs ===
