#pragma once

#include "common.h"
#include "llama.h"

#include <iosfwd>
#include <vector>

// Serving-shaped PPL/KL: prefill [0, n_ctx/2), then n_tokens=1 decode for the
// official second half (n_ctx/2-1). Call only from REEX seams in perplexity.cpp.

int  reex_ppl_n_scored(int n_ctx);

void reex_ppl_write_magic(std::ostream & out);
bool reex_ppl_check_magic(const char check[8], bool read_ok, const char * path);
void reex_ppl_write_n_scored(std::ostream & out, int n_scored);
bool reex_ppl_read_n_scored(std::istream & in, int expected, const char * path);

void reex_ppl_log_config(const char * func, int n_ctx, int n_batch);

// When the CLI flag is on: reject --ppl-stride and force n_parallel=1.
// When off: no-op. Returns false if the process should exit.
bool reex_ppl_override_parallel(common_params & params);

bool reex_ppl_eval_chunk(
        llama_context * ctx,
        common_batch & batch,
        llama_token * chunk,
        int n_ctx,
        int n_batch,
        int n_vocab,
        bool add_bos,
        llama_token bos,
        std::vector<float> & logits_out);
