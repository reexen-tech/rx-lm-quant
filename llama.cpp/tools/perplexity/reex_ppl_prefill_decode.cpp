#include "reex_ppl_prefill_decode.h"

#include "log.h"

#include <algorithm>
#include <cstring>
#include <istream>
#include <ostream>

static const char REEX_PPL_RPD_MAGIC[8] = { 'R', 'P', 'D', 'L', 'O', 'G', '0', '1' };

int reex_ppl_n_scored(int n_ctx) {
    return n_ctx / 2 - 1;
}

void reex_ppl_write_magic(std::ostream & out) {
    out.write(REEX_PPL_RPD_MAGIC, 8);
}

bool reex_ppl_check_magic(const char check[8], bool read_ok, const char * path) {
    if (!read_ok || std::memcmp(check, REEX_PPL_RPD_MAGIC, 8) != 0) {
        LOG_ERR("kl_divergence: %s is not a --reex-ppl-prefill-decode logits file (need magic RPDLOG01; dump with the same flag)\n",
                path);
        return false;
    }
    return true;
}

void reex_ppl_write_n_scored(std::ostream & out, int n_scored) {
    out.write(reinterpret_cast<const char *>(&n_scored), sizeof(n_scored));
}

bool reex_ppl_read_n_scored(std::istream & in, int expected, const char * path) {
    int n_scored_file = 0;
    in.read(reinterpret_cast<char *>(&n_scored_file), sizeof(n_scored_file));
    if (in.fail() || n_scored_file != expected) {
        LOG_ERR("kl_divergence: %s n_scored=%d does not match official second half (%d); dump and eval with the same --reex-ppl-prefill-decode and -c\n",
                path, n_scored_file, expected);
        return false;
    }
    return true;
}

void reex_ppl_log_config(const char * func, int n_ctx, int n_batch) {
    const int first = n_ctx / 2;
    const int n_scored = reex_ppl_n_scored(n_ctx);
    LOG_INF("%s: REEX ppl prefill-decode: prefill %d tokens, then decode %d tokens (n_tokens=1, official second half)\n",
            func, first, n_scored);
    if (n_batch <= 1) {
        LOG_WRN("%s: -b %d makes prefill token-by-token; use a larger -b for serving-shaped prefill\n",
                func, n_batch);
    }
}

bool reex_ppl_override_parallel(common_params & params) {
    if (!params.reex_ppl_prefill_decode) {
        return true;
    }
    if (params.ppl_stride > 0) {
        LOG_ERR("llama_perplexity: --reex-ppl-prefill-decode cannot be combined with --ppl-stride\n");
        return false;
    }
    params.n_parallel = 1;
    return true;
}

bool reex_ppl_eval_chunk(
        llama_context * ctx,
        common_batch & batch,
        llama_token * chunk,
        int n_ctx,
        int n_batch,
        int n_vocab,
        bool add_bos,
        llama_token bos,
        std::vector<float> & logits_out) {
    const int first = n_ctx / 2;
    const int n_scored = reex_ppl_n_scored(n_ctx);
    logits_out.clear();
    logits_out.reserve(size_t(n_scored) * n_vocab);

    const llama_token token0 = chunk[0];
    if (add_bos) {
        chunk[0] = bos;
    }

    for (int pos = 0; pos < first; pos += n_batch) {
        const int bs = std::min(n_batch, first - pos);
        batch.clear();
        for (int k = 0; k < bs; ++k) {
            batch.add(chunk[pos + k], pos + k, 0, false);
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
            chunk[0] = token0;
            return false;
        }
    }

    chunk[0] = token0;

    for (int i = 0; i < n_scored; ++i) {
        const int pos = first + i;
        batch.clear();
        batch.add(chunk[pos], pos, 0, true);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
            return false;
        }
        const float * row = llama_get_logits(ctx);
        if (row == nullptr) {
            return false;
        }
        logits_out.insert(logits_out.end(), row, row + n_vocab);
    }
    return true;
}
