#include "reex/reex_sage_attention.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool condition, const std::string & reason) {
    if (!condition) { throw std::runtime_error(reason); }
}

} // namespace

int main(int argc, char ** argv) {
    try {
        require(argc == 3 && std::string(argv[1]) == "--expect-enabled" &&
                (std::string(argv[2]) == "0" || std::string(argv[2]) == "1"),
                "usage: reex-sage-runtime-gate-test --expect-enabled 0|1");
        const bool expected_enabled = std::string(argv[2]) == "1";
        const bool actual_enabled = reex_sage_a8w8_enabled();
        require(actual_enabled == expected_enabled, "actual Sage runtime enable decision differs from contract");
        size_t checks = 1;
        ggml_tensor key {}, query {};
        key.type = GGML_TYPE_BF16;
        query.type = GGML_TYPE_F32;
        key.ne[0] = query.ne[0] = 128;
        key.ne[1] = 256;
        require(reex_sage_softmax_scale(0.125f, &key, &query) == (expected_enabled ? 1.0f : 0.125f),
                "BF16 Sage QK must apply the scaling factor exactly once");
        ++checks;
        for (const auto kind : {REEX_SAGE_MM_QK, REEX_SAGE_MM_PV, REEX_SAGE_MM_PLAIN}) {
            for (float scale : {1.0f, 0.125f, 0.0f, -2.0f}) {
                for (auto op : {GGML_OP_MUL_MAT, GGML_OP_ADD}) {
                    ggml_tensor tensor {};
                    tensor.op = op;
                    tensor.type = GGML_TYPE_F32;
                    std::memset(tensor.op_params, 0x5a, sizeof(tensor.op_params));
                    std::vector<uint8_t> expected(sizeof(tensor.op_params), 0x5a);
                    const bool tagged = expected_enabled && kind != REEX_SAGE_MM_PLAIN && op == GGML_OP_MUL_MAT;
                    if (tagged) {
                        const int32_t tag = static_cast<int32_t>(kind);
                        std::memcpy(expected.data() + sizeof(int32_t), &tag, sizeof(tag));
                        std::memcpy(expected.data() + 2 * sizeof(int32_t), &scale, sizeof(scale));
                    }
                    reex_sage_tag_mm(&tensor, kind, scale);
                    require(std::memcmp(expected.data(), tensor.op_params, expected.size()) == 0,
                            "Sage tag helper mutated op_params contrary to runtime/operation/kind/scale contract");
                    ++checks;
                }
            }
            reex_sage_tag_mm(nullptr, kind, 0.125f);
            ++checks;
        }
        const char * environment = std::getenv("LLAMA_REEX_SAGE_A8W8");
        std::cout << "SAGE_RUNTIME_GATE checks=" << checks << " failed=0 enabled=" << actual_enabled
                  << " env=" << (environment ? environment : "<unset>") << '\n';
        return 0;
    } catch (const std::exception & error) {
        std::cerr << "SAGE_RUNTIME_GATE failed=1 reason=" << error.what() << '\n';
        return 1;
    }
}
