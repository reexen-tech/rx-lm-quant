# tests/reex/ — all REEX tests.
#
# Parent always add_subdirectory(reex). Flag-specific tests are gated here.
# TurboQuant tests stay behind REEX_TURBOQUANT and use llama_build + llama_test
# so they do not pull in tests/get-model.cpp.

# === REEX BEGIN: thin-hook and LUT tests ===
add_executable(test-reex-gdn-norm src/test-reex-gdn-norm.cpp)
target_link_libraries(test-reex-gdn-norm PRIVATE ggml)
target_include_directories(test-reex-gdn-norm PRIVATE
  ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
if (GGML_REEX_LUT)
  target_compile_definitions(test-reex-gdn-norm PRIVATE GGML_REEX_LUT)
endif()
add_test(NAME test-reex-gdn-norm COMMAND test-reex-gdn-norm CPU)
# CUDA is explicitly requested by the sync validation on a GPU-equipped host:
# test-reex-gdn-norm CUDA0

if (GGML_USE_REEX_Q64)
  add_executable(test-reex-glmasr-spin src/test-reex-glmasr-spin.cpp)
  target_compile_definitions(test-reex-glmasr-spin PRIVATE GGML_USE_REEX_Q64)
  target_link_libraries(test-reex-glmasr-spin PRIVATE ggml)
  target_include_directories(test-reex-glmasr-spin PRIVATE ${PROJECT_SOURCE_DIR}/src)
  add_test(NAME test-reex-glmasr-spin COMMAND test-reex-glmasr-spin CPU)
endif()

llama_build_and_test(src/test-reex-custom-switch.cpp)
llama_build_and_test(src/test-reex-fattn-policy.cpp)

llama_build(src/test-reex-glmasr-bf16-graph.cpp LINK llama ggml)
function(reex_glmasr_graph_test suffix kind expectation)
  llama_test(test-reex-glmasr-bf16-graph NAME test-reex-glmasr-bf16-graph-${suffix}
    ARGS --case ${kind} --expect ${expectation} ${ARGN})
  set_tests_properties(test-reex-glmasr-bf16-graph-${suffix} PROPERTIES
    ENVIRONMENT "CUDA_VISIBLE_DEVICES=-1;LLAMA_REEX_SAGE_A8W8=0")
endfunction()
if (GGML_REEX_BF16_PIPELINE)
  target_compile_definitions(test-reex-glmasr-bf16-graph PRIVATE GGML_REEX_BF16_PIPELINE)
  set(REEX_LLAMA_BF16_EXPECTATION enabled)
else()
  set(REEX_LLAMA_BF16_EXPECTATION disabled)
endif()
foreach(kind glm glm-no-bias plain misleading-name missing-metadata wrong-role wrong-architecture wrong-runtime wrong-version moe cvec)
  reex_glmasr_graph_test(${kind} ${kind} ${REEX_LLAMA_BF16_EXPECTATION} --execute)
endforeach()
reex_glmasr_graph_test(non-llama non-llama disabled --execute)
if (NOT GGML_USE_REEX_Q64)
  reex_glmasr_graph_test(reject-r4 reject-r4 disabled)
endif()
reex_glmasr_graph_test(capacity28 glm-no-bias ${REEX_LLAMA_BF16_EXPECTATION} --layers 28)
reex_glmasr_graph_test(capacity28-moe moe ${REEX_LLAMA_BF16_EXPECTATION} --layers 28)
if (REEX_SAGE_A8W8)
  reex_glmasr_graph_test(capacity28-sage glm-no-bias ${REEX_LLAMA_BF16_EXPECTATION} --layers 28)
  set_tests_properties(test-reex-glmasr-bf16-graph-capacity28-sage PROPERTIES
    ENVIRONMENT "CUDA_VISIBLE_DEVICES=-1;LLAMA_REEX_SAGE_A8W8=1;LLAMA_REEX_SAGE_GROUP=64;LLAMA_REEX_SAGE_F16_KV=0;LLAMA_REEX_SAGE_FUSED_PREFILL=0")
  reex_glmasr_graph_test(sage sage ${REEX_LLAMA_BF16_EXPECTATION})
  set_tests_properties(test-reex-glmasr-bf16-graph-sage PROPERTIES
    ENVIRONMENT "CUDA_VISIBLE_DEVICES=-1;LLAMA_REEX_SAGE_A8W8=1;LLAMA_REEX_SAGE_GROUP=64;LLAMA_REEX_SAGE_F16_KV=0;LLAMA_REEX_SAGE_FUSED_PREFILL=0")
endif()
unset(REEX_LLAMA_BF16_EXPECTATION)

if (GGML_REEX_LUT)
  add_executable(test-reex-lut src/test-reex-lut.cpp)
  target_link_libraries(test-reex-lut PRIVATE ggml)
  target_compile_definitions(test-reex-lut PRIVATE
    GGML_REEX_LUT
    GGML_REEX_LUT_SEGMENTS=${GGML_REEX_LUT_SEGMENTS})
  target_include_directories(test-reex-lut PRIVATE
    ${PROJECT_SOURCE_DIR}/ggml/src
    ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cpu
    ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda/reex)
  if (TARGET ggml-cuda)
    target_link_libraries(test-reex-lut PRIVATE ggml-cuda)
    target_compile_definitions(test-reex-lut PRIVATE GGML_CUDA)
  endif()

  if (GGML_REEX_LUT_SFU_TANH)
    add_executable(test-reex-sfu-tanh src/test-reex-sfu-tanh.cpp)
    target_compile_definitions(test-reex-sfu-tanh PRIVATE
      GGML_REEX_LUT_SFU
      GGML_REEX_LUT_SFU_TANH)
    target_include_directories(test-reex-sfu-tanh PRIVATE
      ${PROJECT_SOURCE_DIR}/ggml/include)
    add_test(NAME test-reex-sfu-tanh COMMAND test-reex-sfu-tanh)
  endif()

  # 该程序只输出聚合精度指标，因此不注册为 CTest pass/fail 门禁。
  add_executable(test-reex-div-precision src/test-reex-div-precision.cpp)
  target_link_libraries(test-reex-div-precision PRIVATE ggml)
  target_compile_definitions(test-reex-div-precision PRIVATE GGML_REEX_LUT)
  target_include_directories(test-reex-div-precision PRIVATE
    ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cpu
    ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda/reex)
  if (TARGET ggml-cuda)
    target_link_libraries(test-reex-div-precision PRIVATE ggml-cuda)
    target_compile_definitions(test-reex-div-precision PRIVATE GGML_CUDA)
  endif()
endif()

if (GGML_USE_REEX_Q64)
  # Internal model-level diagnostics used by the Q4_0_64/Q8_0_64 release gate.
  llama_build(src/eval_single_token.cpp)
  llama_build(src/dump_moe_prefill.cpp)
  if (GGML_REEX_GEMM)
    target_compile_definitions(eval_single_token PRIVATE GGML_REEX_GEMM)
  endif()

  llama_build_and_test(src/test-reex-q64-strict-dispatch.cpp)
  target_compile_definitions(test-reex-q64-strict-dispatch PRIVATE
    GGML_USE_REEX_Q64)
  target_include_directories(test-reex-q64-strict-dispatch PRIVATE
    ${PROJECT_SOURCE_DIR}/ggml/src
    ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda/reex)

  if (TARGET ggml-cuda)
    llama_build_and_test(src/test-reex-q64-activation-scale.cpp)
    target_link_libraries(test-reex-q64-activation-scale PRIVATE ggml-cuda)

    if (GGML_REEX_BF16_SCALE)
      target_link_libraries(test-reex-q64-strict-dispatch PRIVATE ggml-cuda)
      target_compile_definitions(test-reex-q64-strict-dispatch PRIVATE
        GGML_REEX_BF16_SCALE)
    endif()
  endif()
endif()

if (GGML_REEX_LINEAR_ATTN_FIXED_SIM)
  llama_build_and_test(src/test-reex-fixed-quant-roundtrip.cpp)
  target_compile_definitions(test-reex-fixed-quant-roundtrip PRIVATE
    GGML_REEX_LINEAR_ATTN_FIXED_SIM
    GGML_REEX_BF16_SCALE)
  if (TARGET ggml-cuda)
    target_link_libraries(test-reex-fixed-quant-roundtrip PRIVATE ggml-cuda)
    target_compile_definitions(test-reex-fixed-quant-roundtrip PRIVATE GGML_CUDA)
  endif()
endif()
# === REEX END: thin-hook and LUT tests ===

if (NOT REEX_TURBOQUANT)
    return()
endif()

# P1.2 acceptance: quantize_row → dequantize_row contraction for TQ_K3 / V2 / V4.
#
# We use llama_build + llama_test (rather than llama_build_and_test) so we
# don't drag in tests/get-model.cpp from the parent directory — these tests
# are self-contained and don't load gguf models.
llama_build(src/test-reex-turboquant-block-roundtrip.cpp)
target_compile_definitions(test-reex-turboquant-block-roundtrip PRIVATE REEX_TURBOQUANT)
llama_test(test-reex-turboquant-block-roundtrip)

# P1.3 acceptance: WHT kernel.  All three tests need access to the private
# header `ggml/src/ggml-cpu/reex/reex_turboquant_wht.h`, so we add the
# repository's `ggml/src/` to the include path explicitly.  The vs-oracle
# test additionally links against the test-only `reex_turboquant_oracle`
# static library.
set(REEX_TQ_GGML_SRC "${PROJECT_SOURCE_DIR}/ggml/src")

# (a) forward / inverse strict identity contraction.
llama_build(src/test-reex-turboquant-wht-roundtrip.cpp)
target_compile_definitions(test-reex-turboquant-wht-roundtrip PRIVATE REEX_TURBOQUANT)
target_include_directories(test-reex-turboquant-wht-roundtrip PRIVATE ${REEX_TQ_GGML_SRC})
llama_test(test-reex-turboquant-wht-roundtrip)

# (b) inner-product invariance vs. the oracle's dense Pi rotation.
llama_build(src/test-reex-turboquant-wht-vs-oracle.cpp)
target_compile_definitions(test-reex-turboquant-wht-vs-oracle PRIVATE REEX_TURBOQUANT)
target_include_directories(test-reex-turboquant-wht-vs-oracle PRIVATE ${REEX_TQ_GGML_SRC})
target_link_libraries     (test-reex-turboquant-wht-vs-oracle PRIVATE reex_turboquant_oracle)
llama_test(test-reex-turboquant-wht-vs-oracle)

# (c) ggml_reex_wht through ggml_graph_compute matches the scalar reference.
llama_build(src/test-reex-turboquant-backend-op-wht.cpp)
target_compile_definitions(test-reex-turboquant-backend-op-wht PRIVATE REEX_TURBOQUANT)
target_include_directories(test-reex-turboquant-backend-op-wht PRIVATE ${REEX_TQ_GGML_SRC})
llama_test(test-reex-turboquant-backend-op-wht)

# P1.4 acceptance: oracle parity for ggml type_traits paths (TQ_V2/V4 strict,
# TQ_K3 split into MSE-only strict and full Phase 1 chain non-catastrophic).
# Needs `ggml-common.h` (private) and the oracle static library.
llama_build(src/test-reex-turboquant-vs-oracle.cpp)
target_compile_definitions(test-reex-turboquant-vs-oracle PRIVATE REEX_TURBOQUANT)
target_include_directories(test-reex-turboquant-vs-oracle PRIVATE ${REEX_TQ_GGML_SRC})
target_link_libraries     (test-reex-turboquant-vs-oracle PRIVATE reex_turboquant_oracle)
llama_test(test-reex-turboquant-vs-oracle)

# P2.2 acceptance: pure-function determinism of resolve_layer_spec across
# every preset mode (0/1/2/5/7) and unknown mode fallback.  Links against
# libllama (provides reex_turboquant_layer_spec.cpp + llama_hparams symbols).
set(REEX_TQ_LLAMA_SRC "${PROJECT_SOURCE_DIR}/src")
llama_build(src/test-reex-turboquant-layer-spec.cpp)
target_compile_definitions(test-reex-turboquant-layer-spec PRIVATE REEX_TURBOQUANT)
target_sources(test-reex-turboquant-layer-spec PRIVATE
    ${REEX_TQ_LLAMA_SRC}/reex/reex_turboquant_layer_spec.cpp)
target_include_directories(test-reex-turboquant-layer-spec PRIVATE
    ${REEX_TQ_LLAMA_SRC}
    ${REEX_TQ_LLAMA_SRC}/reex
)
llama_test(test-reex-turboquant-layer-spec)

# P2.3 acceptance: 3-D KV-cache-shaped tensors of TQ_K3/TQ_V2/TQ_V4 survive
# CPY (write) + GET_ROWS (read) round trips on the CPU backend.  This
# covers the wiring in ggml_quantize_chunk + ggml_compute_forward_get_rows
# at shapes representative of llama_kv_cache.  No model is loaded.
llama_build(src/test-reex-turboquant-kv-types.cpp)
target_compile_definitions(test-reex-turboquant-kv-types PRIVATE REEX_TURBOQUANT)
llama_test(test-reex-turboquant-kv-types)

# P4 A2.1 root-cause diagnostics: A3 systematic-bias detector + A1 multi-pass
# cos_sim decay curve on TQ_K3 / TQ_V2 / TQ_V4 with Q4_0 / Q8_0 as controls.
# Diagnostic only — controls block the build, subjects are reported informationally.
llama_build(src/test-reex-turboquant-p4a21-diagnostics.cpp)
target_compile_definitions(test-reex-turboquant-p4a21-diagnostics PRIVATE REEX_TURBOQUANT)
llama_test(test-reex-turboquant-p4a21-diagnostics)

# P4 A2.5 V-β — CPU smoke test (sub-item b acceptance gate).
# Covers type_traits wiring + round-trip cos_sim + strict norm preservation +
# codebook coverage + quasi-idempotency for GGML_TYPE_TQ_V_POLAR2/V_POLAR4.
# Oracle bit-identical parity lands in sub-item e (separate test file).
llama_build(src/test-reex-turboquant-v-polar-smoke.cpp)
target_compile_definitions(test-reex-turboquant-v-polar-smoke PRIVATE REEX_TURBOQUANT)
llama_test(test-reex-turboquant-v-polar-smoke)

# P4 A2.4 InnerQ EMA — Stage-1 (algorithm) + Stage 2b (ggml-aware
# interface) unit tests.  Stage-1 covers innerq_algo::accumulate /
# compute_scale + InnerQ class lifecycle.  Stage 2b adds: init_ggml on
# CPU buft, ggml_tensor lifecycle gating, host pending-counter trigger,
# and finalize_freeze_pending round-trip via ggml_backend_tensor_get/set.
# KV cache + graph integration land in Stages 2b-b/c.
llama_build(src/test-reex-turboquant-innerq.cpp)
target_compile_definitions(test-reex-turboquant-innerq PRIVATE REEX_TURBOQUANT)
target_sources(test-reex-turboquant-innerq PRIVATE
    ${REEX_TQ_LLAMA_SRC}/reex/reex_turboquant_innerq.cpp)
target_include_directories(test-reex-turboquant-innerq PRIVATE
    ${REEX_TQ_LLAMA_SRC}
    ${REEX_TQ_LLAMA_SRC}/reex
)
llama_test(test-reex-turboquant-innerq)
