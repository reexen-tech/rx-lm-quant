llama_add_compile_flags()

#
# libraries
#

# llama

file(GLOB LLAMA_MODELS_SOURCES "models/*.cpp")

set(LLAMA_CORE_SOURCES
    llama.cpp
    llama-adapter.cpp
    llama-arch.cpp
    llama-batch.cpp
    llama-chat.cpp
    llama-context.cpp
    llama-cparams.cpp
    llama-grammar.cpp
    llama-graph.cpp
    llama-hparams.cpp
    llama-impl.cpp
    llama-io.cpp
    llama-kv-cache.cpp
    llama-kv-cache-iswa.cpp
    llama-kv-cache-dsa.cpp
    llama-kv-cache-dsa-iswa.cpp
    llama-kv-cache-msa.cpp
    llama-kv-cache-dsv4.cpp
    llama-memory.cpp
    llama-moe-cache.cpp
    llama-memory-hybrid.cpp
    llama-memory-hybrid-iswa.cpp
    llama-memory-hybrid-idx.cpp
    llama-memory-recurrent.cpp
    llama-mmap.cpp
    llama-model-loader.cpp
    llama-model-saver.cpp
    llama-model.cpp
    llama-quant.cpp
    llama-sampler.cpp
    llama-vocab.cpp
    llama-vocab-regex.cpp
    unicode-data.cpp
    unicode.cpp
)

add_library(llama
            ../include/llama.h
            ${LLAMA_CORE_SOURCES}
            unicode.h
            ${LLAMA_MODELS_SOURCES}
            )

set_target_properties(llama PROPERTIES
    VERSION ${LLAMA_VERSION_BASE}
    SOVERSION ${LLAMA_VERSION_MAJOR}
    MACHO_CURRENT_VERSION 0 # keep macOS linker from seeing oversized version number
    UNITY_BUILD ON
    UNITY_BUILD_BATCH_SIZE 16
)

# exclude non-model sources from unity build
set_source_files_properties(${LLAMA_CORE_SOURCES} ../include/llama.h unicode.h
    PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON)

configure_file(llama-version.h.in ${CMAKE_CURRENT_BINARY_DIR}/llama-version.h @ONLY)

target_include_directories(llama PRIVATE . ${CMAKE_CURRENT_BINARY_DIR})
target_include_directories(llama PUBLIC ../include)
target_compile_features   (llama PRIVATE cxx_std_17) # don't bump

find_package(Threads REQUIRED)
target_link_libraries(llama PUBLIC ggml PRIVATE Threads::Threads)

if (BUILD_SHARED_LIBS)
    set_target_properties(llama PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(llama PRIVATE LLAMA_BUILD)
    target_compile_definitions(llama PUBLIC  LLAMA_SHARED)
endif()

if (GGML_REEX_LUT)
    target_compile_definitions(llama PRIVATE GGML_REEX_LUT)
endif()
if (GGML_USE_REEX_Q64)
    target_compile_definitions(llama PRIVATE GGML_USE_REEX_Q64)
    # === REEX BEGIN: load GLM-ASR Q64 rotations even in text-only builds ===
    target_sources(llama PRIVATE reex/llama-reex-glmasr-spin.h reex/llama-reex-glmasr-spin.cpp)
    # === REEX END ===
endif()
# === REEX BEGIN: shared GLM-ASR metadata keys and rejection of unsupported weights ===
target_sources(llama PRIVATE reex/llama-reex-glmasr-guard.h)
# === REEX END ===
# === REEX BEGIN: GLM-ASR file metadata for the offline quantizer ===
target_sources(llama PRIVATE reex/llama-reex-glmasr-quant.cpp)
target_link_libraries(llama PRIVATE vendor::hash)
if (GGML_REEX_BF16_SCALE)
    set_property(SOURCE reex/llama-reex-glmasr-quant.cpp APPEND PROPERTY COMPILE_DEFINITIONS GGML_REEX_BF16_SCALE)
endif()
# === REEX END ===
# === REEX BEGIN: verify loaded text storage for modern audio pairs ===
if (REEX_AUDIO_ADAPTERS)
    target_compile_definitions(llama PRIVATE REEX_AUDIO_ADAPTERS)
    target_sources(llama PRIVATE reex/llama-reex-audio-model.h reex/llama-reex-audio-model.cpp)
endif()
# === REEX END ===
# === REEX BEGIN: reuse the BF16 pipeline for LLAMA graph boundaries and metadata ===
if (GGML_REEX_BF16_PIPELINE)
    target_compile_definitions(llama PRIVATE GGML_REEX_BF16_PIPELINE)
    target_sources(llama PRIVATE
        reex/reex_bf16_pipeline.h
        reex/reex_bf16_pipeline.cpp)
endif()
# === REEX END ===
if (GGML_REEX_GDN_STEP_BF16)
    target_compile_definitions(llama PRIVATE GGML_REEX_GDN_STEP_BF16)
endif()
if (GGML_REEX_LINEAR_ATTN_FIXED_SIM)
    target_compile_definitions(llama PRIVATE GGML_REEX_LINEAR_ATTN_FIXED_SIM)
endif()
if (REEX_SAGE_A8W8)
    # === REEX_SAGE BEGIN ===
    target_sources(llama PRIVATE
        reex/reex_sage_attention.h
        reex/reex_sage_attention.cpp
    )
    # === REEX_SAGE END ===
endif()

if (REEX_TURBOQUANT)
    # === REEX_TURBOQUANT BEGIN ===
    target_compile_definitions(llama PRIVATE REEX_TURBOQUANT)
    # All llama-side TurboQuant adapters live in src/reex/.  Listed explicitly
    # rather than via glob so that adding/removing a file produces a visible
    # diff in CMakeLists (matches upstream conventions).
    target_sources(llama PRIVATE
        reex/reex_turboquant_layer_spec.h
        reex/reex_turboquant_layer_spec.cpp
        reex/reex_turboquant_innerq.h
        reex/reex_turboquant_innerq.cpp
    )
    target_include_directories(llama PRIVATE reex)
    # === REEX_TURBOQUANT END ===
endif()
