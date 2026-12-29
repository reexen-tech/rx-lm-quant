# mtmd

set(MTMD_VIDEO_HELP "enable video support in mtmd (requires ffmpeg binary in PATH)")

set(MTMD_VIDEO ON CACHE BOOL "${MTMD_VIDEO_HELP}")
# TODO: add MTMD_VIDEO_METHOD in the future to select between ffmpeg and other backends

if (MTMD_VIDEO AND NOT LLAMA_SUBPROCESS)
    message(STATUS "Disabling MTMD_VIDEO because LLAMA_SUBPROCESS is OFF")
    set(MTMD_VIDEO OFF CACHE BOOL "${MTMD_VIDEO_HELP}" FORCE)
endif()

find_package(Threads REQUIRED)

set(MTMD_CORE_SOURCES
    mtmd.cpp
    mtmd-audio.cpp
    mtmd-image.cpp
    mtmd.h
    mtmd-internal.h
    mtmd-helper.cpp
    mtmd-helper-gen.cpp
    mtmd-helper-common.h
    mtmd-helper.h
    mtmd-model.cpp
    mtmd-subcontext.cpp
    mtmd-graph.cpp
    mtmd-subcontext.h
    mtmd-impl.h
    mtmd-model.h
    mtmd-graph.h
)

if (MTMD_VIDEO)
    list(APPEND MTMD_CORE_SOURCES mtmd-helper-video-ffmpeg.cpp)
endif()

add_library(mtmd
            ${MTMD_CORE_SOURCES}
            models/models.h
            models/chatterbox-gen.cpp
            models/chatterbox-spkenc.cpp
            models/cogvlm.cpp
            models/conformer.cpp
            models/deepseek4v.cpp
            models/dots3note.cpp
            models/dotsocr.cpp
            models/exaone4_5.cpp
            models/gemma4a.cpp
            models/gemma4v.cpp
            models/gemma4ua.cpp
            models/gemma4uv.cpp
            models/glm4v.cpp
            models/granite-speech.cpp
            models/granite4-vision.cpp
            models/hunyuanvl.cpp
            models/hy-v4.cpp
            models/inkling2v.cpp
            models/internvl.cpp
            models/kimivl.cpp
            models/kimik25.cpp
            models/nemotron-v2-vl.cpp
            models/nemotron-omni.cpp
            models/nemotron-transcribe.cpp
            models/muse-glimmer.cpp
            models/muse-spark-audio.cpp
            models/vibevoice-asr.cpp
            models/llama4.cpp
            models/llava.cpp
            models/minicpmv.cpp
            models/paddleocr.cpp
            models/pixtral.cpp
            models/qwen2vl.cpp
            models/sensenova-u1.cpp
            models/minimax-m3.cpp
            models/qwen3vl.cpp
            models/magevl.cpp
            models/lfm3vl.cpp
            models/lfm3a.cpp
            models/lfm3a-gen.cpp
            models/ling3vl.cpp
            models/mimovl.cpp
            models/qwen3a.cpp
            models/fish-rt-a.cpp
            models/mimo-audio.cpp
            models/qwen3tts-spkenc.cpp
            models/qwen3tts-gen.cpp
            models/drama3-gen.cpp
            models/fish-s2-gen.cpp
            models/fish-s2-spkenc.cpp
            models/zonos3-gen.cpp
            models/yue2-gen.cpp
            models/voxcpm2-gen.cpp
            models/voxcpm2-spkenc.cpp
            models/reverb.cpp
            models/snake-vae.cpp
            models/music3-gen.cpp
            models/zonos3-spkenc.cpp
            models/pockettts-seanet.cpp
            models/pockettts-spkenc.cpp
            models/pockettts-gen.cpp
            models/moshi.cpp
            models/soprano.cpp
            models/kokoro.cpp
            models/tiny-voca.cpp
            models/step3vl.cpp
            models/siglip.cpp
            models/whisper-enc.cpp
            models/voxtral-rt.cpp
            models/deepseekocr.cpp
            models/deepseekocr2.cpp
            models/mobilenetv5.cpp
            models/youtuvl.cpp
            models/yasa2.cpp
            models/parakeet.cpp
            models/cohere-asr-v2.cpp
            )

set_target_properties(mtmd PROPERTIES
    VERSION ${LLAMA_VERSION_BASE}
    SOVERSION ${LLAMA_VERSION_MAJOR}
    MACHO_CURRENT_VERSION 0 # keep macOS linker from seeing oversized version number
    UNITY_BUILD ON
    UNITY_BUILD_BATCH_SIZE 16
)

# exclude non-model sources from unity build
set_source_files_properties(${MTMD_CORE_SOURCES}
    PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON)

target_link_libraries     (mtmd PUBLIC ggml llama)
target_link_libraries     (mtmd PRIVATE Threads::Threads vendor::hash vendor::miniaudio vendor::wuffs vendor::sheredom)
target_include_directories(mtmd PUBLIC  .)

# === REEX BEGIN: isolated modern GLM-ASR-Nano runtime and fixed-mel probe ===
if (REEX_AUDIO_ADAPTERS)
    set(REEX_AUDIO_SOURCES
        ../reex_mtmd/reex_audio_quant_plan.cpp
        ../reex_mtmd/reex_glmasr_nano_loader.cpp
        ../reex_mtmd/reex_glmasr_nano_graph.cpp
        ../reex_mtmd/reex_glmasr_nano_audio.cpp
        ../reex_mtmd/reex_glmasr_nano_prompt.cpp
        ../reex_mtmd/reex_glmasr_nano_mtmd.cpp)
    target_sources(mtmd PRIVATE ${REEX_AUDIO_SOURCES})
    set_source_files_properties(${REEX_AUDIO_SOURCES} PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON)
    target_compile_definitions(mtmd PRIVATE REEX_AUDIO_ADAPTERS)
    if (GGML_REEX_LUT)
        target_compile_definitions(mtmd PRIVATE GGML_REEX_LUT)
    endif()
    add_executable(reex-glmasr-nano-probe ../reex_mtmd/reex_glmasr_nano_probe.cpp)
    target_compile_definitions(reex-glmasr-nano-probe PRIVATE REEX_AUDIO_ADAPTERS)
    target_link_libraries(reex-glmasr-nano-probe PRIVATE mtmd)
    target_compile_features(reex-glmasr-nano-probe PRIVATE cxx_std_17)
    if (GGML_CUDA AND GGML_USE_REEX_Q64)
        find_package(CUDAToolkit REQUIRED)
        target_compile_definitions(reex-glmasr-nano-probe PRIVATE GGML_CUDA GGML_USE_REEX_Q64)
        target_link_libraries(reex-glmasr-nano-probe PRIVATE ggml-cuda CUDA::cudart)
    endif()
    add_executable(reex-glmasr-nano-loader-test ../reex_mtmd/reex_glmasr_nano_loader_test.cpp)
    target_compile_definitions(reex-glmasr-nano-loader-test PRIVATE REEX_AUDIO_ADAPTERS)
    target_link_libraries(reex-glmasr-nano-loader-test PRIVATE mtmd)
    target_compile_features(reex-glmasr-nano-loader-test PRIVATE cxx_std_17)
    add_executable(reex-audio-quant-plan-test ../reex_mtmd/reex_audio_quant_plan_test.cpp)
    target_compile_definitions(reex-audio-quant-plan-test PRIVATE REEX_AUDIO_ADAPTERS)
    target_link_libraries(reex-audio-quant-plan-test PRIVATE mtmd vendor::hash)
    target_compile_features(reex-audio-quant-plan-test PRIVATE cxx_std_17)
    add_executable(reex-audio-q64-linear-test ../reex_mtmd/reex_audio_q64_linear_test.cpp)
    target_compile_definitions(reex-audio-q64-linear-test PRIVATE REEX_AUDIO_ADAPTERS)
    target_link_libraries(reex-audio-q64-linear-test PRIVATE ggml)
    target_compile_features(reex-audio-q64-linear-test PRIVATE cxx_std_17)
    if (GGML_USE_REEX_Q64)
        target_compile_definitions(reex-audio-q64-linear-test PRIVATE GGML_USE_REEX_Q64)
    endif()
    if (GGML_REEX_BF16_SCALE)
        target_compile_definitions(reex-audio-q64-linear-test PRIVATE GGML_REEX_BF16_SCALE)
    endif()
    if (TARGET ggml-cuda AND GGML_USE_REEX_Q64)
        target_link_libraries(reex-audio-q64-linear-test PRIVATE ggml-cuda)
        target_compile_definitions(reex-audio-q64-linear-test PRIVATE GGML_CUDA)
    endif()
    add_executable(reex-glmasr-nano-audio-test ../reex_mtmd/reex_glmasr_nano_audio_test.cpp)
    target_compile_definitions(reex-glmasr-nano-audio-test PRIVATE REEX_AUDIO_ADAPTERS)
    target_link_libraries(reex-glmasr-nano-audio-test PRIVATE mtmd)
    target_compile_features(reex-glmasr-nano-audio-test PRIVATE cxx_std_17)
    add_executable(reex-glmasr-nano-prompt-test ../reex_mtmd/reex_glmasr_nano_prompt_test.cpp)
    target_compile_definitions(reex-glmasr-nano-prompt-test PRIVATE REEX_AUDIO_ADAPTERS)
    target_link_libraries(reex-glmasr-nano-prompt-test PRIVATE mtmd vendor::hash)
    target_compile_features(reex-glmasr-nano-prompt-test PRIVATE cxx_std_17)
    add_executable(reex-glmasr-nano-input-probe
        ../reex_mtmd/reex_glmasr_nano_input_probe.cpp
        ../reex_mtmd/reex_glmasr_nano_cli.cpp)
    target_compile_definitions(reex-glmasr-nano-input-probe PRIVATE REEX_AUDIO_ADAPTERS)
    target_link_libraries(reex-glmasr-nano-input-probe PRIVATE mtmd llama-common)
    target_compile_features(reex-glmasr-nano-input-probe PRIVATE cxx_std_17)
    add_executable(reex-glmasr-nano-asr-probe
        ../reex_mtmd/reex_glmasr_nano_asr_probe.cpp
        ../reex_mtmd/reex_acceptance_permit.cpp
        ../reex_mtmd/reex_glmasr_nano_cli.cpp)
    target_compile_definitions(reex-glmasr-nano-asr-probe PRIVATE REEX_AUDIO_ADAPTERS)
    target_link_libraries(reex-glmasr-nano-asr-probe PRIVATE mtmd llama-common vendor::hash)
    if (TARGET ggml-cuda AND GGML_USE_REEX_Q64)
        target_link_libraries(reex-glmasr-nano-asr-probe PRIVATE ggml-cuda CUDA::cudart)
        target_compile_definitions(reex-glmasr-nano-asr-probe PRIVATE GGML_CUDA GGML_USE_REEX_Q64)
    endif()
    target_compile_features(reex-glmasr-nano-asr-probe PRIVATE cxx_std_17)
    foreach(REEX_EVAL_OPTION IN ITEMS
            GGML_REEX_LUT GGML_REEX_LUT_SFU GGML_REEX_LUT_SFU_TANH GGML_REEX_LUT_DIV_HIGH_PRECISION
            GGML_REEX_BF16_PIPELINE GGML_REEX_GDN_STEP_BF16 GGML_REEX_BF16_FMA
            REEX_SAGE_A8W8 GGML_USE_REEX_Q64 GGML_REEX_BF16_SCALE
            GGML_REEX_LUT_NATIVE_SIN_COS GGML_REEX_LUT_NATIVE_EXP GGML_REEX_LUT_NATIVE_LOG
            GGML_REEX_LUT_NATIVE_RECIPROCAL GGML_REEX_LUT_NATIVE_RSQRT GGML_REEX_LUT_NATIVE_SQRT)
        if (${REEX_EVAL_OPTION})
            target_compile_definitions(reex-glmasr-nano-asr-probe PRIVATE REEX_EVAL_BUILD_${REEX_EVAL_OPTION}=1)
        endif()
    endforeach()
    add_executable(reex-precise-trig-test ../reex_mtmd/reex_precise_trig_test.cpp)
    target_compile_definitions(reex-precise-trig-test PRIVATE REEX_AUDIO_ADAPTERS)
    target_link_libraries(reex-precise-trig-test PRIVATE ggml)
    target_compile_features(reex-precise-trig-test PRIVATE cxx_std_17)
    add_executable(reex-softmax-f32-test ../reex_mtmd/reex_softmax_f32_test.cpp)
    target_compile_definitions(reex-softmax-f32-test PRIVATE REEX_AUDIO_ADAPTERS)
    target_link_libraries(reex-softmax-f32-test PRIVATE ggml)
    target_compile_features(reex-softmax-f32-test PRIVATE cxx_std_17)
    add_executable(reex-softmax-moe-fusion-test ../reex_mtmd/reex_softmax_moe_fusion_test.cpp)
    target_compile_definitions(reex-softmax-moe-fusion-test PRIVATE REEX_AUDIO_ADAPTERS)
    target_link_libraries(reex-softmax-moe-fusion-test PRIVATE ggml)
    target_compile_features(reex-softmax-moe-fusion-test PRIVATE cxx_std_17)
    add_executable(reex-layer-norm-f32-test ../reex_mtmd/reex_layer_norm_f32_test.cpp)
    target_compile_definitions(reex-layer-norm-f32-test PRIVATE REEX_AUDIO_ADAPTERS)
    target_link_libraries(reex-layer-norm-f32-test PRIVATE ggml)
    target_compile_features(reex-layer-norm-f32-test PRIVATE cxx_std_17)
    add_executable(reex-glmasr-lut-test ../reex_mtmd/reex_glmasr_lut_test.cpp)
    target_compile_definitions(reex-glmasr-lut-test PRIVATE REEX_AUDIO_ADAPTERS)
    target_include_directories(reex-glmasr-lut-test PRIVATE ../../ggml/src ../../ggml/src/ggml-cpu)
    target_link_libraries(reex-glmasr-lut-test PRIVATE ggml ggml-cpu)
    target_compile_features(reex-glmasr-lut-test PRIVATE cxx_std_17)
    if (TARGET ggml-cuda)
        if (REEX_SAGE_A8W8)
            add_executable(reex-glmasr-sage-test ../reex_mtmd/reex_glmasr_sage_test.cpp)
            target_compile_features(reex-glmasr-sage-test PRIVATE cxx_std_17)
            target_link_libraries(reex-glmasr-sage-test PRIVATE ggml ggml-cuda)
        endif()
        target_compile_definitions(reex-glmasr-lut-test PRIVATE GGML_CUDA)
        target_link_libraries(reex-glmasr-lut-test PRIVATE ggml-cuda CUDA::cudart)
    endif()
    foreach(REEX_LUT_TEST_OPTION IN ITEMS
            GGML_REEX_LUT GGML_REEX_LUT_SFU GGML_REEX_LUT_SFU_TANH GGML_REEX_LUT_DIV_HIGH_PRECISION
            GGML_REEX_LUT_NATIVE_SIN_COS GGML_REEX_LUT_NATIVE_EXP GGML_REEX_LUT_NATIVE_LOG
            GGML_REEX_LUT_NATIVE_RECIPROCAL GGML_REEX_LUT_NATIVE_RSQRT GGML_REEX_LUT_NATIVE_SQRT)
        if (${REEX_LUT_TEST_OPTION})
            target_compile_definitions(reex-glmasr-lut-test PRIVATE ${REEX_LUT_TEST_OPTION})
        endif()
    endforeach()
endif()
# === REEX END ===

# === REEX BEGIN: independent compatibility probe for existing audio/vision graphs ===
if (REEX_AUDIO_ADAPTER_TESTS)
    add_executable(reex-audio-adapter-regression ../reex_mtmd/reex_audio_adapter_regression.cpp)
    target_link_libraries(reex-audio-adapter-regression PRIVATE mtmd)
    target_compile_features(reex-audio-adapter-regression PRIVATE cxx_std_17)
    if (REEX_SAGE_A8W8 AND UNIX AND NOT APPLE)
        add_executable(reex-sage-runtime-gate-test
            ../../tests/reex/src/test-reex-sage-runtime-gate.cpp
            ../../src/reex/reex_sage_attention.cpp)
        target_include_directories(reex-sage-runtime-gate-test PRIVATE ../../src ../../include)
        target_compile_features(reex-sage-runtime-gate-test PRIVATE cxx_std_17)
        target_compile_options(reex-sage-runtime-gate-test PRIVATE -ffunction-sections -fdata-sections)
        target_link_options(reex-sage-runtime-gate-test PRIVATE -Wl,--gc-sections)
        target_link_libraries(reex-sage-runtime-gate-test PRIVATE ggml)
    endif()
endif()
# === REEX END ===

if (GGML_USE_REEX_Q64)
    target_compile_definitions(mtmd PRIVATE GGML_USE_REEX_Q64)
endif()
if (GGML_REEX_BF16_SCALE)
    target_compile_definitions(mtmd PRIVATE GGML_REEX_BF16_SCALE)
endif()
target_compile_features   (mtmd PRIVATE cxx_std_17)

# for M_PI, set here because a unity batch can include <cmath> before the source that needs it
target_compile_definitions(mtmd PRIVATE _USE_MATH_DEFINES)

if (MTMD_VIDEO)
    target_compile_definitions(mtmd PRIVATE MTMD_VIDEO)
endif()

if (BUILD_SHARED_LIBS)
    set_target_properties     (mtmd PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(mtmd PRIVATE LLAMA_BUILD)
    target_compile_definitions(mtmd PUBLIC  LLAMA_SHARED)

    # export all symbols so that internal components can be tested by test-mtmd-impl
    set_target_properties     (mtmd PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)
endif()

set(MTMD_PUBLIC_HEADERS
    ${CMAKE_CURRENT_SOURCE_DIR}/mtmd.h
    ${CMAKE_CURRENT_SOURCE_DIR}/mtmd-helper.h
    )

set_target_properties(mtmd
    PROPERTIES
    PUBLIC_HEADER "${MTMD_PUBLIC_HEADERS}")

set_target_properties(mtmd
    PROPERTIES
    PRIVATE_HEADER debug/mtmd-debug.h)

install(TARGETS mtmd LIBRARY PUBLIC_HEADER)

if (NOT MSVC)
    # for miniaudio.h
    target_compile_options(mtmd PRIVATE -Wno-cast-qual)
endif()

if (ANDROID)
    # miniaudio.h defines ma_android_sdk_version() without a prior prototype
    target_compile_options(mtmd PRIVATE -Wno-missing-prototypes)
endif()

# MSVC defines _M_X64 for ARM64EC, so miniaudio.h takes its x64 path.
# ARM64EC does not support AVX types.
string(TOLOWER "${CMAKE_GENERATOR_PLATFORM}" MTMD_GENERATOR_PLATFORM_LWR)
if (MSVC AND MTMD_GENERATOR_PLATFORM_LWR STREQUAL "arm64ec")
    target_compile_definitions(mtmd PRIVATE MA_NO_AVX2)
endif()

if (TARGET BUILD_INFO)
    add_dependencies(mtmd        BUILD_INFO)
    add_dependencies(mtmd-helper BUILD_INFO)
endif()

# if mtmd is linked against llama-common, we throw an error
if (TARGET mtmd)
    get_target_property(libs mtmd LINK_LIBRARIES)
    if (libs AND "llama-common" IN_LIST libs)
        message(FATAL_ERROR "mtmd is designed to be a public library.\n"
                            "It must not link against llama-common")
    endif()
endif()

# Gate CLI binaries on LLAMA_BUILD_TOOLS so that standalone library-only
# builds (LLAMA_BUILD_MTMD=ON with LLAMA_BUILD_TOOLS=OFF — e.g. Apple
# XCFramework packaging) skip the executables entirely. LLAMA_BUILD_COMMON
# defaults to ON in standalone builds, so we cannot rely on it for gating.
if (LLAMA_BUILD_TOOLS)
    add_executable(llama-llava-cli    deprecation-warning.cpp)
    add_executable(llama-gemma3-cli   deprecation-warning.cpp)
    add_executable(llama-minicpmv-cli deprecation-warning.cpp)
    add_executable(llama-qwen2vl-cli  deprecation-warning.cpp)

    set(TARGET llama-mtmd-cli)
    add_executable         (${TARGET} mtmd-cli.cpp)
    set_target_properties  (${TARGET} PROPERTIES OUTPUT_NAME llama-mtmd-cli)
    if(LLAMA_TOOLS_INSTALL)
        install(TARGETS ${TARGET} RUNTIME)
    endif()
    target_link_libraries  (${TARGET} PRIVATE llama-common mtmd Threads::Threads)
    target_compile_features(${TARGET} PRIVATE cxx_std_17)

    # === REEX BEGIN: isolated modern audio CLI template/default adapters ===
    if (REEX_AUDIO_ADAPTERS)
        target_sources(${TARGET} PRIVATE ../reex_mtmd/reex_glmasr_nano_cli.cpp)
        target_compile_definitions(${TARGET} PRIVATE REEX_AUDIO_ADAPTERS)
    endif()
    # === REEX END ===

    # mtmd-debug tool
    add_executable(llama-mtmd-debug debug/mtmd-debug.cpp)
    set_target_properties(llama-mtmd-debug PROPERTIES OUTPUT_NAME llama-mtmd-debug)
    target_link_libraries(llama-mtmd-debug PRIVATE llama-common mtmd Threads::Threads)
    target_compile_features(llama-mtmd-debug PRIVATE cxx_std_17)
endif()
