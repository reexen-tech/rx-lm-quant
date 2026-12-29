# dependencies

find_package(Threads REQUIRED)

# third-party

# ...

# flags

llama_add_compile_flags()

# tools

if (EMSCRIPTEN)
else()
    add_subdirectory(batched-bench)
    add_subdirectory(gguf-split)
    add_subdirectory(imatrix)
    add_subdirectory(llama-bench)
    add_subdirectory(completion)
    add_subdirectory(perplexity)
    add_subdirectory(quantize)
    if (LLAMA_BUILD_SERVER)
        # the chat app lives in ui/apps/chat, outside tools/
        add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../ui/apps/chat ${CMAKE_BINARY_DIR}/ui/apps/chat)
        add_subdirectory(cli)
        add_subdirectory(server)
    endif()
    add_subdirectory(tokenize)
    add_subdirectory(tts)
    add_subdirectory(mtmd)
    # === REEX BEGIN: optional vision perplexity evaluation tool ===
    if (REEX_VISION_PERPLEXITY)
        add_subdirectory(reex-vision-perplexity)
    endif()
    # === REEX END: optional vision perplexity evaluation tool ===
    # === REEX BEGIN: optional raw text logits evaluation tool ===
    if (REEX_TEXT_LOGITS)
        add_subdirectory(reex-text-logits)
    endif()
    # === REEX END: optional raw text logits evaluation tool ===
    if (GGML_RPC)
        add_subdirectory(rpc)
    endif()
    if (LLAMA_CONNECT)
        add_subdirectory(connect)
    endif()
    if (NOT GGML_BACKEND_DL AND GGML_CPU)
        # these tools use backends directly (no dynamic loading) and depend on CPU backend symbols
        add_subdirectory(cvector-generator)
        add_subdirectory(export-lora)
    endif()
    add_subdirectory(fit-params)
    if (GGML_METAL)
        add_subdirectory(tuning)
    endif()
    add_subdirectory(results)

    # === REEX BEGIN: internal research and conversion tools ===
    if (REEX_HW_CONVERT)
        add_subdirectory(reex-hw-convert)
    endif()
    if (REEX_GEMM_DATAGEN)
        add_subdirectory(reex-gemm-datagen)
    endif()
    if (REEX_TURBOQUANT)
        add_subdirectory(reex)
    endif()
    # === REEX END: internal research and conversion tools ===
endif()
