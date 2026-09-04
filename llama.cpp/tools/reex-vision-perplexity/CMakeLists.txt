set(TARGET llama-vision-perplexity)

add_executable(${TARGET} vision-perplexity.cpp)
target_link_libraries(${TARGET} PRIVATE llama-common mtmd Threads::Threads)
target_compile_features(${TARGET} PRIVATE cxx_std_17)

if(LLAMA_TOOLS_INSTALL)
    install(TARGETS ${TARGET} RUNTIME)
endif()
