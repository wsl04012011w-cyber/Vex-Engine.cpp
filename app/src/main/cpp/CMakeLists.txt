cmake_minimum_required(VERSION 3.22.1)

project(a36_test_runner VERSION 1.0.0 LANGUAGES C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Link llama.cpp engine statically into the test runner JNI library so all ggml/CPU symbols
# resolve in a single self-contained shared library without runtime dlopen fragility.
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_COMMON OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(LLAMA_OPENSSL OFF CACHE BOOL "" FORCE)
set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
set(GGML_VULKAN OFF CACHE BOOL "" FORCE)
set(GGML_OPENCL OFF CACHE BOOL "" FORCE)
set(GGML_CPU_KLEIDIAI ON CACHE BOOL "" FORCE) # ARM KleidiAI Q8_0/Q4 GEMV kernels with runtime CPU dispatch
set(GGML_CPU_REPACK ON CACHE BOOL "" FORCE)

if (DEFINED ANDROID_ABI)
    if (ANDROID_ABI STREQUAL "arm64-v8a")
        set(GGML_SYSTEM_ARCH "ARM" CACHE STRING "" FORCE)
        set(GGML_CPU_ARM_ARCH "armv8.2-a+fp16+dotprod" CACHE STRING "" FORCE)
        # Keep the engine optimized for decode throughput while allowing the linker to
        # discard unused llama.cpp code from the final JNI shared object.
        set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -O3 -mtune=cortex-a78 -ffunction-sections -fdata-sections")
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -mtune=cortex-a78 -ffunction-sections -fdata-sections")
        add_link_options("-Wl,--gc-sections" "-Wl,--icf=safe")
    elseif (ANDROID_ABI STREQUAL "x86_64")
        set(GGML_SYSTEM_ARCH "x86" CACHE STRING "" FORCE)
    endif()
endif()

get_filename_component(LLAMA_CPP_DIR "${CMAKE_CURRENT_LIST_DIR}/../../../../llama.cpp" ABSOLUTE)
if (NOT EXISTS "${LLAMA_CPP_DIR}/CMakeLists.txt")
    message(FATAL_ERROR "llama.cpp engine directory not found at: ${LLAMA_CPP_DIR}")
endif()

add_subdirectory("${LLAMA_CPP_DIR}" llama_cpp_engine_build EXCLUDE_FROM_ALL)

add_library(a36_test_runner SHARED
    a36_test_runner_jni.cpp
)

target_include_directories(a36_test_runner PRIVATE
    "${LLAMA_CPP_DIR}/include"
    "${LLAMA_CPP_DIR}/ggml/include"
    "${LLAMA_CPP_DIR}/ggml/src"
)

target_link_libraries(a36_test_runner PRIVATE
    llama
    ggml
    android
    log
)
