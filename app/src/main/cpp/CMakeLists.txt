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

# CI builds the same test runner with separate Q8_0 DotProd unroll factors.
# Local builds default to the current 4x candidate.
set(_q8_unroll "$ENV{VEX_Q8_UNROLL}")
if ("${_q8_unroll}" STREQUAL "")
    set(_q8_unroll "4")
endif()
if (NOT "${_q8_unroll}" STREQUAL "2" AND
    NOT "${_q8_unroll}" STREQUAL "4" AND
    NOT "${_q8_unroll}" STREQUAL "8")
    message(FATAL_ERROR "VEX_Q8_UNROLL must be 2, 4, or 8")
endif()
set(GGML_ARM_Q8_0_DOTPROD_UNROLL "${_q8_unroll}" CACHE STRING "" FORCE)
set(_q8_experiment "$ENV{VEX_Q8_EXPERIMENT}")
if ("${_q8_experiment}" STREQUAL "")
    set(_q8_experiment "OFF")
endif()
if (NOT "${_q8_experiment}" STREQUAL "ON" AND
    NOT "${_q8_experiment}" STREQUAL "OFF")
    message(FATAL_ERROR "VEX_Q8_EXPERIMENT must be ON or OFF")
endif()
set(GGML_ARM_Q8_0_DOTPROD_EXPERIMENT "${_q8_experiment}" CACHE BOOL "" FORCE)

# Runtime benchmark variants for ggml worker busy-poll duration.
# 0 disables active polling; higher values trade wake latency for CPU residency.
set(_threadpool_poll "$ENV{VEX_GGML_POLL}")
if ("${_threadpool_poll}" STREQUAL "")
    set(_threadpool_poll "50")
endif()
if (NOT "${_threadpool_poll}" STREQUAL "0" AND
    NOT "${_threadpool_poll}" STREQUAL "1" AND
    NOT "${_threadpool_poll}" STREQUAL "4" AND
    NOT "${_threadpool_poll}" STREQUAL "50")
    message(FATAL_ERROR "VEX_GGML_POLL must be 0, 1, 4, or 50")
endif()

# The experiment must execute the generic ARM Q8_0 DotProd kernel, not a packed
# weight backend that can intercept MUL_MAT before ggml_vec_dot_q8_0_q8_0.
# Keep both optimized extra-buffer backends enabled in the KleidiAI control build.
if (_q8_experiment STREQUAL "ON")
    set(GGML_CPU_KLEIDIAI OFF CACHE BOOL "" FORCE)
    set(GGML_CPU_REPACK OFF CACHE BOOL "" FORCE)
    message(STATUS "Vex Q8_0 experiment: disabling CPU_KLEIDIAI and CPU_REPACK to isolate ARM DotProd")
else()
    message(STATUS "Vex Q8_0 control: CPU_KLEIDIAI and CPU_REPACK enabled")
endif()
message(STATUS "Vex Engine Q8_0 DotProd unroll variant: ${GGML_ARM_Q8_0_DOTPROD_UNROLL}")
message(STATUS "Vex Engine Q8_0 NEON experiment override: ${GGML_ARM_Q8_0_DOTPROD_EXPERIMENT}")
message(STATUS "Vex Engine CPU extra backends: KleidiAI=${GGML_CPU_KLEIDIAI}; Repack=${GGML_CPU_REPACK}")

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
target_compile_definitions(a36_test_runner PRIVATE
    GGML_ARM_Q8_0_DOTPROD_UNROLL=${GGML_ARM_Q8_0_DOTPROD_UNROLL}
    VEX_GGML_POLL=${_threadpool_poll})
if (GGML_ARM_Q8_0_DOTPROD_EXPERIMENT)
    target_compile_definitions(a36_test_runner PRIVATE GGML_ARM_Q8_0_DOTPROD_EXPERIMENT=1)
else()
    target_compile_definitions(a36_test_runner PRIVATE GGML_ARM_Q8_0_DOTPROD_EXPERIMENT=0)
endif()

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
