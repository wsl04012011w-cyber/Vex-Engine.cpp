# Self-contained Galaxy A36 / ARM64 CPU kernel & runtime verification suite.
# Links directly against ggml and llama so it builds both in minimal trees
# (without vendor/common) and full upstream checkouts.

add_executable(test-arm64-a36-kernels test-arm64-a36-kernels.cpp)

target_compile_features(test-arm64-a36-kernels PRIVATE cxx_std_17)

target_include_directories(test-arm64-a36-kernels PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../ggml/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../ggml/src
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
)

target_link_libraries(test-arm64-a36-kernels PRIVATE llama ggml)

add_test(NAME test-arm64-a36-kernels COMMAND test-arm64-a36-kernels)
