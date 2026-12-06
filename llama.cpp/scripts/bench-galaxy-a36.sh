#!/usr/bin/env bash
# Reproducible on-device CPU benchmark harness for the Galaxy A36 5G.
# Runs only benchmark configurations supported by the built llama-bench binary.
#
# Usage:
#   ./scripts/bench-galaxy-a36.sh [path/to/model.gguf] [build-dir]
#
# The imported engine does not implement LLAMA_CPU_REPACK_FORCE. To compare
# repacking, build separate GGML_CPU_REPACK=ON and OFF binaries.

set -euo pipefail

MODEL_LOCAL="${1:-}"
BUILD_DIR="${2:-build-android-arm64-a36-release}"
REMOTE_DIR="/data/local/tmp/llama-a36"
N_PROMPT=256
N_GEN=128
REPS=3

command -v adb >/dev/null 2>&1 || {
    echo "ERROR: adb not found in PATH" >&2
    exit 1
}

echo "=== Detecting connected Android device ==="
adb wait-for-device
DEVICE_MODEL="$(adb shell getprop ro.product.model | tr -d '\r')"
DEVICE_ABI="$(adb shell getprop ro.product.cpu.abi | tr -d '\r')"
DEVICE_SOC="$(adb shell getprop ro.soc.model | tr -d '\r')"
ANDROID_SDK="$(adb shell getprop ro.build.version.sdk | tr -d '\r')"

echo "Device Model : ${DEVICE_MODEL}"
echo "Primary ABI  : ${DEVICE_ABI}"
echo "SoC Model    : ${DEVICE_SOC}"
echo "Android API  : ${ANDROID_SDK}"

if [[ "${DEVICE_ABI}" != "arm64-v8a" ]]; then
    echo "ERROR: expected an arm64-v8a Android device, got '${DEVICE_ABI}'." >&2
    exit 1
fi

echo ""
echo "=== Pre-benchmark RAM & Thermal Snapshot ==="
adb shell "grep -E 'MemTotal|MemFree|MemAvailable|SwapTotal' /proc/meminfo"
adb shell "for f in /sys/class/thermal/thermal_zone*/temp; do printf '%s: ' \"\$f\"; cat \"\$f\" 2>/dev/null || true; done | head -n 10"
adb shell "for cpu in 0 1 2 3 4 5 6 7; do printf 'cpu%s max_freq=%s cur_freq=%s\\n' \"\$cpu\" \"\$(cat /sys/devices/system/cpu/cpu\$cpu/cpufreq/cpuinfo_max_freq 2>/dev/null)\" \"\$(cat /sys/devices/system/cpu/cpu\$cpu/cpufreq/scaling_cur_freq 2>/dev/null)\"; done"

adb shell "mkdir -p '${REMOTE_DIR}'"

push_shared_libs() {
    local build_bin="$1"
    local so
    shopt -s nullglob
    for so in "${build_bin}"/*.so "${BUILD_DIR}"/lib/*.so; do
        [[ -f "${so}" ]] && adb push "${so}" "${REMOTE_DIR}/" >/dev/null
    done
    shopt -u nullglob
}

if [[ -f "${BUILD_DIR}/bin/test-arm64-a36-kernels" ]]; then
    echo ""
    echo "=== Pushing & Running ARM64 Kernel Verification Binary ==="
    adb push "${BUILD_DIR}/bin/test-arm64-a36-kernels" "${REMOTE_DIR}/"
    push_shared_libs "${BUILD_DIR}/bin"
    adb shell "chmod +x '${REMOTE_DIR}/test-arm64-a36-kernels' && LD_LIBRARY_PATH='${REMOTE_DIR}' '${REMOTE_DIR}/test-arm64-a36-kernels'"
else
    echo "NOTICE: kernel verification binary not found; skipping on-device kernel checks."
fi

if [[ -z "${MODEL_LOCAL}" ]]; then
    echo ""
    echo "No GGUF model passed; kernel checks complete."
    echo "For inference benchmarks, pass a GGUF model path:"
    echo "  $0 /path/to/model.gguf ${BUILD_DIR}"
    exit 0
fi

if [[ ! -f "${MODEL_LOCAL}" ]]; then
    echo "ERROR: model file not found: ${MODEL_LOCAL}" >&2
    exit 1
fi
if [[ ! -f "${BUILD_DIR}/bin/llama-bench" ]]; then
    echo "ERROR: ${BUILD_DIR}/bin/llama-bench not found. Build llama-bench with the NDK first." >&2
    exit 1
fi

REMOTE_MODEL="${REMOTE_DIR}/$(basename "${MODEL_LOCAL}")"
echo ""
echo "=== Pushing llama-bench and model to ${REMOTE_DIR} ==="
adb push "${BUILD_DIR}/bin/llama-bench" "${REMOTE_DIR}/"
push_shared_libs "${BUILD_DIR}/bin"
adb push "${MODEL_LOCAL}" "${REMOTE_MODEL}"
adb shell "chmod +x '${REMOTE_DIR}/llama-bench'"

run_bench() {
    local label="$1"
    shift
    echo ""
    echo ">>> [${label}] <<<"
    adb shell "LD_LIBRARY_PATH='${REMOTE_DIR}' '${REMOTE_DIR}/llama-bench' -m '${REMOTE_MODEL}' -p ${N_PROMPT} -n ${N_GEN} -r ${REPS} -fa 1 $*"
}

# Thread-count comparison.
run_bench "4 threads (b=512, ub=512)" -t 4 -b 512 -ub 512 -ctk f16 -ctv f16
run_bench "8 threads (b=512, ub=512)" -t 8 -b 512 -ub 512 -ctk f16 -ctv f16

# Micro-batch comparison with thread count fixed.
run_bench "4 threads (b=256, ub=256)" -t 4 -b 256 -ub 256 -ctk f16 -ctv f16
run_bench "4 threads (b=512, ub=512)" -t 4 -b 512 -ub 512 -ctk f16 -ctv f16

# KV cache quantization comparison.
run_bench "4 threads, q8_0 KV cache" -t 4 -b 512 -ub 512 -ctk q8_0 -ctv q8_0

echo ""
echo "=== Post-benchmark RAM & Thermal Snapshot ==="
adb shell "grep -E 'MemFree|MemAvailable' /proc/meminfo"
adb shell "for f in /sys/class/thermal/thermal_zone*/temp; do printf '%s: ' \"\$f\"; cat \"\$f\" 2>/dev/null || true; done | head -n 10"
