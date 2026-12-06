#!/usr/bin/env bash
# Reproducible on-device CPU benchmark harness for Samsung Galaxy A36 5G (SM-A366E)
# SoC: Qualcomm Snapdragon 6 Gen 3 (4x Cortex-A78 P-cores + 4x Cortex-A55 E-cores)
# Physical RAM: 6 GB (~2.8 GB typical available under One UI)
#
# Usage:
#   ./scripts/bench-galaxy-a36.sh [path/to/local/model.gguf] [build-dir]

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

echo ""
echo "=== Pre-benchmark RAM & Thermal Snapshot ==="
adb shell "grep -E 'MemTotal|MemFree|MemAvailable|SwapTotal' /proc/meminfo"
adb shell "for f in /sys/class/thermal/thermal_zone*/temp; do printf '%s: ' \"\$f\"; cat \"\$f\" 2>/dev/null || true; done | head -n 10"
adb shell "for cpu in 0 1 2 3 4 5 6 7; do printf 'cpu%s max_freq=%s cur_freq=%s\n' \"\$cpu\" \"\$(cat /sys/devices/system/cpu/cpu\${cpu}/cpufreq/cpuinfo_max_freq 2>/dev/null)\" \"\$(cat /sys/devices/system/cpu/cpu\${cpu}/cpufreq/scaling_cur_freq 2>/dev/null)\"; done"

adb shell "mkdir -p ${REMOTE_DIR}"

if [[ -f "${BUILD_DIR}/bin/test-arm64-a36-kernels" ]]; then
    echo ""
    echo "=== Pushing & Running ARM64 Kernel Verification Binary ==="
    adb push "${BUILD_DIR}/bin/test-arm64-a36-kernels" "${REMOTE_DIR}/"
    for so in "${BUILD_DIR}"/bin/*.so "${BUILD_DIR}"/lib/*.so; do
        [[ -f "${so}" ]] && adb push "${so}" "${REMOTE_DIR}/" >/dev/null
    done
    adb shell "chmod +x ${REMOTE_DIR}/test-arm64-a36-kernels && LD_LIBRARY_PATH=${REMOTE_DIR} ${REMOTE_DIR}/test-arm64-a36-kernels"
fi

if [[ -z "${MODEL_LOCAL}" ]]; then
    echo ""
    echo "No GGUF model passed; kernel checks complete."
    echo "To run inference tok/s benchmarks, pass a GGUF file path:"
    echo "  $0 /path/to/q4_k_m_model.gguf ${BUILD_DIR}"
    exit 0
fi

if [[ ! -f "${BUILD_DIR}/bin/llama-bench" ]]; then
    echo "ERROR: ${BUILD_DIR}/bin/llama-bench not found. Build full tree with NDK first." >&2
    exit 1
fi

REMOTE_MODEL="${REMOTE_DIR}/$(basename "${MODEL_LOCAL}")"
echo ""
echo "=== Pushing llama-bench and model to ${REMOTE_DIR} ==="
adb push "${BUILD_DIR}/bin/llama-bench" "${REMOTE_DIR}/"
for so in "${BUILD_DIR}"/bin/*.so "${BUILD_DIR}"/lib/*.so; do
    [[ -f "${so}" ]] && adb push "${so}" "${REMOTE_DIR}/" >/dev/null
done
adb push "${MODEL_LOCAL}" "${REMOTE_MODEL}"
adb shell "chmod +x ${REMOTE_DIR}/llama-bench"

run_bench() {
    local label="$1"
    shift
    echo ""
    echo ">>> [${label}] <<<"
    adb shell "LD_LIBRARY_PATH=${REMOTE_DIR} ${REMOTE_DIR}/llama-bench -m ${REMOTE_MODEL} -p ${N_PROMPT} -n ${N_GEN} -r ${REPS} -fa 1 $*"
}

# 1. Decode on 4x Cortex-A78 P-cores (-t 4) vs all 8 cores (-t 8)
run_bench "CPU Zero-Copy mmap (4 P-cores, ub=512)" "LLAMA_CPU_REPACK_FORCE=0 -t 4 -b 512 -ub 512 -ctk f16 -ctv f16"
run_bench "CPU Zero-Copy mmap (8 all-cores, ub=512)" "LLAMA_CPU_REPACK_FORCE=0 -t 8 -b 512 -ub 512 -ctk f16 -ctv f16"

# 2. Micro-batch sweep (ub=256 vs ub=512)
run_bench "Prefill Sweep (4 threads, b=256 ub=256)" "-t 4 -b 256 -ub 256 -ctk f16 -ctv f16"
run_bench "Prefill Sweep (8 threads, b=512 ub=512)" "-t 8 -b 512 -ub 512 -ctk f16 -ctv f16"

# 3. Repack vs Zero-Copy mmap comparison + KV Cache q8_0 RAM saving
run_bench "CPU Repack Forced (4 threads, b=512 ub=512)" "LLAMA_CPU_REPACK_FORCE=1 -t 4 -b 512 -ub 512 -ctk f16 -ctv f16"
run_bench "KV Cache Quantized q8_0 (4 threads, ub=512)" "-t 4 -b 512 -ub 512 -ctk q8_0 -ctv q8_0"

echo ""
echo "=== Post-benchmark RAM & Thermal Snapshot ==="
adb shell "grep -E 'MemFree|MemAvailable' /proc/meminfo"
adb shell "for f in /sys/class/thermal/thermal_zone*/temp; do printf '%s: ' \"\$f\"; cat \"\$f\" 2>/dev/null || true; done | head -n 10"
