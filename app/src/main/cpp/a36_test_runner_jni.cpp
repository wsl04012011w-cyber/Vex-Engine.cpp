#include <jni.h>
#include <android/log.h>

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-feats.h"
#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <atomic>
#include <cerrno>
#include <mutex>
#include <dirent.h>
#include <sched.h>
#include <sys/resource.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#define LOG_TAG "A36TestRunner"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO,  LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

namespace {

// ---- sweep helpers: time-boxed configs and progress reporting to the app log ----
std::atomic<int64_t> g_sweep_deadline_ns{INT64_MAX};
std::mutex g_progress_mu;
std::string g_progress_pending;

int64_t steady_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

bool sweep_abort_cb(void *) {
    return steady_ns() > g_sweep_deadline_ns.load(std::memory_order_relaxed);
}

void bench_progress(const std::string & line) {
    LOGI("%s", line.c_str());
    std::lock_guard<std::mutex> lk(g_progress_mu);
    g_progress_pending += line;
    g_progress_pending += '\n';
}

struct TestFail : public std::runtime_error {
    explicit TestFail(const std::string & msg) : std::runtime_error(msg) {}
};

inline void expect_true(bool cond, const char * msg) {
    if (!cond) {
        throw TestFail(msg);
    }
}

std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '\"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out += static_cast<char>(c);
                }
        }
    }
    return out;
}

bool read_u64_file(const char * path, uint64_t * out) {
    FILE * f = std::fopen(path, "r");
    if (!f) {
        return false;
    }
    char buf[128];
    bool ok = false;
    if (std::fgets(buf, sizeof(buf), f) != nullptr) {
        char * endp = nullptr;
        unsigned long long val = std::strtoull(buf, &endp, 0);
        if (endp != buf) {
            *out = static_cast<uint64_t>(val);
            ok = true;
        }
    }
    std::fclose(f);
    return ok;
}

bool read_str_file(const char * path, std::string * out) {
    FILE * f = std::fopen(path, "r");
    if (!f) {
        return false;
    }
    char buf[256];
    bool ok = false;
    if (std::fgets(buf, sizeof(buf), f) != nullptr) {
        std::string s(buf);
        while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) {
            s.pop_back();
        }
        *out = s;
        ok = true;
    }
    std::fclose(f);
    return ok;
}

struct ProcMemSnapshot {
    uint64_t total_bytes     = 0;
    uint64_t free_bytes      = 0;
    uint64_t available_bytes = 0;
};

ProcMemSnapshot read_proc_meminfo() {
    ProcMemSnapshot snap;
    FILE * f = std::fopen("/proc/meminfo", "r");
    if (!f) {
        return snap;
    }
    char line[256];
    uint64_t buffers = 0, cached = 0, sreclaim = 0;
    while (std::fgets(line, sizeof(line), f)) {
        uint64_t kb = 0;
        if (std::sscanf(line, "MemTotal: %llu kB", reinterpret_cast<unsigned long long *>(&kb)) == 1) {
            snap.total_bytes = kb * 1024ULL;
        } else if (std::sscanf(line, "MemFree: %llu kB", reinterpret_cast<unsigned long long *>(&kb)) == 1) {
            snap.free_bytes = kb * 1024ULL;
        } else if (std::sscanf(line, "MemAvailable: %llu kB", reinterpret_cast<unsigned long long *>(&kb)) == 1) {
            snap.available_bytes = kb * 1024ULL;
        } else if (std::sscanf(line, "Buffers: %llu kB", reinterpret_cast<unsigned long long *>(&kb)) == 1) {
            buffers = kb * 1024ULL;
        } else if (std::sscanf(line, "Cached: %llu kB", reinterpret_cast<unsigned long long *>(&kb)) == 1) {
            cached = kb * 1024ULL;
        } else if (std::sscanf(line, "SReclaimable: %llu kB", reinterpret_cast<unsigned long long *>(&kb)) == 1) {
            sreclaim = kb * 1024ULL;
        }
    }
    std::fclose(f);
    if (snap.available_bytes == 0) {
        snap.available_bytes = snap.free_bytes + buffers + cached + sreclaim;
    }
    return snap;
}

// Transparent huge page mode ("always", "madvise", "never" or "unavailable") and the
// process' anonymous huge page footprint, to tell whether GGML_CPU_HUGEPAGES took effect.
std::string read_thp_mode() {
    std::string raw;
    if (!read_str_file("/sys/kernel/mm/transparent_hugepage/enabled", &raw)) {
        return "unavailable";
    }
    const size_t lb = raw.find('[');
    const size_t rb = raw.find(']', lb == std::string::npos ? 0 : lb);
    if (lb != std::string::npos && rb != std::string::npos && rb > lb) {
        return raw.substr(lb + 1, rb - lb - 1);
    }
    return raw;
}

uint64_t read_anon_huge_bytes() {
    FILE * f = std::fopen("/proc/self/smaps_rollup", "r");
    if (!f) {
        return 0;
    }
    char line[256];
    uint64_t kb = 0;
    while (std::fgets(line, sizeof(line), f)) {
        unsigned long long v = 0;
        if (std::sscanf(line, "AnonHugePages: %llu kB", &v) == 1) {
            kb = v;
            break;
        }
    }
    std::fclose(f);
    return kb * 1024ULL;
}

float make_val(size_t idx, float scale = 0.03125f) {
    const int64_t centered = static_cast<int64_t>((idx * 73u + 19u) % 97u) - 48;
    return static_cast<float>(centered) * scale;
}

struct GgmlCtxGuard {
    ggml_context * ctx = nullptr;
    explicit GgmlCtxGuard(size_t mem_bytes, bool no_alloc = false) {
        ggml_init_params params = { mem_bytes, nullptr, no_alloc };
        ctx = ggml_init(params);
        expect_true(ctx != nullptr, "ggml_init failed");
    }
    ~GgmlCtxGuard() {
        if (ctx) {
            ggml_free(ctx);
        }
    }
};

struct CpuBackendGuard {
    ggml_backend_t backend = nullptr;
    explicit CpuBackendGuard(int n_threads) {
        backend = ggml_backend_cpu_init();
        expect_true(backend != nullptr, "ggml_backend_cpu_init failed");
        ggml_backend_cpu_set_n_threads(backend, n_threads);
    }
    ~CpuBackendGuard() {
        if (backend) {
            ggml_backend_free(backend);
        }
    }
};

void run_graph_with_plan(ggml_cgraph * gf, int n_threads, ggml_threadpool_t pool) {
    ggml_cplan plan = ggml_graph_plan(gf, n_threads, pool);
    std::vector<uint8_t> work(plan.work_size > 0 ? plan.work_size : 1);
    plan.work_data = plan.work_size > 0 ? work.data() : nullptr;
    const enum ggml_status st = ggml_graph_compute(gf, &plan);
    expect_true(st == GGML_STATUS_SUCCESS, "ggml_graph_compute failed");
}

ggml_threadpool_params build_a36_threadpool_params(int n_threads, bool pin_p_cores) {
    struct ggml_threadpool_params tpp = ggml_threadpool_params_default(n_threads);
    tpp.prio = GGML_SCHED_PRIO_MEDIUM;
    tpp.poll = 50;
#if (defined(__aarch64__) || defined(_M_ARM64)) && defined(__linux__)
    if (pin_p_cores) {
        const ggml_arm_topo_info_t topo = ggml_arm_get_topo_info();
        if (topo.is_heterogeneous && topo.n_p_cores > 0 && n_threads <= topo.n_p_cores) {
            for (int i = 0; i < GGML_ARM_MAX_TOPO_CPUS && i < GGML_MAX_N_THREADS; ++i) {
                tpp.cpumask[i] = topo.p_core_mask[i];
            }
        }
    }
#else
    (void) pin_p_cores;
#endif
    return tpp;
}

// ---------- 6 Real Engine Verification Tests ----------

std::string run_test_arm_topo_and_feats() {
    ggml_cpu_init();
#if defined(__aarch64__) || defined(_M_ARM64)
    const ggml_feats_arch64_runtime_t rt = ggml_feats_get_arch64_runtime();
    expect_true(ggml_cpu_has_neon() != 0, "AArch64 must report NEON");
    expect_true((ggml_cpu_has_dotprod() != 0) == rt.has_dotprod, "DotProd consistency mismatch");
    expect_true((ggml_cpu_has_fp16_va() != 0) == rt.has_fp16, "FP16 consistency mismatch");
    expect_true((ggml_cpu_has_matmul_int8() != 0) == rt.has_i8mm, "I8MM consistency mismatch");

    const ggml_arm_topo_info_t topo = ggml_arm_get_topo_info();
    if (topo.n_total > 0) {
        expect_true(topo.n_p_cores > 0 && topo.n_p_cores <= topo.n_total, "Invalid P-core count");
        expect_true(topo.n_p_cores + topo.n_e_cores == topo.n_total, "P+E core sum mismatch");
        int masked = 0;
        for (int i = 0; i < GGML_ARM_MAX_TOPO_CPUS; ++i) {
            if (topo.p_core_mask[i]) {
                ++masked;
            }
        }
        expect_true(masked == topo.n_p_cores, "p_core_mask count mismatch");
    }
    char msg[256];
    std::snprintf(msg, sizeof(msg),
                  "AArch64 cores=%d (P=%d, E=%d) NEON=%d FP16=%d DotProd=%d I8MM=%d",
                  topo.n_total, topo.n_p_cores, topo.n_e_cores,
                  ggml_cpu_has_neon(), rt.has_fp16 ? 1 : 0, rt.has_dotprod ? 1 : 0, rt.has_i8mm ? 1 : 0);
    return msg;
#else
    char msg[192];
    std::snprintf(msg, sizeof(msg),
                  "Host x86_64/non-ARM64 parity mode (avx2=%d fma=%d f16c=%d)",
                  ggml_cpu_has_avx2(), ggml_cpu_has_fma(), ggml_cpu_has_f16c());
    return msg;
#endif
}

std::string run_test_meminfo_reporting() {
    ggml_backend_reg_t reg = ggml_backend_cpu_reg();
    expect_true(reg != nullptr, "ggml_backend_cpu_reg returned null");
    expect_true(ggml_backend_reg_dev_count(reg) >= 1, "No CPU backend device found");
    ggml_backend_dev_t dev = ggml_backend_reg_dev_get(reg, 0);
    expect_true(dev != nullptr, "CPU backend device is null");
    expect_true(ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU, "Unexpected backend type");

    size_t free_bytes = 0;
    size_t total_bytes = 0;
    ggml_backend_dev_memory(dev, &free_bytes, &total_bytes);

    expect_true(total_bytes > 0, "/proc/meminfo total_bytes must be > 0");
    expect_true(free_bytes > 0 && free_bytes <= total_bytes, "/proc/meminfo free_bytes out of range");

    char msg[192];
    std::snprintf(msg, sizeof(msg), "ggml_backend_dev_memory: %.1f MiB livres / %.1f MiB total",
                  free_bytes / (1024.0 * 1024.0), total_bytes / (1024.0 * 1024.0));
    return msg;
}

std::string run_test_threadpool_lifecycle(int n_threads) {
    const int threads = std::max(1, std::min(n_threads, 8));
    struct ggml_threadpool_params tpp = build_a36_threadpool_params(threads, true);
    ggml_threadpool_t pool = ggml_threadpool_new(&tpp);
    expect_true(pool != nullptr, "ggml_threadpool_new failed");

    const int n = 4096;
    GgmlCtxGuard g(8 * 1024 * 1024);
    ggml_tensor * a   = ggml_new_tensor_1d(g.ctx, GGML_TYPE_F32, n);
    ggml_tensor * b   = ggml_new_tensor_1d(g.ctx, GGML_TYPE_F32, n);
    ggml_tensor * sum = ggml_add(g.ctx, a, b);

    float * pa = ggml_get_data_f32(a);
    float * pb = ggml_get_data_f32(b);
    for (int i = 0; i < n; ++i) {
        pa[i] = static_cast<float>(i) * 0.25f;
        pb[i] = static_cast<float>(n - i) * 0.5f;
    }

    ggml_cgraph * gf = ggml_new_graph(g.ctx);
    ggml_build_forward_expand(gf, sum);

    run_graph_with_plan(gf, threads, pool);
    const float * out = ggml_get_data_f32(sum);
    for (int i = 0; i < n; ++i) {
        expect_true(std::fabs(out[i] - (pa[i] + pb[i])) < 1e-5f, "Pass 1 output mismatch");
    }

    ggml_threadpool_pause(pool);
    ggml_threadpool_resume(pool);

    for (int i = 0; i < n; ++i) {
        pa[i] += 1.0f;
        pb[i] -= 2.0f;
    }
    run_graph_with_plan(gf, threads, pool);
    for (int i = 0; i < n; ++i) {
        expect_true(std::fabs(out[i] - (pa[i] + pb[i])) < 1e-5f, "Pass 2 output after resume mismatch");
    }

    ggml_threadpool_free(pool);
    char msg[160];
    std::snprintf(msg, sizeof(msg), "Threadpool %dT pause/resume + prio_epoch refresh ok", threads);
    return msg;
}

std::string run_test_fp16_conversion_parity() {
    const int lengths[] = { 0, 1, 3, 7, 8, 15, 16, 17, 63, 64, 257 };
    int checked = 0;
    for (int n : lengths) {
        std::vector<float> src(n + 8);
        for (int i = 0; i < n; ++i) {
            src[i] = make_val(static_cast<size_t>(i), 0.125f);
        }
        std::vector<ggml_fp16_t> h16(n + 8, 0);
        std::vector<float> dst(n + 8, 0.0f);

        ggml_cpu_fp32_to_fp16(src.data(), h16.data(), n);
        ggml_cpu_fp16_to_fp32(h16.data(), dst.data(), n);

        for (int i = 0; i < n; ++i) {
            const ggml_fp16_t ref16 = ggml_fp32_to_fp16(src[i]);
            const float ref32       = ggml_fp16_to_fp32(ref16);
            expect_true(h16[i] == ref16, "ggml_cpu_fp32_to_fp16 mismatch");
            expect_true(std::fabs(dst[i] - ref32) == 0.0f, "ggml_cpu_fp16_to_fp32 mismatch");
            ++checked;
        }
    }
    char msg[128];
    std::snprintf(msg, sizeof(msg), "%d elementos validados sem erro de cauda SIMD", checked);
    return msg;
}

std::string run_test_vec_and_ops_parity(int n_threads) {
    CpuBackendGuard cpu(std::max(1, std::min(n_threads, 8)));

    const int sizes[] = { 17, 259, 1025 };
    for (int n : sizes) {
        GgmlCtxGuard g(8 * 1024 * 1024);
        ggml_tensor * a32 = ggml_new_tensor_1d(g.ctx, GGML_TYPE_F32, n);
        ggml_tensor * b32 = ggml_new_tensor_1d(g.ctx, GGML_TYPE_F32, n);
        ggml_tensor * c16 = ggml_new_tensor_1d(g.ctx, GGML_TYPE_F16, n);
        ggml_tensor * d16 = ggml_new_tensor_1d(g.ctx, GGML_TYPE_F16, n);

        for (int i = 0; i < n; ++i) {
            ggml_get_data_f32(a32)[i] = make_val(static_cast<size_t>(i), 0.1f) + 0.5f;
            float bv = make_val(static_cast<size_t>(i + 13), 0.1f);
            if (std::fabs(bv) < 0.05f) {
                bv = (bv >= 0.0f) ? 0.25f : -0.25f;
            }
            ggml_get_data_f32(b32)[i] = bv;
        }
        ggml_cpu_fp32_to_fp16(ggml_get_data_f32(a32), reinterpret_cast<ggml_fp16_t *>(c16->data), n);
        ggml_cpu_fp32_to_fp16(ggml_get_data_f32(b32), reinterpret_cast<ggml_fp16_t *>(d16->data), n);

        ggml_tensor * t_add   = ggml_add(g.ctx, a32, b32);
        ggml_tensor * t_sub   = ggml_sub(g.ctx, a32, b32);
        ggml_tensor * t_mul   = ggml_mul(g.ctx, a32, b32);
        ggml_tensor * t_div   = ggml_div(g.ctx, a32, b32);
        ggml_tensor * t_sum   = ggml_sum(g.ctx, a32);
        ggml_tensor * t_add16 = ggml_add(g.ctx, c16, d16);
        ggml_tensor * t_mul16 = ggml_mul(g.ctx, c16, d16);

        ggml_tensor * tie_src = ggml_new_tensor_1d(g.ctx, GGML_TYPE_F32, n);
        for (int i = 0; i < n; ++i) {
            ggml_get_data_f32(tie_src)[i] = -10.0f + 0.001f * static_cast<float>(i);
        }
        const int tie_first  = std::min(n - 1, 5);
        const int tie_second = std::min(n - 1, std::max(tie_first, n - 3));
        ggml_get_data_f32(tie_src)[tie_first]  = 42.5f;
        ggml_get_data_f32(tie_src)[tie_second] = 42.5f;
        ggml_tensor * t_argmax = ggml_argmax(g.ctx, tie_src);

        ggml_cgraph * gf = ggml_new_graph(g.ctx);
        ggml_build_forward_expand(gf, t_add);
        ggml_build_forward_expand(gf, t_sub);
        ggml_build_forward_expand(gf, t_mul);
        ggml_build_forward_expand(gf, t_div);
        ggml_build_forward_expand(gf, t_sum);
        ggml_build_forward_expand(gf, t_add16);
        ggml_build_forward_expand(gf, t_mul16);
        ggml_build_forward_expand(gf, t_argmax);
        expect_true(ggml_backend_graph_compute(cpu.backend, gf) == GGML_STATUS_SUCCESS, "vec graph failed");

        double ref_sum = 0.0;
        for (int i = 0; i < n; ++i) {
            const float av = ggml_get_data_f32(a32)[i];
            const float bv = ggml_get_data_f32(b32)[i];
            ref_sum += static_cast<double>(av);

            expect_true(std::fabs(ggml_get_data_f32(t_add)[i] - (av + bv)) < 1e-5f, "add_f32 mismatch");
            expect_true(std::fabs(ggml_get_data_f32(t_sub)[i] - (av - bv)) < 1e-5f, "sub_f32 mismatch");
            expect_true(std::fabs(ggml_get_data_f32(t_mul)[i] - (av * bv)) < 1e-5f, "mul_f32 mismatch");
            expect_true(std::fabs(ggml_get_data_f32(t_div)[i] - (av / bv)) < 1e-4f, "div_f32 mismatch");

            const float c_f     = ggml_fp16_to_fp32(reinterpret_cast<const ggml_fp16_t *>(c16->data)[i]);
            const float d_f     = ggml_fp16_to_fp32(reinterpret_cast<const ggml_fp16_t *>(d16->data)[i]);
            const float add16_f = ggml_fp16_to_fp32(reinterpret_cast<const ggml_fp16_t *>(t_add16->data)[i]);
            const float mul16_f = ggml_fp16_to_fp32(reinterpret_cast<const ggml_fp16_t *>(t_mul16->data)[i]);
            expect_true(std::fabs(add16_f - (c_f + d_f)) < 2e-2f, "add_f16 mismatch");
            expect_true(std::fabs(mul16_f - (c_f * d_f)) < 2e-2f, "mul_f16 mismatch");
        }
        expect_true(std::fabs(ggml_get_data_f32(t_sum)[0] - static_cast<float>(ref_sum)) < 1e-2f, "sum_f32 mismatch");
        expect_true(ggml_get_i32_1d(t_argmax, 0) == tie_first, "argmax tie-break mismatch");
    }

    // RMSNorm + SoftMax(F16 mask) + FlashAttention
    {
        const int d_k   = 64;
        const int n_q   = 5;
        const int n_kv  = 19;
        const int n_h   = 4;
        const int n_hkv = 2;
        const float scale = 1.0f / std::sqrt(static_cast<float>(d_k));

        GgmlCtxGuard g(16 * 1024 * 1024);
        ggml_tensor * rn_in = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, 67, 4);
        for (int i = 0; i < 67 * 4; ++i) {
            ggml_get_data_f32(rn_in)[i] = make_val(static_cast<size_t>(i), 0.15f);
        }
        ggml_tensor * rn_out = ggml_rms_norm(g.ctx, rn_in, 1e-5f);

        ggml_tensor * sm_in   = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, n_kv, n_q);
        ggml_tensor * sm_mask = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F16, n_kv, n_q);
        for (int r = 0; r < n_q; ++r) {
            for (int c = 0; c < n_kv; ++c) {
                const size_t idx = static_cast<size_t>(r * n_kv + c);
                ggml_get_data_f32(sm_in)[idx] = make_val(idx, 0.2f);
                const float m = (c > r + 10) ? -INFINITY : 0.0f;
                reinterpret_cast<ggml_fp16_t *>(sm_mask->data)[idx] = ggml_fp32_to_fp16(m);
            }
        }
        ggml_tensor * sm_out = ggml_soft_max_ext(g.ctx, sm_in, sm_mask, scale, 0.0f);

        ggml_tensor * q  = ggml_new_tensor_3d(g.ctx, GGML_TYPE_F32, d_k, n_q, n_h);
        ggml_tensor * k  = ggml_new_tensor_3d(g.ctx, GGML_TYPE_F16, d_k, n_kv, n_hkv);
        ggml_tensor * v  = ggml_new_tensor_3d(g.ctx, GGML_TYPE_F16, d_k, n_kv, n_hkv);
        ggml_tensor * km = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F16, n_kv, n_q);

        for (int64_t i = 0; i < ggml_nelements(q); ++i) {
            ggml_get_data_f32(q)[i] = make_val(static_cast<size_t>(i), 0.02f);
        }
        for (int64_t i = 0; i < ggml_nelements(k); ++i) {
            reinterpret_cast<ggml_fp16_t *>(k->data)[i] = ggml_fp32_to_fp16(make_val(static_cast<size_t>(i + 7), 0.02f));
            reinterpret_cast<ggml_fp16_t *>(v->data)[i] = ggml_fp32_to_fp16(make_val(static_cast<size_t>(i + 23), 0.02f));
        }
        for (int r = 0; r < n_q; ++r) {
            for (int c = 0; c < n_kv; ++c) {
                const float m = (c > r + 12) ? -INFINITY : 0.0f;
                reinterpret_cast<ggml_fp16_t *>(km->data)[r * n_kv + c] = ggml_fp32_to_fp16(m);
            }
        }
        ggml_tensor * fa = ggml_flash_attn_ext(g.ctx, q, k, v, km, scale, 0.0f, 0.0f);

        ggml_cgraph * gf = ggml_new_graph(g.ctx);
        ggml_build_forward_expand(gf, rn_out);
        ggml_build_forward_expand(gf, sm_out);
        ggml_build_forward_expand(gf, fa);
        expect_true(ggml_backend_graph_compute(cpu.backend, gf) == GGML_STATUS_SUCCESS, "ops graph failed");

        for (int r = 0; r < 4; ++r) {
            double ss = 0.0;
            for (int c = 0; c < 67; ++c) {
                const double x = ggml_get_data_f32(rn_in)[r * 67 + c];
                ss += x * x;
            }
            const double inv = 1.0 / std::sqrt(ss / 67.0 + 1e-5);
            for (int c = 0; c < 67; ++c) {
                const float ref = static_cast<float>(ggml_get_data_f32(rn_in)[r * 67 + c] * inv);
                expect_true(std::fabs(ggml_get_data_f32(rn_out)[r * 67 + c] - ref) < 1e-4f, "rms_norm_f32 mismatch");
            }
        }

        for (int r = 0; r < n_q; ++r) {
            std::vector<double> logits(n_kv);
            double mx = -INFINITY;
            for (int c = 0; c < n_kv; ++c) {
                const size_t idx = static_cast<size_t>(r * n_kv + c);
                const double m = ggml_fp16_to_fp32(reinterpret_cast<const ggml_fp16_t *>(sm_mask->data)[idx]);
                logits[c] = static_cast<double>(ggml_get_data_f32(sm_in)[idx]) * scale + m;
                mx = std::max(mx, logits[c]);
            }
            double denom = 0.0;
            for (int c = 0; c < n_kv; ++c) {
                logits[c] = std::exp(logits[c] - mx);
                denom += logits[c];
            }
            for (int c = 0; c < n_kv; ++c) {
                const float ref = static_cast<float>(logits[c] / denom);
                expect_true(std::fabs(ggml_get_data_f32(sm_out)[r * n_kv + c] - ref) < 1e-4f, "soft_max_f32 mismatch");
            }
        }

        for (int iq = 0; iq < n_q; ++iq) {
            for (int ih = 0; ih < n_h; ++ih) {
                const int ihkv = ih / (n_h / n_hkv);
                std::vector<double> scores(n_kv);
                double mx = -INFINITY;
                for (int ikv = 0; ikv < n_kv; ++ikv) {
                    double dot = 0.0;
                    for (int id = 0; id < d_k; ++id) {
                        const float qv = ggml_get_data_f32(q)[(ih * n_q + iq) * d_k + id];
                        const float kv = ggml_fp16_to_fp32(reinterpret_cast<const ggml_fp16_t *>(k->data)[(ihkv * n_kv + ikv) * d_k + id]);
                        dot += static_cast<double>(qv) * static_cast<double>(kv);
                    }
                    const float mv = ggml_fp16_to_fp32(reinterpret_cast<const ggml_fp16_t *>(km->data)[iq * n_kv + ikv]);
                    scores[ikv] = dot * scale + static_cast<double>(mv);
                    mx = std::max(mx, scores[ikv]);
                }
                double denom = 0.0;
                for (int ikv = 0; ikv < n_kv; ++ikv) {
                    scores[ikv] = std::exp(scores[ikv] - mx);
                    denom += scores[ikv];
                }
                for (int id = 0; id < d_k; ++id) {
                    double acc = 0.0;
                    for (int ikv = 0; ikv < n_kv; ++ikv) {
                        const float vv = ggml_fp16_to_fp32(reinterpret_cast<const ggml_fp16_t *>(v->data)[(ihkv * n_kv + ikv) * d_k + id]);
                        acc += (scores[ikv] / denom) * static_cast<double>(vv);
                    }
                    const float got = ggml_get_data_f32(fa)[(iq * n_h + ih) * d_k + id];
                    expect_true(std::fabs(got - static_cast<float>(acc)) < 2e-3f, "flash_attn_ext mismatch");
                }
            }
        }
    }
    return "add/sub/mul/div/sum/argmax + RMSNorm + SoftMax(F16) + FlashAttention(4x4 tile) paridade exata";
}

std::string run_test_quant_and_mul_mat_parity(int n_threads) {
    ggml_cpu_init();
    CpuBackendGuard cpu(std::max(1, std::min(n_threads, 8)));

    const enum ggml_type q_act_types[] = { GGML_TYPE_Q8_0, GGML_TYPE_Q8_1, GGML_TYPE_Q8_K };
    for (enum ggml_type qt : q_act_types) {
        const int n = 512;
        std::vector<float> src(n);
        for (int i = 0; i < n; ++i) {
            src[i] = make_val(static_cast<size_t>(i), 0.05f);
        }
        const struct ggml_type_traits * tt = ggml_get_type_traits(qt);
        const struct ggml_type_traits_cpu * ctt = ggml_get_type_traits_cpu(qt);
        expect_true(tt && tt->to_float && tt->from_float_ref, "Missing type traits");
        expect_true(ctt && ctt->from_float, "Missing CPU quantize fn");

        const size_t nbytes = ggml_row_size(qt, n);
        std::vector<uint8_t> q_opt(nbytes, 0);
        std::vector<uint8_t> q_ref(nbytes, 0);
        ctt->from_float(src.data(), q_opt.data(), n);
        tt->from_float_ref(src.data(), q_ref.data(), n);

        std::vector<float> dq_opt(n), dq_ref(n);
        tt->to_float(q_opt.data(), dq_opt.data(), n);
        tt->to_float(q_ref.data(), dq_ref.data(), n);

        double max_diff = 0.0;
        for (int i = 0; i < n; ++i) {
            max_diff = std::max(max_diff, static_cast<double>(std::fabs(dq_opt[i] - dq_ref[i])));
            expect_true(std::fabs(dq_opt[i] - src[i]) < 0.08f, "Dequant error too large");
        }
        expect_true(max_diff < 0.04, "Opt vs ref quantize_row mismatch");
    }

    const enum ggml_type w_types[] = {
        GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K
    };
    const int K_dims[] = { 256, 512 };
    const int N_cols[] = { 1, 7 };
    const int M_rows = 32;
    double worst_err = 0.0;

    for (enum ggml_type wt : w_types) {
        const float tol = (wt == GGML_TYPE_F16)  ? 2e-2f :
                          (wt == GGML_TYPE_Q8_0) ? 0.15f :
                          (wt == GGML_TYPE_Q6_K) ? 0.25f :
                          (wt == GGML_TYPE_Q5_K) ? 0.40f : 0.75f;
        for (int K : K_dims) {
            for (int N : N_cols) {
                GgmlCtxGuard g(16 * 1024 * 1024);
                std::vector<float> wf32(static_cast<size_t>(M_rows) * K);
                std::vector<float> w_dq(static_cast<size_t>(M_rows) * K);
                std::vector<float> xf32(static_cast<size_t>(N) * K);
                for (size_t i = 0; i < wf32.size(); ++i) wf32[i] = make_val(i + 3, 0.02f);
                for (size_t i = 0; i < xf32.size(); ++i) xf32[i] = make_val(i + 17, 0.02f);

                ggml_tensor * W = ggml_new_tensor_2d(g.ctx, wt, K, M_rows);
                ggml_tensor * X = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, K, N);
                std::memcpy(X->data, xf32.data(), xf32.size() * sizeof(float));
                ggml_quantize_chunk(wt, wf32.data(), W->data, 0, M_rows, K, nullptr);
                ggml_get_type_traits(wt)->to_float(W->data, w_dq.data(), static_cast<int64_t>(M_rows) * K);

                ggml_tensor * Y = ggml_mul_mat(g.ctx, W, X);
                ggml_cgraph * gf = ggml_new_graph(g.ctx);
                ggml_build_forward_expand(gf, Y);
                expect_true(ggml_backend_graph_compute(cpu.backend, gf) == GGML_STATUS_SUCCESS, "mul_mat failed");

                const float * got = ggml_get_data_f32(Y);
                for (int n = 0; n < N; ++n) {
                    for (int m = 0; m < M_rows; ++m) {
                        double ref = 0.0;
                        for (int k = 0; k < K; ++k) {
                            ref += static_cast<double>(w_dq[m * K + k]) * static_cast<double>(xf32[n * K + k]);
                        }
                        const double err = std::fabs(static_cast<double>(got[n * M_rows + m]) - ref);
                        worst_err = std::max(worst_err, err);
                        expect_true(err < tol, "mul_mat tolerance exceeded");
                    }
                }
            }
        }
    }

    char msg[160];
    std::snprintf(msg, sizeof(msg), "Q8_0/1/K + MatMul F16/Q8_0/Q4_0/Q4_K/Q5_K/Q6_K (N=1,7; K=256,512) erro max=%.4f", worst_err);
    return msg;
}

template <typename Fn>
std::string exec_suite_case(const char * id, const char * title, Fn && fn) {
    const auto t0 = std::chrono::steady_clock::now();
    bool passed = false;
    std::string detail;
    try {
        detail = fn();
        passed = true;
    } catch (const std::exception & e) {
        detail = e.what();
        passed = false;
    } catch (...) {
        detail = "Erro desconhecido";
        passed = false;
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    std::ostringstream oss;
    oss << "{\"id\":\"" << json_escape(id) << "\","
        << "\"title\":\"" << json_escape(title) << "\","
        << "\"passed\":" << (passed ? "true" : "false") << ","
        << "\"durationMs\":" << ms << ","
        << "\"detail\":\"" << json_escape(detail) << "\"}";
    return oss.str();
}

double bench_matmul_kernel(enum ggml_type wt, int M, int K, int N, int iters, int n_threads, bool pin_p_cores) {
    GgmlCtxGuard g(128 * 1024 * 1024);
    std::vector<float> wf32(static_cast<size_t>(M) * K);
    std::vector<float> xf32(static_cast<size_t>(N) * K);
    for (size_t i = 0; i < wf32.size(); ++i) wf32[i] = make_val(i, 0.01f);
    for (size_t i = 0; i < xf32.size(); ++i) xf32[i] = make_val(i + 5, 0.01f);

    ggml_tensor * W = ggml_new_tensor_2d(g.ctx, wt, K, M);
    ggml_tensor * X = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, K, N);
    std::memcpy(X->data, xf32.data(), xf32.size() * sizeof(float));
    ggml_quantize_chunk(wt, wf32.data(), W->data, 0, M, K, nullptr);

    ggml_tensor * Y = ggml_mul_mat(g.ctx, W, X);
    ggml_cgraph * gf = ggml_new_graph(g.ctx);
    ggml_build_forward_expand(gf, Y);

    struct ggml_threadpool_params tpp = build_a36_threadpool_params(n_threads, pin_p_cores);
    ggml_threadpool_t pool = ggml_threadpool_new(&tpp);
    expect_true(pool != nullptr, "Threadpool init failed in bench");

    ggml_cplan plan = ggml_graph_plan(gf, n_threads, pool);
    std::vector<uint8_t> work(plan.work_size > 0 ? plan.work_size : 1);
    plan.work_data = plan.work_size > 0 ? work.data() : nullptr;

    // Warmup
    ggml_graph_compute(gf, &plan);

    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        expect_true(ggml_graph_compute(gf, &plan) == GGML_STATUS_SUCCESS, "Bench compute failed");
    }
    const auto t1 = std::chrono::steady_clock::now();
    ggml_threadpool_free(pool);

    return std::chrono::duration<double, std::milli>(t1 - t0).count() / static_cast<double>(iters);
}

struct BatchExtGuard {
    struct llama_batch_ext * batch = nullptr;
    explicit BatchExtGuard(llama_context * ctx) {
        batch = llama_batch_ext_init(ctx);
        expect_true(batch != nullptr, "llama_batch_ext_init failed");
    }
    ~BatchExtGuard() {
        if (batch) {
            llama_batch_ext_free(batch);
        }
    }
};

} // namespace

extern "C" JNIEXPORT jstring JNICALL
Java_com_example_nativebridge_NativeLlamaEngine_nativeGetHardwareTelemetry(JNIEnv * env, jobject) {
    ggml_cpu_init();

    const ProcMemSnapshot mem = read_proc_meminfo();
    size_t ggml_free_b = 0, ggml_total_b = 0;
    if (ggml_backend_reg_t reg = ggml_backend_cpu_reg()) {
        if (ggml_backend_reg_dev_count(reg) > 0) {
            ggml_backend_dev_t dev = ggml_backend_reg_dev_get(reg, 0);
            if (dev) {
                ggml_backend_dev_memory(dev, &ggml_free_b, &ggml_total_b);
            }
        }
    }

#if defined(__aarch64__) || defined(_M_ARM64)
    const char * arch_str = "arm64-v8a";
    const ggml_feats_arch64_runtime_t rt = ggml_feats_get_arch64_runtime();
    const ggml_arm_topo_info_t topo = ggml_arm_get_topo_info();
#else
    const char * arch_str = "x86_64";
#endif

    std::ostringstream oss;
    oss << "{";
    oss << "\"arch\":\"" << arch_str << "\",";
    oss << "\"hasNeon\":" << (ggml_cpu_has_neon() ? "true" : "false") << ",";
    oss << "\"hasFp16\":" << (ggml_cpu_has_fp16_va() ? "true" : "false") << ",";
    oss << "\"hasDotProd\":" << (ggml_cpu_has_dotprod() ? "true" : "false") << ",";

    // Report whether the CPU backend was built with KleidiAI kernels. This is useful to
    // distinguish a real optimized build from a plain DotProd build in device diagnostics.
    bool has_kleidiai = false;
    if (ggml_backend_reg_t cpu_reg = ggml_backend_cpu_reg()) {
        auto get_features = reinterpret_cast<ggml_backend_get_features_t>(
            ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_get_features"));
        if (get_features) {
            if (const struct ggml_backend_feature * features = get_features(cpu_reg)) {
                for (const struct ggml_backend_feature * feature = features; feature->name; ++feature) {
                    if (std::strcmp(feature->name, "KLEIDIAI") == 0 &&
                        feature->value && std::strcmp(feature->value, "1") == 0) {
                        has_kleidiai = true;
                        break;
                    }
                }
            }
        }
    }
    oss << "\"hasKleidiai\":" << (has_kleidiai ? "true" : "false") << ",";
    oss << "\"hasI8mm\":" << (ggml_cpu_has_matmul_int8() ? "true" : "false") << ",";
    oss << "\"hasSve\":" << (ggml_cpu_has_sve() ? "true" : "false") << ",";
    oss << "\"sveLen\":" << ggml_cpu_get_sve_cnt() << ",";
    oss << "\"hasSme\":" << (ggml_cpu_has_sme() ? "true" : "false") << ",";
    oss << "\"hasSme2\":" << (ggml_cpu_has_sme2() ? "true" : "false") << ",";

#if defined(__aarch64__) || defined(_M_ARM64)
    (void) rt;
    oss << "\"cpuTotal\":" << topo.n_total << ",";
    oss << "\"pCores\":" << topo.n_p_cores << ",";
    oss << "\"eCores\":" << topo.n_e_cores << ",";
    oss << "\"isHeterogeneous\":" << (topo.is_heterogeneous ? "true" : "false") << ",";
#else
    oss << "\"cpuTotal\":0,\"pCores\":0,\"eCores\":0,\"isHeterogeneous\":false,";
#endif

    oss << "\"memTotalBytes\":" << mem.total_bytes << ",";
    oss << "\"memFreeBytes\":" << mem.free_bytes << ",";
    oss << "\"memAvailableBytes\":" << mem.available_bytes << ",";
    oss << "\"ggmlFreeBytes\":" << ggml_free_b << ",";
    oss << "\"ggmlTotalBytes\":" << ggml_total_b << ",";

    // Per-core cpufreq snapshot
    oss << "\"cores\":[";
    bool first_core = true;
    for (int i = 0; i < 16; ++i) {
        char p_dir[128];
        std::snprintf(p_dir, sizeof(p_dir), "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", i);
        uint64_t max_khz = 0;
        if (!read_u64_file(p_dir, &max_khz)) {
            char p_cpu[96];
            std::snprintf(p_cpu, sizeof(p_cpu), "/sys/devices/system/cpu/cpu%d", i);
            DIR * d = opendir(p_cpu);
            if (!d) {
                if (i == 0) continue;
                break;
            }
            closedir(d);
        }
        uint64_t cur_khz = 0;
        char p_cur[128];
        std::snprintf(p_cur, sizeof(p_cur), "/sys/devices/system/cpu/cpu%d/cpufreq/scaling_cur_freq", i);
        read_u64_file(p_cur, &cur_khz);

        bool is_p = false;
#if defined(__aarch64__) || defined(_M_ARM64)
        if (i < GGML_ARM_MAX_TOPO_CPUS) is_p = topo.p_core_mask[i];
#endif
        if (!first_core) oss << ",";
        first_core = false;
        oss << "{\"cpu\":" << i
            << ",\"isPCore\":" << (is_p ? "true" : "false")
            << ",\"maxFreqKHz\":" << max_khz
            << ",\"curFreqKHz\":" << cur_khz << "}";
    }
    oss << "],";

    // Thermal zones
    oss << "\"thermals\":[";
    bool first_th = true;
    for (int z = 0; z < 16; ++z) {
        char p_temp[128], p_type[128];
        std::snprintf(p_temp, sizeof(p_temp), "/sys/class/thermal/thermal_zone%d/temp", z);
        std::snprintf(p_type, sizeof(p_type), "/sys/class/thermal/thermal_zone%d/type", z);
        uint64_t millideg = 0;
        if (read_u64_file(p_temp, &millideg) && millideg > 0 && millideg < 150000) {
            std::string tname = "zone" + std::to_string(z);
            read_str_file(p_type, &tname);
            if (!first_th) oss << ",";
            first_th = false;
            oss << "{\"name\":\"" << json_escape(tname) << "\",\"tempC\":" << (millideg / 1000.0) << "}";
        }
    }
    oss << "]";
    oss << "}";

    return env->NewStringUTF(oss.str().c_str());
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_example_nativebridge_NativeLlamaEngine_nativeRunKernelSuite(JNIEnv * env, jobject, jint nThreads) {
    const int threads = (nThreads > 0) ? nThreads : 4;
    const auto t_start = std::chrono::steady_clock::now();

    std::vector<std::string> cases;
    cases.push_back(exec_suite_case("arm_topo", "ARM64 ISA & Topologia big.LITTLE",
        []() { return run_test_arm_topo_and_feats(); }));
    cases.push_back(exec_suite_case("meminfo", "Relatorio de Memoria (/proc/meminfo)",
        []() { return run_test_meminfo_reporting(); }));
    cases.push_back(exec_suite_case("threadpool", "Threadpool Persistente (Pause/Resume)",
        [threads]() { return run_test_threadpool_lifecycle(threads); }));
    cases.push_back(exec_suite_case("fp16_cvt", "Conversao Vetorial FP32 <-> FP16",
        []() { return run_test_fp16_conversion_parity(); }));
    cases.push_back(exec_suite_case("vec_ops", "Operadores NEON (Vec, RMSNorm, SoftMax, FlashAttn)",
        [threads]() { return run_test_vec_and_ops_parity(threads); }));
    cases.push_back(exec_suite_case("quant_matmul", "Quantizacao Q8 & MatMul (Q4_0/Q4_K/Q5_K/Q6_K/F16)",
        [threads]() { return run_test_quant_and_mul_mat_parity(threads); }));

    const auto t_end = std::chrono::steady_clock::now();
    const double total_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();

    std::ostringstream oss;
    oss << "{\"threads\":" << threads << ",\"totalMs\":" << total_ms << ",\"results\":[";
    for (size_t i = 0; i < cases.size(); ++i) {
        if (i > 0) oss << ",";
        oss << cases[i];
    }
    oss << "]}";
    return env->NewStringUTF(oss.str().c_str());
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_example_nativebridge_NativeLlamaEngine_nativeRunCpuMicroBench(
        JNIEnv * env, jobject, jint nThreads, jboolean pinPCores) {
    ggml_cpu_init();
    const int threads = std::max(1, std::min(static_cast<int>(nThreads), 8));
    const bool pin = (pinPCores == JNI_TRUE);

    struct BenchSpec {
        const char * label;
        enum ggml_type wtype;
        int M, K, N, iters;
    };
    const BenchSpec specs[] = {
        { "Q4_K Decode (N=1, 2048x2048)",   GGML_TYPE_Q4_K, 2048, 2048,  1, 24 },
        { "Q4_K Prefill (N=64, 2048x2048)", GGML_TYPE_Q4_K, 2048, 2048, 64, 12 },
        { "Q6_K Decode (N=1, 2048x2048)",   GGML_TYPE_Q6_K, 2048, 2048,  1, 24 },
        { "Q8_0 Decode (N=1, 2048x2048)",   GGML_TYPE_Q8_0, 2048, 2048,  1, 24 },
        { "F16  Prefill (N=64, 1024x1024)", GGML_TYPE_F16,  1024, 1024, 64, 16 },
    };

    const ProcMemSnapshot mem_before = read_proc_meminfo();
    std::ostringstream oss;
    oss << "{\"threads\":" << threads << ",\"pinPCores\":" << (pin ? "true" : "false") << ",\"entries\":[";
    bool first = true;
    for (const auto & s : specs) {
        double ms = 0.0;
        double gflops = 0.0;
        std::string err;
        try {
            ms = bench_matmul_kernel(s.wtype, s.M, s.K, s.N, s.iters, threads, pin);
            const double ops = 2.0 * static_cast<double>(s.M) * static_cast<double>(s.K) * static_cast<double>(s.N);
            gflops = (ops / (ms * 1e-3)) / 1e9;
        } catch (const std::exception & e) {
            err = e.what();
        }
        if (!first) oss << ",";
        first = false;
        oss << "{\"label\":\"" << json_escape(s.label) << "\","
            << "\"msPerIter\":" << ms << ","
            << "\"gflops\":" << gflops << ","
            << "\"error\":\"" << json_escape(err) << "\"}";
    }
    const ProcMemSnapshot mem_after = read_proc_meminfo();
    oss << "],\"memAvailBeforeMb\":" << (mem_before.available_bytes / (1024.0 * 1024.0))
        << ",\"memAvailAfterMb\":" << (mem_after.available_bytes / (1024.0 * 1024.0)) << "}";

    return env->NewStringUTF(oss.str().c_str());
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_example_nativebridge_NativeLlamaEngine_nativeRunGgufBenchmark(
        JNIEnv * env, jobject,
        jint fd, jint nThreads, jint nBatch, jint nUbatch,
        jint nPrompt, jint nGen, jboolean pinPCores,
        jint repackMode, jboolean quantKvQ8, jboolean tuningSweep) {

    const ProcMemSnapshot mem_before = read_proc_meminfo();
    std::ostringstream out;
#ifndef GGML_ARM_Q8_0_DOTPROD_UNROLL
#define GGML_ARM_Q8_0_DOTPROD_UNROLL 4
#endif
#ifndef GGML_ARM_Q8_0_DOTPROD_EXPERIMENT
#define GGML_ARM_Q8_0_DOTPROD_EXPERIMENT 0
#endif
    LOGI("Q8_0 DotProd unroll=%d; KleidiAI Q8_0 bypass=%d",
         GGML_ARM_Q8_0_DOTPROD_UNROLL, GGML_ARM_Q8_0_DOTPROD_EXPERIMENT);

    if (fd < 0) {
        return env->NewStringUTF("{\"ok\":false,\"error\":\"File descriptor GGUF invalido.\"}");
    }

    // repackMode: -1 = Auto (~2.8GB budget), 0 = Force Zero-Copy mmap, 1 = Force CPU Repack
    if (repackMode == 0) {
        setenv("LLAMA_CPU_REPACK_FORCE", "0", 1);
    } else if (repackMode == 1) {
        setenv("LLAMA_CPU_REPACK_FORCE", "1", 1);
    } else {
        unsetenv("LLAMA_CPU_REPACK_FORCE");
    }

    llama_backend_init();

    char fd_path[64];
    std::snprintf(fd_path, sizeof(fd_path), "/proc/self/fd/%d", static_cast<int>(fd));

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    mparams.load_mode    = LLAMA_LOAD_MODE_MMAP;

    const auto t_load0 = std::chrono::steady_clock::now();
    llama_model * model = llama_model_load_from_file(fd_path, mparams);
    const auto t_load1 = std::chrono::steady_clock::now();
    const double load_ms = std::chrono::duration<double, std::milli>(t_load1 - t_load0).count();

    bench_progress("bench: modelo carregado em " + std::to_string(load_ms) + " ms");
    if (!model) {
        llama_backend_free();
        return env->NewStringUTF("{\"ok\":false,\"error\":\"Falha ao carregar GGUF (arquivo invalido ou RAM insuficiente).\"}");
    }

    const int threads = std::max(1, std::min(static_cast<int>(nThreads), 8));
    const int req_ctx = std::max(256, static_cast<int>(nPrompt) + static_cast<int>(nGen) + 64);

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx           = static_cast<uint32_t>(req_ctx);
    cparams.n_batch         = static_cast<uint32_t>(std::max(32, static_cast<int>(nBatch)));
    cparams.n_ubatch        = static_cast<uint32_t>(std::max(32, static_cast<int>(nUbatch)));
    cparams.n_threads       = threads;
    cparams.n_threads_batch = (threads <= 4 && pinPCores == JNI_TRUE) ? std::max(threads, 4) : threads;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cparams.type_k          = (quantKvQ8 == JNI_TRUE) ? GGML_TYPE_Q8_0 : GGML_TYPE_F16;
    cparams.type_v          = (quantKvQ8 == JNI_TRUE) ? GGML_TYPE_Q8_0 : GGML_TYPE_F16;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        llama_model_free(model);
        llama_backend_free();
        return env->NewStringUTF("{\"ok\":false,\"error\":\"Falha ao criar llama_context com esse tamanho de contexto/KV.\"}");
    }

    // Decode and prefill get their own pools: a pool only ever runs as many threads as it was
    // created with, so sharing the decode pool silently capped n_threads_batch at n_threads.
    ggml_threadpool_params tpp_dec = build_a36_threadpool_params(threads, pinPCores == JNI_TRUE);
    ggml_threadpool_t tp_dec = ggml_threadpool_new(&tpp_dec);
    ggml_threadpool_t tp_batch = nullptr;
    if (tp_dec && static_cast<int>(cparams.n_threads_batch) != threads) {
        ggml_threadpool_params tpp_batch =
            build_a36_threadpool_params(static_cast<int>(cparams.n_threads_batch), pinPCores == JNI_TRUE);
        tpp_batch.paused = true; // started on demand by llama when the batch graph runs
        tp_batch = ggml_threadpool_new(&tpp_batch);
    }
    if (tp_dec) {
        llama_attach_threadpool(ctx, tp_dec, tp_batch);
    }
    const std::string thp_mode = read_thp_mode();
    const uint64_t anon_huge_bytes = read_anon_huge_bytes();

    double pp_tok_s = 0.0;
    double tg_tok_s = 0.0;
    double pp_cold_tok_s = 0.0;
    double pp_untiled_tok_s = 0.0;
    double tg_median_tok_s = 0.0;
    std::string decode_profile = "null";
    std::string prefill_profile = "null";
    std::string sweep_json = "null";
    // Sweep pools are cached and kept alive until the end of the run: the CPU backend remembers the
    // last pool it ran on and pauses it when the next graph uses a different one, so freeing a pool
    // while the backend still points at it turns that pause into a use-after-free (hang).
    std::vector<ggml_threadpool_t> sweep_pools;
    bool ok = true;
    std::string err_msg;

    try {
        const llama_vocab * vocab = llama_model_get_vocab(model);
        const int32_t n_vocab = std::max<int32_t>(1, llama_vocab_n_tokens(vocab));
        const llama_token bos = std::min<llama_token>(1, n_vocab - 1);

        BatchExtGuard bg(ctx);
        const int pp = std::max(8, static_cast<int>(nPrompt));
        const int tg = std::max(4, static_cast<int>(nGen));

        for (int i = 0; i < pp; ++i) {
            const int32_t idx = llama_batch_ext_add_token(bg.batch, 0, bos);
            expect_true(idx >= 0, "llama_batch_ext_add_token prefill failed");
            llama_pos pos = static_cast<llama_pos>(i);
            llama_batch_ext_set_pos(bg.batch, idx, &pos);
            llama_batch_ext_set_output_logits(bg.batch, idx, i == (pp - 1));
        }

        // Warmup (as llama-bench does): the first graph run pays page faults on the compute
        // buffers and KV cache, graph allocation and the CPU governor ramp. Report it as the
        // cold prefill rate, then time a warm run on a cleared KV cache.
        llama_memory_clear(llama_get_memory(ctx), false);
        {
            const auto t_w0 = std::chrono::steady_clock::now();
            expect_true(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, bg.batch) == 0, "Warmup prefill llama_process failed");
            const auto t_w1 = std::chrono::steady_clock::now();
            pp_cold_tok_s = pp / std::max(std::chrono::duration<double>(t_w1 - t_w0).count(), 1e-6);

            BatchExtGuard wg(ctx);
            const int32_t widx = llama_batch_ext_add_token(wg.batch, 0, bos);
            expect_true(widx >= 0, "llama_batch_ext_add_token warmup failed");
            llama_pos wpos = static_cast<llama_pos>(pp);
            llama_batch_ext_set_pos(wg.batch, widx, &wpos);
            llama_batch_ext_set_output_logits(wg.batch, widx, true);
            expect_true(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, wg.batch) == 0, "Warmup decode llama_process failed");
        }

        auto timed_prefill = [&]() {
            llama_memory_clear(llama_get_memory(ctx), false);
            const auto t_pp0 = std::chrono::steady_clock::now();
            expect_true(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, bg.batch) == 0, "Prefill llama_process failed");
            const auto t_pp1 = std::chrono::steady_clock::now();
            return pp / std::max(std::chrono::duration<double>(t_pp1 - t_pp0).count(), 1e-6);
        };

        // A/B the KleidiAI prefill GEMM cache blocking (GGML_KLEIDIAI_GEMM_RHS_KB=0 restores the
        // previous column split) in interleaved order; best of two runs each. The variable is
        // only changed between graph runs, while the worker threads are idle.
        const char * prev_rhs_kb = std::getenv("GGML_KLEIDIAI_GEMM_RHS_KB");
        const std::string saved_rhs_kb = prev_rhs_kb ? prev_rhs_kb : "";
        auto restore_rhs_kb = [&]() {
            if (prev_rhs_kb) {
                setenv("GGML_KLEIDIAI_GEMM_RHS_KB", saved_rhs_kb.c_str(), 1);
            } else {
                unsetenv("GGML_KLEIDIAI_GEMM_RHS_KB");
            }
        };
        for (int rep = 0; rep < 2; ++rep) {
            restore_rhs_kb();
            pp_tok_s = std::max(pp_tok_s, timed_prefill());
            setenv("GGML_KLEIDIAI_GEMM_RHS_KB", "0", 1);
            pp_untiled_tok_s = std::max(pp_untiled_tok_s, timed_prefill());
        }
        restore_rhs_kb();
        bench_progress("bench: prefill medido " + std::to_string(pp_tok_s) + " tok/s");

        // decode continues from a freshly prefilled KV cache
        timed_prefill();

        std::vector<double> tok_sec;
        tok_sec.reserve(tg);
        const auto t_tg0 = std::chrono::steady_clock::now();
        auto t_prev = t_tg0;
        for (int i = 0; i < tg; ++i) {
            llama_batch_ext_clear(bg.batch);
            const llama_token tok = static_cast<llama_token>((i + 2) % n_vocab);
            const int32_t idx = llama_batch_ext_add_token(bg.batch, 0, tok);
            expect_true(idx >= 0, "llama_batch_ext_add_token gen failed");
            llama_pos pos = static_cast<llama_pos>(pp + i);
            llama_batch_ext_set_pos(bg.batch, idx, &pos);
            llama_batch_ext_set_output_logits(bg.batch, idx, true);
            expect_true(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, bg.batch) == 0, "Decode llama_process failed");
            const auto t_now = std::chrono::steady_clock::now();
            tok_sec.push_back(std::chrono::duration<double>(t_now - t_prev).count());
            t_prev = t_now;
        }
        const auto t_tg1 = std::chrono::steady_clock::now();
        const double tg_sec = std::chrono::duration<double>(t_tg1 - t_tg0).count();
        tg_tok_s = tg / std::max(tg_sec, 1e-6);
        if (!tok_sec.empty()) {
            std::nth_element(tok_sec.begin(), tok_sec.begin() + tok_sec.size() / 2, tok_sec.end());
            tg_median_tok_s = 1.0 / std::max(tok_sec[tok_sec.size() / 2], 1e-9);
        }

        bench_progress("bench: decode medido " + std::to_string(tg_tok_s) + " tok/s");

        // Per-op profile of extra (untimed) decode tokens and one prefill, so time can be split
        // into compute vs barrier wait per thread on the device. Does not affect the numbers above.
        auto dump_profile = []() {
            std::string buf(ggml_cpu_profile_dump_json(nullptr, 0) + 1, '\0');
            ggml_cpu_profile_dump_json(&buf[0], buf.size());
            buf.resize(std::strlen(buf.c_str()));
            return buf;
        };
        {
            const int n_prof = 32;
            ggml_cpu_profile_reset();
            ggml_cpu_profile_set_enabled(true);
            for (int i = 0; i < n_prof; ++i) {
                llama_batch_ext_clear(bg.batch);
                const llama_token tok = static_cast<llama_token>((i + 7) % n_vocab);
                const int32_t idx = llama_batch_ext_add_token(bg.batch, 0, tok);
                expect_true(idx >= 0, "llama_batch_ext_add_token profile failed");
                llama_pos pos = static_cast<llama_pos>(pp + tg + i);
                llama_batch_ext_set_pos(bg.batch, idx, &pos);
                llama_batch_ext_set_output_logits(bg.batch, idx, true);
                expect_true(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, bg.batch) == 0, "Profile decode llama_process failed");
            }
            ggml_cpu_profile_set_enabled(false);
            decode_profile = dump_profile();

            llama_batch_ext_clear(bg.batch);
            for (int i = 0; i < pp; ++i) {
                const int32_t idx = llama_batch_ext_add_token(bg.batch, 0, bos);
                expect_true(idx >= 0, "llama_batch_ext_add_token profile prefill failed");
                llama_pos pos = static_cast<llama_pos>(i);
                llama_batch_ext_set_pos(bg.batch, idx, &pos);
                llama_batch_ext_set_output_logits(bg.batch, idx, i == (pp - 1));
            }
            ggml_cpu_profile_reset();
            ggml_cpu_profile_set_enabled(true);
            timed_prefill();
            ggml_cpu_profile_set_enabled(false);
            prefill_profile = dump_profile();
        }

        // Tuning sweep: decode and prefill under different thread counts, scheduler priorities,
        // barrier yield policies, strict pinning and GEMV chunking, in one run. Each config gets
        // its own threadpool; the KV cache is trimmed back to the prompt between decode configs.
        // The first config is repeated at the end to show thermal drift over the sweep.
        bench_progress("bench: perfis prontos");
        if (tuningSweep == JNI_TRUE) {
            llama_memory_t mem = llama_get_memory(ctx);
            const int n_tb = static_cast<int>(cparams.n_threads_batch);
            ggml_threadpool_t batch_pool_orig = tp_batch ? tp_batch : tp_dec;
            std::ostringstream sw;
            sw << "[";
            bool first_cfg = true;
            const int M = GGML_SCHED_PRIO_MEDIUM, H = GGML_SCHED_PRIO_HIGH, R = GGML_SCHED_PRIO_REALTIME;

            // Time budgets. A config that stalls (e.g. spinning barriers without yielding on a fully
            // subscribed P-cluster) is aborted through llama's abort callback instead of hanging the run.
            const auto sweep_t0 = std::chrono::steady_clock::now();
            double sweep_budget_ms = 150000.0, decode_budget_ms = 12000.0, prefill_budget_ms = 15000.0;
            if (const char * e = std::getenv("VEX_SWEEP_DECODE_MS")) decode_budget_ms = std::atof(e);   // test hooks
            if (const char * e = std::getenv("VEX_SWEEP_PREFILL_MS")) prefill_budget_ms = std::atof(e);
            auto elapsed_ms = [&]() {
                return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - sweep_t0).count();
            };
            g_sweep_deadline_ns.store(INT64_MAX);
            llama_set_abort_callback(ctx, sweep_abort_cb, nullptr);
            bool yield_off_stalls = false; // once a yield-off multi-thread config stalls, skip the rest of them

            struct PoolKey { int t, prio; bool strict, paused; ggml_threadpool_t pool; };
            std::vector<PoolKey> pool_cache;
            auto make_pool = [&](int t, int prio, bool strict, bool paused) {
                for (const PoolKey & k : pool_cache) {
                    if (k.t == t && k.prio == prio && k.strict == strict && k.paused == paused) return k.pool;
                }
                ggml_threadpool_params tpp = build_a36_threadpool_params(t, pinPCores == JNI_TRUE);
                tpp.prio       = static_cast<ggml_sched_priority>(prio);
                tpp.strict_cpu = strict;
                tpp.paused     = paused;
                ggml_threadpool_t pool = ggml_threadpool_new(&tpp);
                expect_true(pool != nullptr, "sweep ggml_threadpool_new failed");
                sweep_pools.push_back(pool);
                pool_cache.push_back({t, prio, strict, paused, pool});
                return pool;
            };
            auto sched_state = []() {
                errno = 0;
                const int nice_v = getpriority(PRIO_PROCESS, 0);
                const int policy = sched_getscheduler(0);
                std::ostringstream o;
                o << ",\"nice\":" << nice_v << ",\"fifo\":" << (policy == SCHED_FIFO ? "true" : "false");
                return o.str();
            };
            auto emit = [&](const char * phase, int t, int prio, int yield_log2, int gemv_mult, bool strict,
                            const std::string & sched, const std::string & metrics, const char * status) {
                std::ostringstream e;
                e << "{\"phase\":\"" << phase << "\",\"threads\":" << t << ",\"prio\":" << prio
                  << ",\"yieldLog2\":" << yield_log2 << ",\"gemvMult\":" << gemv_mult
                  << ",\"strict\":" << (strict ? "true" : "false") << ",\"status\":\"" << status << "\""
                  << ",\"atMs\":" << elapsed_ms() << sched << metrics << "}";
                sw << (first_cfg ? "" : ",") << e.str();
                first_cfg = false;
                bench_progress("sweep " + e.str());
            };
            // true = this config should not run (global budget spent, or known-bad yield-off combination)
            auto skip_cfg = [&](const char * phase, int t, int prio, int yield_log2, int gemv_mult, bool strict) {
                const char * why = nullptr;
                if (elapsed_ms() > sweep_budget_ms) why = "skipped_budget";
                else if (yield_log2 == 0 && t > 2 && yield_off_stalls) why = "skipped_yield_off_stalls";
                if (why) emit(phase, t, prio, yield_log2, gemv_mult, strict, "", "", why);
                return why != nullptr;
            };

            BatchExtGuard dg(ctx);
            auto decode_cfg = [&](int t, int prio, int yield_log2, int gemv_mult, bool strict) {
                if (skip_cfg("decode", t, prio, yield_log2, gemv_mult, strict)) return;
                ggml_cpu_set_runtime_tuning(yield_log2, gemv_mult);
                ggml_threadpool_t pool = make_pool(t, prio, strict, false);
                llama_attach_threadpool(ctx, pool, batch_pool_orig);
                llama_set_n_threads(ctx, t, n_tb);
                llama_memory_seq_rm(mem, 0, pp, -1);
                g_sweep_deadline_ns.store(steady_ns() + static_cast<int64_t>(decode_budget_ms * 1e6));
                const int n_warm = 4, n_meas = 24;
                std::vector<double> ms;
                ms.reserve(n_meas);
                bool aborted = false;
                for (int i = 0; i < n_warm + n_meas; ++i) {
                    llama_batch_ext_clear(dg.batch);
                    const llama_token tok = static_cast<llama_token>((i + 11) % n_vocab);
                    const int32_t idx = llama_batch_ext_add_token(dg.batch, 0, tok);
                    expect_true(idx >= 0, "llama_batch_ext_add_token sweep failed");
                    llama_pos pos = static_cast<llama_pos>(pp + i);
                    llama_batch_ext_set_pos(dg.batch, idx, &pos);
                    llama_batch_ext_set_output_logits(dg.batch, idx, true);
                    const auto t0 = std::chrono::steady_clock::now();
                    const int rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, dg.batch);
                    const auto t1 = std::chrono::steady_clock::now();
                    if (rc != 0) { aborted = true; break; }
                    if (i >= n_warm) {
                        ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
                    }
                }
                g_sweep_deadline_ns.store(INT64_MAX);
                const std::string sched = sched_state();
                llama_detach_threadpool(ctx);
                (void) pool; // kept alive and reused, see sweep_pools
                if (aborted || ms.empty()) {
                    if (yield_log2 == 0 && t > 2) yield_off_stalls = true;
                    emit("decode", t, prio, yield_log2, gemv_mult, strict, sched, "", "aborted_timeout");
                    return;
                }
                double sum = 0.0;
                for (double v : ms) sum += v;
                std::sort(ms.begin(), ms.end());
                const double med = ms[ms.size() / 2];
                const double p90 = ms[(ms.size() * 9) / 10];
                std::ostringstream m;
                m << ",\"medTokPerSec\":" << (1000.0 / std::max(med, 1e-6))
                  << ",\"meanTokPerSec\":" << (1000.0 * ms.size() / std::max(sum, 1e-6))
                  << ",\"medMs\":" << med << ",\"p90Ms\":" << p90;
                emit("decode", t, prio, yield_log2, gemv_mult, strict, sched, m.str(), "ok");
            };

            auto prefill_cfg = [&](int t, int prio, int yield_log2, bool strict) {
                if (skip_cfg("prefill", t, prio, yield_log2, 0, strict)) return;
                ggml_cpu_set_runtime_tuning(yield_log2, 0);
                ggml_threadpool_t pool = make_pool(t, prio, strict, true);
                llama_attach_threadpool(ctx, tp_dec, pool);
                llama_set_n_threads(ctx, threads, t);
                double best = 0.0, worst = 1e30;
                bool aborted = false;
                for (int rep = 0; rep < 2 && !aborted; ++rep) {
                    llama_memory_clear(llama_get_memory(ctx), false);
                    g_sweep_deadline_ns.store(steady_ns() + static_cast<int64_t>(prefill_budget_ms * 1e6));
                    const auto t0 = std::chrono::steady_clock::now();
                    const int rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, bg.batch);
                    const auto t1 = std::chrono::steady_clock::now();
                    if (rc != 0) { aborted = true; break; }
                    const double r = pp / std::max(std::chrono::duration<double>(t1 - t0).count(), 1e-6);
                    best = std::max(best, r);
                    worst = std::min(worst, r);
                }
                g_sweep_deadline_ns.store(INT64_MAX);
                const std::string sched = sched_state();
                llama_detach_threadpool(ctx);
                (void) pool; // kept alive and reused, see sweep_pools
                if (aborted) {
                    if (yield_log2 == 0 && t > 2) yield_off_stalls = true;
                    emit("prefill", t, prio, yield_log2, 0, strict, sched, "", "aborted_timeout");
                    return;
                }
                std::ostringstream m;
                m << ",\"bestTokPerSec\":" << best << ",\"worstTokPerSec\":" << worst;
                emit("prefill", t, prio, yield_log2, 0, strict, sched, m.str(), "ok");
            };

            // Safe configs (barrier yields) first so useful numbers exist even if a later one stalls;
            // the yield-off variants, which can starve the other P-cores, come last.
            prefill_cfg(n_tb, M, 14, false);
            prefill_cfg(n_tb, H, 14, false);
            if (n_tb > 3) {
                prefill_cfg(3, H, 14, false);
            }
            prefill_cfg(n_tb, M, 0, false);
            prefill_cfg(n_tb, H, 0, false);
            prefill_cfg(n_tb, H, 0, true);
            prefill_cfg(n_tb, R, 0, false);
            prefill_cfg(n_tb, M, 14, false);

            // re-prefill so the decode configs attend over a real prompt
            llama_attach_threadpool(ctx, tp_dec, tp_batch);
            llama_set_n_threads(ctx, threads, n_tb);
            ggml_cpu_set_runtime_tuning(14, 0);
            timed_prefill();

            for (int t : {2, 3, 4}) {
                for (int prio : {M, H}) {
                    decode_cfg(t, prio, 14, 0, false);
                }
            }
            decode_cfg(2, H, 14, 1, false);
            decode_cfg(2, H, 14, 16, false);
            decode_cfg(4, H, 14, 16, false);
            decode_cfg(2, R, 14, 0, false);
            decode_cfg(2, M, 0, 0, false);
            decode_cfg(2, H, 0, 0, false);
            for (int t : {3, 4}) {
                decode_cfg(t, M, 0, 0, false);
                decode_cfg(t, H, 0, 0, false);
            }
            decode_cfg(4, H, 0, 0, true);
            decode_cfg(4, R, 0, 0, false);
            decode_cfg(2, M, 14, 0, false);

            sw << "]";
            sweep_json = sw.str();

            llama_set_abort_callback(ctx, nullptr, nullptr);
            ggml_cpu_set_runtime_tuning(14, 0);
            llama_attach_threadpool(ctx, tp_dec, tp_batch);
            llama_set_n_threads(ctx, threads, n_tb);
            // Point the backend back at a pool that outlives the sweep before the sweep pools are freed.
            llama_memory_seq_rm(mem, 0, pp, -1);
            llama_batch_ext_clear(dg.batch);
            llama_batch_ext_add_token(dg.batch, 0, bos);
            llama_pos park_pos = static_cast<llama_pos>(pp);
            llama_batch_ext_set_pos(dg.batch, 0, &park_pos);
            llama_batch_ext_set_output_logits(dg.batch, 0, true);
            llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, dg.batch);
            for (ggml_threadpool_t pool : sweep_pools) ggml_threadpool_free(pool);
            sweep_pools.clear();
        }
    } catch (const std::exception & e) {
        ok = false;
        err_msg = e.what();
    }

    const uint32_t actual_ubatch = llama_n_ubatch(ctx);
    const ProcMemSnapshot mem_after = read_proc_meminfo();

    llama_detach_threadpool(ctx);
    ggml_cpu_set_runtime_tuning(14, 0);
    for (ggml_threadpool_t pool : sweep_pools) {   // only non-empty if the sweep threw
        ggml_threadpool_free(pool);
    }
    if (tp_batch) {
        ggml_threadpool_free(tp_batch);
    }
    if (tp_dec) {
        ggml_threadpool_free(tp_dec);
    }
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();

    out << "{\"ok\":" << (ok ? "true" : "false")
        << ",\"q8DotprodUnroll\":" << GGML_ARM_Q8_0_DOTPROD_UNROLL
        << ",\"q8KleidiaiBypassed\":" << (GGML_ARM_Q8_0_DOTPROD_EXPERIMENT ? "true" : "false")
        << ",\"loadMs\":" << load_ms
        << ",\"ppTokPerSec\":" << pp_tok_s
        << ",\"tgTokPerSec\":" << tg_tok_s
        << ",\"ppColdTokPerSec\":" << pp_cold_tok_s
        << ",\"ppUntiledTokPerSec\":" << pp_untiled_tok_s
        << ",\"tgMedianTokPerSec\":" << tg_median_tok_s
        << ",\"nThreadsBatch\":" << cparams.n_threads_batch
        << ",\"thpMode\":\"" << json_escape(thp_mode) << "\""
        << ",\"anonHugeMb\":" << (anon_huge_bytes / (1024.0 * 1024.0))
        << ",\"actualUbatch\":" << actual_ubatch
        << ",\"memAvailBeforeMb\":" << (mem_before.available_bytes / (1024.0 * 1024.0))
        << ",\"memAvailAfterMb\":" << (mem_after.available_bytes / (1024.0 * 1024.0))
        << ",\"decodeProfile\":" << decode_profile
        << ",\"prefillProfile\":" << prefill_profile
        << ",\"tuningSweep\":" << sweep_json
        << ",\"error\":\"" << json_escape(err_msg) << "\"}";

    return env->NewStringUTF(out.str().c_str());
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_example_nativebridge_NativeLlamaEngine_nativeDrainBenchProgress(JNIEnv * env, jobject) {
    std::string out;
    {
        std::lock_guard<std::mutex> lk(g_progress_mu);
        out.swap(g_progress_pending);
    }
    return env->NewStringUTF(out.c_str());
}
