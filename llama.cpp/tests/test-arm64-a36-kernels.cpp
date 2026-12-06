#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-feats.h"
#include "ggml-quants.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

#define CHECK_TRUE(cond, msg)                                                              \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));         \
            std::abort();                                                                  \
        }                                                                                  \
    } while (0)

namespace {

float make_val(size_t idx, float scale = 0.03125f) {
    // Deterministic mixed-sign pattern avoiding periodic cancellation
    const int64_t centered = static_cast<int64_t>((idx * 73u + 19u) % 97u) - 48;
    return static_cast<float>(centered) * scale;
}

struct GgmlCtxGuard {
    ggml_context * ctx = nullptr;
    explicit GgmlCtxGuard(size_t mem_bytes, bool no_alloc = false) {
        ggml_init_params params = {
            /*.mem_size   =*/ mem_bytes,
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ no_alloc,
        };
        ctx = ggml_init(params);
        CHECK_TRUE(ctx != nullptr, "ggml_init failed");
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
        CHECK_TRUE(backend != nullptr, "ggml_backend_cpu_init failed");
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
    CHECK_TRUE(st == GGML_STATUS_SUCCESS, "ggml_graph_compute failed");
}

void test_arm_topo_and_feats() {
    ggml_cpu_init();

#if defined(__aarch64__) || defined(_M_ARM64)
    const ggml_feats_arch64_runtime_t rt = ggml_feats_get_arch64_runtime();
    CHECK_TRUE(ggml_cpu_has_neon() != 0, "AArch64 must report NEON");
    CHECK_TRUE((ggml_cpu_has_dotprod() != 0) == rt.has_dotprod, "dotprod runtime consistency mismatch");
    CHECK_TRUE((ggml_cpu_has_fp16_va() != 0) == rt.has_fp16, "fp16 runtime consistency mismatch");
    CHECK_TRUE((ggml_cpu_has_matmul_int8() != 0) == rt.has_i8mm, "i8mm runtime consistency mismatch");

#if defined(__linux__)
    const ggml_arm_topo_info_t topo = ggml_arm_get_topo_info();
    if (topo.n_total > 0) {
        CHECK_TRUE(topo.n_p_cores > 0 && topo.n_p_cores <= topo.n_total, "invalid P-core count");
        CHECK_TRUE(topo.n_p_cores + topo.n_e_cores == topo.n_total, "P+E core sum mismatch");
        int masked = 0;
        for (int i = 0; i < GGML_ARM_MAX_TOPO_CPUS; ++i) {
            if (topo.p_core_mask[i]) {
                ++masked;
            }
        }
        CHECK_TRUE(masked == topo.n_p_cores, "p_core_mask count mismatch");
    }
    std::printf("[PASS] test_arm_topo_and_feats (aarch64 total=%d p=%d e=%d dotprod=%d fp16=%d i8mm=%d)\n",
                topo.n_total, topo.n_p_cores, topo.n_e_cores,
                rt.has_dotprod ? 1 : 0, rt.has_fp16 ? 1 : 0, rt.has_i8mm ? 1 : 0);
#else
    std::printf("[PASS] test_arm_topo_and_feats (aarch64 non-linux dotprod=%d fp16=%d)\n",
                rt.has_dotprod ? 1 : 0, rt.has_fp16 ? 1 : 0);
#endif
#else
    std::printf("[PASS] test_arm_topo_and_feats (non-aarch64 host neon=%d dotprod=%d fp16=%d)\n",
                ggml_cpu_has_neon(), ggml_cpu_has_dotprod(), ggml_cpu_has_fp16_va());
#endif
}

void test_meminfo_reporting() {
    ggml_backend_reg_t reg = ggml_backend_cpu_reg();
    CHECK_TRUE(reg != nullptr, "ggml_backend_cpu_reg null");
    CHECK_TRUE(ggml_backend_reg_dev_count(reg) >= 1, "no CPU backend device");
    ggml_backend_dev_t dev = ggml_backend_reg_dev_get(reg, 0);
    CHECK_TRUE(dev != nullptr, "CPU backend device null");
    CHECK_TRUE(ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU, "unexpected device type");

    size_t free_bytes = 0;
    size_t total_bytes = 0;
    ggml_backend_dev_memory(dev, &free_bytes, &total_bytes);

#if defined(__linux__)
    CHECK_TRUE(total_bytes > 0, "/proc/meminfo total_bytes should be > 0");
    CHECK_TRUE(free_bytes > 0 && free_bytes <= total_bytes, "/proc/meminfo free_bytes out of range");
#endif
    std::printf("[PASS] test_meminfo_reporting (free=%.1f MiB total=%.1f MiB)\n",
                free_bytes / (1024.0 * 1024.0), total_bytes / (1024.0 * 1024.0));
}

void test_threadpool_lifecycle() {
    struct ggml_threadpool_params tpp = ggml_threadpool_params_default(4);
    tpp.prio = GGML_SCHED_PRIO_MEDIUM;
    tpp.poll = 50;

    ggml_threadpool_t pool = ggml_threadpool_new(&tpp);
    CHECK_TRUE(pool != nullptr, "ggml_threadpool_new failed");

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

    run_graph_with_plan(gf, 4, pool);
    const float * out = ggml_get_data_f32(sum);
    for (int i = 0; i < n; ++i) {
        const float ref = pa[i] + pb[i];
        CHECK_TRUE(std::fabs(out[i] - ref) < 1e-5f, "threadpool pass 1 value mismatch");
    }

    ggml_threadpool_pause(pool);
    ggml_threadpool_resume(pool);

    // Mutate inputs and re-execute on the same resumed persistent pool
    for (int i = 0; i < n; ++i) {
        pa[i] += 1.0f;
        pb[i] -= 2.0f;
    }
    run_graph_with_plan(gf, 4, pool);
    for (int i = 0; i < n; ++i) {
        const float ref = pa[i] + pb[i];
        CHECK_TRUE(std::fabs(out[i] - ref) < 1e-5f, "threadpool pass 2 after resume mismatch");
    }

    ggml_threadpool_free(pool);
    std::printf("[PASS] test_threadpool_lifecycle (n_threads=4 pause/resume ok)\n");
}

void test_fp16_conversion_parity() {
    const int lengths[] = { 0, 1, 3, 7, 8, 15, 16, 17, 63, 64, 257 };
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
            CHECK_TRUE(h16[i] == ref16, "ggml_cpu_fp32_to_fp16 mismatch");
            CHECK_TRUE(std::fabs(dst[i] - ref32) == 0.0f, "ggml_cpu_fp16_to_fp32 mismatch");
        }
    }
    std::printf("[PASS] test_fp16_conversion_parity\n");
}

void test_vec_and_ops_parity() {
    CpuBackendGuard cpu(4);

    // 1. Elementwise F32 & F16 + reductions (sum, argmax including ties) across tail-rich sizes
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

        ggml_tensor * t_add = ggml_add(g.ctx, a32, b32);
        ggml_tensor * t_sub = ggml_sub(g.ctx, a32, b32);
        ggml_tensor * t_mul = ggml_mul(g.ctx, a32, b32);
        ggml_tensor * t_div = ggml_div(g.ctx, a32, b32);
        ggml_tensor * t_sum = ggml_sum(g.ctx, a32);

        ggml_tensor * t_add16 = ggml_add(g.ctx, c16, d16);
        ggml_tensor * t_mul16 = ggml_mul(g.ctx, c16, d16);

        // Argmax tie-break: ggml_vec_argmax_f32 updates on equality, so the highest tied index wins
        ggml_tensor * tie_src = ggml_new_tensor_1d(g.ctx, GGML_TYPE_F32, n);
        for (int i = 0; i < n; ++i) {
            ggml_get_data_f32(tie_src)[i] = -10.0f + 0.001f * static_cast<float>(i);
        }
        const int tie_first = std::min(n - 1, 5);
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
        CHECK_TRUE(ggml_backend_graph_compute(cpu.backend, gf) == GGML_STATUS_SUCCESS, "vec graph compute failed");

        double ref_sum = 0.0;
        for (int i = 0; i < n; ++i) {
            const float av = ggml_get_data_f32(a32)[i];
            const float bv = ggml_get_data_f32(b32)[i];
            ref_sum += static_cast<double>(av);

            CHECK_TRUE(std::fabs(ggml_get_data_f32(t_add)[i] - (av + bv)) < 1e-5f, "add_f32 mismatch");
            CHECK_TRUE(std::fabs(ggml_get_data_f32(t_sub)[i] - (av - bv)) < 1e-5f, "sub_f32 mismatch");
            CHECK_TRUE(std::fabs(ggml_get_data_f32(t_mul)[i] - (av * bv)) < 1e-5f, "mul_f32 mismatch");
            CHECK_TRUE(std::fabs(ggml_get_data_f32(t_div)[i] - (av / bv)) < 1e-4f, "div_f32 mismatch");

            const float c_f = ggml_fp16_to_fp32(reinterpret_cast<const ggml_fp16_t *>(c16->data)[i]);
            const float d_f = ggml_fp16_to_fp32(reinterpret_cast<const ggml_fp16_t *>(d16->data)[i]);
            const float add16_f = ggml_fp16_to_fp32(reinterpret_cast<const ggml_fp16_t *>(t_add16->data)[i]);
            const float mul16_f = ggml_fp16_to_fp32(reinterpret_cast<const ggml_fp16_t *>(t_mul16->data)[i]);
            CHECK_TRUE(std::fabs(add16_f - (c_f + d_f)) < 2e-2f, "add_f16 mismatch");
            CHECK_TRUE(std::fabs(mul16_f - (c_f * d_f)) < 2e-2f, "mul_f16 mismatch");
        }
        CHECK_TRUE(std::fabs(ggml_get_data_f32(t_sum)[0] - static_cast<float>(ref_sum)) < 1e-2f, "sum_f32 mismatch");
        CHECK_TRUE(ggml_get_i32_1d(t_argmax, 0) == tie_second, "argmax tie-break mismatch");
    }

    // 2. RMSNorm + SoftMax(F16 mask) + FlashAttention parity against double-precision scalar reference
    {
        const int d_k   = 64;
        const int n_q   = 5;
        const int n_kv  = 19;
        const int n_h   = 4;
        const int n_hkv = 2;
        const float scale = 1.0f / std::sqrt(static_cast<float>(d_k));

        GgmlCtxGuard g(16 * 1024 * 1024);

        // RMSNorm check
        ggml_tensor * rn_in  = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, 67, 4);
        for (int i = 0; i < 67 * 4; ++i) {
            ggml_get_data_f32(rn_in)[i] = make_val(static_cast<size_t>(i), 0.15f);
        }
        ggml_tensor * rn_out = ggml_rms_norm(g.ctx, rn_in, 1e-5f);

        // SoftMax with F16 mask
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

        // FlashAttention F32 Q + F16 K/V + F16 mask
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
        CHECK_TRUE(ggml_backend_graph_compute(cpu.backend, gf) == GGML_STATUS_SUCCESS, "ops graph compute failed");

        // Verify RMSNorm
        for (int r = 0; r < 4; ++r) {
            double ss = 0.0;
            for (int c = 0; c < 67; ++c) {
                const double x = ggml_get_data_f32(rn_in)[r * 67 + c];
                ss += x * x;
            }
            const double inv = 1.0 / std::sqrt(ss / 67.0 + 1e-5);
            for (int c = 0; c < 67; ++c) {
                const float ref = static_cast<float>(ggml_get_data_f32(rn_in)[r * 67 + c] * inv);
                CHECK_TRUE(std::fabs(ggml_get_data_f32(rn_out)[r * 67 + c] - ref) < 1e-4f, "rms_norm_f32 mismatch");
            }
        }

        // Verify SoftMax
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
                CHECK_TRUE(std::fabs(ggml_get_data_f32(sm_out)[r * n_kv + c] - ref) < 1e-4f, "soft_max_f32 mismatch");
            }
        }

        // Verify FlashAttention output shape [d_k, n_h, n_q] (ggml_flash_attn_ext permutes ne1/ne2)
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
                    CHECK_TRUE(std::fabs(got - static_cast<float>(acc)) < 2e-3f, "flash_attn_ext mismatch");
                }
            }
        }
    }

    std::printf("[PASS] test_vec_and_ops_parity (vec ops, argmax, rms_norm, soft_max, flash_attn_ext)\n");
}

void test_quant_and_mul_mat_parity() {
    ggml_cpu_init();
    CpuBackendGuard cpu(4);

    // 1. Direct activation-quantizer parity.
    // Q8_1 intentionally has no generic to_float hook, while Q8_K has neither
    // generic to_float nor from_float_ref hooks. Use the format-specific
    // reference/dequantization entry points for those activation formats.
    const enum ggml_type q_act_types[] = { GGML_TYPE_Q8_0, GGML_TYPE_Q8_1, GGML_TYPE_Q8_K };
    for (enum ggml_type qt : q_act_types) {
        const int n = 512;
        std::vector<float> src(n);
        for (int i = 0; i < n; ++i) {
            src[i] = make_val(static_cast<size_t>(i), 0.05f);
        }

        const struct ggml_type_traits * tt = ggml_get_type_traits(qt);
        const struct ggml_type_traits_cpu * ctt = ggml_get_type_traits_cpu(qt);
        CHECK_TRUE(tt != nullptr, "missing base type traits");
        CHECK_TRUE(ctt != nullptr && ctt->from_float != nullptr, "missing cpu quantize fn");

        const size_t nbytes = ggml_row_size(qt, n);
        std::vector<uint8_t> q_opt(nbytes, 0);
        std::vector<uint8_t> q_ref(nbytes, 0);
        ctt->from_float(src.data(), q_opt.data(), n);

        if (qt == GGML_TYPE_Q8_K) {
            quantize_row_q8_K_ref(src.data(), reinterpret_cast<block_q8_K *>(q_ref.data()), n);

            std::vector<float> dq_opt(n), dq_ref(n);
            dequantize_row_q8_K(reinterpret_cast<const block_q8_K *>(q_opt.data()), dq_opt.data(), n);
            dequantize_row_q8_K(reinterpret_cast<const block_q8_K *>(q_ref.data()), dq_ref.data(), n);

            double max_diff = 0.0;
            for (int i = 0; i < n; ++i) {
                max_diff = std::max(max_diff, static_cast<double>(std::fabs(dq_opt[i] - dq_ref[i])));
                CHECK_TRUE(std::fabs(dq_opt[i] - src[i]) < 0.08f, "q8_K dequant vs src error too large");
            }
            CHECK_TRUE(max_diff < 0.04, "q8_K optimized vs reference mismatch");
            continue;
        }

        CHECK_TRUE(tt->from_float_ref != nullptr, "missing reference quantizer");
        tt->from_float_ref(src.data(), q_ref.data(), n);

        if (qt == GGML_TYPE_Q8_1) {
            // Q8_1 is an intermediate dot-product format and deliberately has
            // no public generic dequantizer; compare its complete packed blocks.
            CHECK_TRUE(std::memcmp(q_opt.data(), q_ref.data(), nbytes) == 0,
                       "q8_1 optimized vs reference packed blocks mismatch");
            continue;
        }

        CHECK_TRUE(tt->to_float != nullptr, "missing generic dequantizer");
        std::vector<float> dq_opt(n), dq_ref(n);
        tt->to_float(q_opt.data(), dq_opt.data(), n);
        tt->to_float(q_ref.data(), dq_ref.data(), n);

        double max_diff = 0.0;
        for (int i = 0; i < n; ++i) {
            max_diff = std::max(max_diff, static_cast<double>(std::fabs(dq_opt[i] - dq_ref[i])));
            CHECK_TRUE(std::fabs(dq_opt[i] - src[i]) < 0.08f, "dequant vs src error too large");
        }
        CHECK_TRUE(max_diff < 0.04, "opt vs ref quantize_row mismatch");
    }

    // 2. ggml_mul_mat parity across F16, Q8_0, Q4_0, Q4_K, Q5_K, Q6_K
    const enum ggml_type w_types[] = {
        GGML_TYPE_F16,
        GGML_TYPE_Q8_0,
        GGML_TYPE_Q4_0,
        GGML_TYPE_Q4_K,
        GGML_TYPE_Q5_K,
        GGML_TYPE_Q6_K,
    };

    const int K_dims[] = { 256, 512 };
    const int N_cols[] = { 1, 7 }; // tests both GEMV (N=1) and GEMM (N=7)
    const int M_rows = 32;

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

                for (size_t i = 0; i < wf32.size(); ++i) {
                    wf32[i] = make_val(i + 3, 0.02f);
                }
                for (size_t i = 0; i < xf32.size(); ++i) {
                    xf32[i] = make_val(i + 17, 0.02f);
                }

                ggml_tensor * W = ggml_new_tensor_2d(g.ctx, wt, K, M_rows);
                ggml_tensor * X = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, K, N);
                std::memcpy(X->data, xf32.data(), xf32.size() * sizeof(float));

                ggml_quantize_chunk(wt, wf32.data(), W->data, 0, M_rows, K, nullptr);
                const struct ggml_type_traits * tt = ggml_get_type_traits(wt);
                tt->to_float(W->data, w_dq.data(), static_cast<int64_t>(M_rows) * K);

                ggml_tensor * Y = ggml_mul_mat(g.ctx, W, X);
                ggml_cgraph * gf = ggml_new_graph(g.ctx);
                ggml_build_forward_expand(gf, Y);
                CHECK_TRUE(ggml_backend_graph_compute(cpu.backend, gf) == GGML_STATUS_SUCCESS, "mul_mat compute failed");

                const float * got = ggml_get_data_f32(Y);
                double max_err = 0.0;
                for (int n = 0; n < N; ++n) {
                    for (int m = 0; m < M_rows; ++m) {
                        double ref = 0.0;
                        for (int k = 0; k < K; ++k) {
                            ref += static_cast<double>(w_dq[m * K + k]) * static_cast<double>(xf32[n * K + k]);
                        }
                        const double err = std::fabs(static_cast<double>(got[n * M_rows + m]) - ref);
                        max_err = std::max(max_err, err);
                    }
                }
                CHECK_TRUE(max_err < tol, "mul_mat output exceeded tolerance vs dequantized reference");
            }
        }
    }

    std::printf("[PASS] test_quant_and_mul_mat_parity (Q8_0/Q8_1/Q8_K quant + F16/Q8_0/Q4_0/Q4_K/Q5_K/Q6_K mul_mat)\n");
}

} // namespace

int main() {
    test_arm_topo_and_feats();
    test_meminfo_reporting();
    test_threadpool_lifecycle();
    test_fp16_conversion_parity();
    test_vec_and_ops_parity();
    test_quant_and_mul_mat_parity();
    std::printf("ALL ARM64 GALAXY A36 CPU TESTS PASSED\n");
    return 0;
}
