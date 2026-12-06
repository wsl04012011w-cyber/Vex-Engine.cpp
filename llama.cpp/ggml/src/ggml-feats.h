#pragma once

#if defined(__aarch64__) || defined(_M_ARM64)

#if defined(__linux__)
#include <ctype.h>
#include <sched.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/auxv.h>
#include <sys/prctl.h>
#include <sys/stat.h>

#if !defined(HWCAP2_SVE2)
#define HWCAP2_SVE2 (1ULL << 1)
#endif

#if !defined(HWCAP_FPHP)
#define HWCAP_FPHP (1 << 9)
#endif

#if !defined(HWCAP_ASIMDHP)
#define HWCAP_ASIMDHP (1 << 10)
#endif

#if !defined(HWCAP2_I8MM)
#define HWCAP2_I8MM (1ULL << 13)
#endif

#if !defined(HWCAP2_SVEI8MM)
#define HWCAP2_SVEI8MM (1ULL << 9)
#endif

#if !defined(HWCAP_ASIMDDP)
#define HWCAP_ASIMDDP (1 << 20)
#endif

#if !defined(HWCAP_SVE)
#define HWCAP_SVE (1 << 22)
#endif

#if !defined(HWCAP2_SME)
#define HWCAP2_SME (1ULL << 23)
#endif

#if !defined(HWCAP2_SME2)
#define HWCAP2_SME2 (1ULL << 37)
#endif

#if !defined(PR_SVE_GET_VL)
#define PR_SVE_GET_VL 51
#endif

#if !defined(PR_SVE_VL_LEN_MASK)
#define PR_SVE_VL_LEN_MASK 0xffff
#endif

#elif defined(__APPLE__)
#include <sys/sysctl.h>
#elif defined(_WIN32)
#include <windows.h>

#if !defined(PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE)
#define PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE 43
#endif

#if !defined(PF_ARM_SVE_INSTRUCTIONS_AVAILABLE)
#define PF_ARM_SVE_INSTRUCTIONS_AVAILABLE 46
#endif

#if !defined(PF_ARM_SVE2_INSTRUCTIONS_AVAILABLE)
#define PF_ARM_SVE2_INSTRUCTIONS_AVAILABLE 47
#endif

#if !defined(PF_ARM_SVE_I8MM_INSTRUCTIONS_AVAILABLE)
#define PF_ARM_SVE_I8MM_INSTRUCTIONS_AVAILABLE 57
#endif

#if !defined(PF_ARM_V82_I8MM_INSTRUCTIONS_AVAILABLE)
#define PF_ARM_V82_I8MM_INSTRUCTIONS_AVAILABLE 66
#endif

#if !defined(PF_ARM_V82_FP16_INSTRUCTIONS_AVAILABLE)
#define PF_ARM_V82_FP16_INSTRUCTIONS_AVAILABLE 67
#endif

#if !defined(PF_ARM_SME_INSTRUCTIONS_AVAILABLE)
#define PF_ARM_SME_INSTRUCTIONS_AVAILABLE 70
#endif

#if !defined(PF_ARM_SME2_INSTRUCTIONS_AVAILABLE)
#define PF_ARM_SME2_INSTRUCTIONS_AVAILABLE 71
#endif

#endif

typedef struct ggml_feats_arch64_runtime {
    bool has_dotprod;
    bool has_fp16;
    bool has_sve;
    bool has_sve2;
    bool has_i8mm;
    bool has_svei8mm;
    bool has_sme;
    bool has_sme2;
    int sve_cnt;
} ggml_feats_arch64_runtime_t;

#define GGML_ARM_MAX_TOPO_CPUS 64

typedef struct ggml_arm_topo_info {
    int32_t n_total;
    int32_t n_p_cores;
    int32_t n_e_cores;
    bool    is_heterogeneous;
    bool    p_core_mask[GGML_ARM_MAX_TOPO_CPUS];
} ggml_arm_topo_info_t;

#if defined(__linux__)

static inline bool ggml_feats_token_present(const char * line, const char * tok) {
    const size_t tlen = strlen(tok);
    const char * p = line;
    while ((p = strstr(p, tok)) != NULL) {
        const bool left_ok  = (p == line) || isspace((unsigned char)p[-1]) || p[-1] == ':';
        const bool right_ok = (p[tlen] == '\0') || isspace((unsigned char)p[tlen]);
        if (left_ok && right_ok) {
            return true;
        }
        p += tlen;
    }
    return false;
}

static inline bool ggml_arm_read_u64_sysfs(const char * path, uint64_t * out) {
    FILE * f = fopen(path, "r");
    if (!f) {
        return false;
    }
    char buf[128];
    bool ok = false;
    if (fgets(buf, sizeof(buf), f) != NULL) {
        char * endp = NULL;
        unsigned long long v = strtoull(buf, &endp, 0);
        if (endp != buf) {
            *out = (uint64_t)v;
            ok = true;
        }
    }
    fclose(f);
    return ok;
}

static inline bool ggml_arm_is_big_part(uint32_t part) {
    switch (part) {
        case 0xd07: // Cortex-A57
        case 0xd08: // Cortex-A72
        case 0xd09: // Cortex-A73
        case 0xd0a: // Cortex-A75
        case 0xd0b: // Cortex-A76
        case 0xd0c: // Neoverse-N1
        case 0xd0d: // Cortex-A77
        case 0xd40: // Neoverse-V1
        case 0xd41: // Cortex-A78
        case 0xd42: // Cortex-A78AE
        case 0xd44: // Cortex-X1
        case 0xd47: // Cortex-A710
        case 0xd48: // Cortex-X2
        case 0xd49: // Neoverse-N2
        case 0xd4b: // Cortex-A78C
        case 0xd4d: // Cortex-A715
        case 0xd4e: // Cortex-X3
        case 0xd4f: // Neoverse-V2
        case 0xd81: // Cortex-A720
        case 0xd82: // Cortex-X4
        case 0xd85: // Cortex-X925
        case 0xd87: // Cortex-A725
            return true;
        default:
            return false;
    }
}

static inline ggml_arm_topo_info_t ggml_arm_get_topo_info(void) {
    ggml_arm_topo_info_t info;
    memset(&info, 0, sizeof(info));

    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    const bool has_affinity = (sched_getaffinity(0, sizeof(allowed), &allowed) == 0);

    bool     present[GGML_ARM_MAX_TOPO_CPUS];
    uint64_t max_freq[GGML_ARM_MAX_TOPO_CPUS];
    uint64_t capacity[GGML_ARM_MAX_TOPO_CPUS];
    uint32_t cpu_part[GGML_ARM_MAX_TOPO_CPUS];
    bool     has_part[GGML_ARM_MAX_TOPO_CPUS];

    memset(present,  0, sizeof(present));
    memset(max_freq, 0, sizeof(max_freq));
    memset(capacity, 0, sizeof(capacity));
    memset(cpu_part, 0, sizeof(cpu_part));
    memset(has_part, 0, sizeof(has_part));

    int32_t n_cpus = 0;
    for (int i = 0; i < GGML_ARM_MAX_TOPO_CPUS; ++i) {
        char path[128];
        struct stat st;
        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d", i);
        if (stat(path, &st) != 0) {
            break;
        }
        uint64_t online = 1;
        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/online", i);
        if (ggml_arm_read_u64_sysfs(path, &online) && online == 0) {
            continue;
        }
        if (has_affinity && !CPU_ISSET(i, &allowed)) {
            continue;
        }
        present[i] = true;
        ++n_cpus;

        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", i);
        ggml_arm_read_u64_sysfs(path, &max_freq[i]);

        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cpu_capacity", i);
        ggml_arm_read_u64_sysfs(path, &capacity[i]);

        uint64_t midr = 0;
        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/regs/identification/midr_el1", i);
        if (ggml_arm_read_u64_sysfs(path, &midr)) {
            cpu_part[i] = (uint32_t)((midr >> 4) & 0xfffu);
            has_part[i] = true;
        }
    }

    if (n_cpus == 0) {
        return info;
    }

    // Fallback parse of /proc/cpuinfo "CPU part" if midr_el1 sysfs is restricted
    {
        FILE * f = fopen("/proc/cpuinfo", "r");
        if (f) {
            char line[512];
            int cur_cpu = -1;
            while (fgets(line, sizeof(line), f)) {
                if (strncmp(line, "processor", 9) == 0) {
                    const char * colon = strchr(line, ':');
                    cur_cpu = colon ? atoi(colon + 1) : -1;
                } else if (cur_cpu >= 0 && cur_cpu < GGML_ARM_MAX_TOPO_CPUS &&
                           !has_part[cur_cpu] && strncmp(line, "CPU part", 8) == 0) {
                    const char * colon = strchr(line, ':');
                    if (colon) {
                        cpu_part[cur_cpu] = (uint32_t)strtoul(colon + 1, NULL, 0);
                        has_part[cur_cpu] = true;
                    }
                }
            }
            fclose(f);
        }
    }

    info.n_total = n_cpus;

    uint64_t top_freq = 0;
    uint64_t min_freq = UINT64_MAX;
    uint64_t top_cap  = 0;
    uint64_t min_cap  = UINT64_MAX;
    int      freq_cnt = 0;
    int      cap_cnt  = 0;
    int      big_part_cnt   = 0;
    int      small_part_cnt = 0;

    for (int i = 0; i < GGML_ARM_MAX_TOPO_CPUS; ++i) {
        if (!present[i]) {
            continue;
        }
        if (max_freq[i] > 0) {
            if (max_freq[i] > top_freq) top_freq = max_freq[i];
            if (max_freq[i] < min_freq) min_freq = max_freq[i];
            ++freq_cnt;
        }
        if (capacity[i] > 0) {
            if (capacity[i] > top_cap) top_cap = capacity[i];
            if (capacity[i] < min_cap) min_cap = capacity[i];
            ++cap_cnt;
        }
        if (has_part[i]) {
            if (ggml_arm_is_big_part(cpu_part[i])) {
                ++big_part_cnt;
            } else {
                ++small_part_cnt;
            }
        }
    }

    bool tier_decided = false;
    // Prefer EAS cpu_capacity + max_freq classification when heterogeneous
    if (cap_cnt == n_cpus && top_cap > 0 && min_cap * 100 < top_cap * 85) {
        for (int i = 0; i < GGML_ARM_MAX_TOPO_CPUS; ++i) {
            if (present[i] && capacity[i] * 100 >= top_cap * 80) {
                info.p_core_mask[i] = true;
                ++info.n_p_cores;
            }
        }
        tier_decided = true;
    } else if (freq_cnt == n_cpus && top_freq > 0 && min_freq * 100 < top_freq * 88) {
        for (int i = 0; i < GGML_ARM_MAX_TOPO_CPUS; ++i) {
            if (present[i] && max_freq[i] * 100 >= top_freq * 85) {
                info.p_core_mask[i] = true;
                ++info.n_p_cores;
            }
        }
        tier_decided = true;
    } else if (big_part_cnt > 0 && small_part_cnt > 0) {
        for (int i = 0; i < GGML_ARM_MAX_TOPO_CPUS; ++i) {
            if (present[i] && has_part[i] && ggml_arm_is_big_part(cpu_part[i])) {
                info.p_core_mask[i] = true;
                ++info.n_p_cores;
            }
        }
        tier_decided = true;
    }

    if (!tier_decided || info.n_p_cores == 0 || info.n_p_cores == info.n_total) {
        info.n_p_cores        = info.n_total;
        info.n_e_cores        = 0;
        info.is_heterogeneous = false;
        for (int i = 0; i < GGML_ARM_MAX_TOPO_CPUS; ++i) {
            info.p_core_mask[i] = present[i];
        }
    } else {
        info.n_e_cores        = info.n_total - info.n_p_cores;
        info.is_heterogeneous = true;
    }

    return info;
}

#endif // defined(__linux__)

static inline ggml_feats_arch64_runtime_t ggml_feats_get_arch64_runtime(void) {
    ggml_feats_arch64_runtime_t runtime_feat = { 0 };

#if defined(__linux__)
    const unsigned long hwcap  = getauxval(AT_HWCAP);
    const unsigned long hwcap2 = getauxval(AT_HWCAP2);

    runtime_feat.has_dotprod = !!(hwcap & HWCAP_ASIMDDP);
    runtime_feat.has_fp16    = !!(hwcap & HWCAP_FPHP) && !!(hwcap & HWCAP_ASIMDHP);
    runtime_feat.has_sve     = !!(hwcap & HWCAP_SVE);
    runtime_feat.has_sve2    = !!(hwcap2 & HWCAP2_SVE2);
    runtime_feat.has_i8mm    = !!(hwcap2 & HWCAP2_I8MM);
    runtime_feat.has_svei8mm = !!(hwcap2 & HWCAP2_SVEI8MM);
    runtime_feat.has_sme     = !!(hwcap2 & HWCAP2_SME);
    runtime_feat.has_sme2    = !!(hwcap2 & HWCAP2_SME2);

    // Intersect per-core /proc/cpuinfo Features across all active CPUs in current affinity
    // so heterogeneous big.LITTLE cores never cause SIGILL if one cluster lacks an optional ISA.
    FILE * f = fopen("/proc/cpuinfo", "r");
    if (f) {
        cpu_set_t allowed;
        CPU_ZERO(&allowed);
        const bool has_affinity = (sched_getaffinity(0, sizeof(allowed), &allowed) == 0);

        char line[1024];
        int  cur_cpu = -1;
        int  inspected_cores = 0;

        bool all_dotprod = true;
        bool all_fp16    = true;
        bool all_i8mm    = true;
        bool all_sve     = true;
        bool all_sve2    = true;
        bool all_svei8mm = true;
        bool all_sme     = true;
        bool all_sme2    = true;

        while (fgets(line, sizeof(line), f)) {
            if (strncmp(line, "processor", 9) == 0) {
                const char * colon = strchr(line, ':');
                cur_cpu = colon ? atoi(colon + 1) : -1;
            } else if (strncmp(line, "Features", 8) == 0) {
                if (has_affinity && cur_cpu >= 0 && cur_cpu < CPU_SETSIZE && !CPU_ISSET(cur_cpu, &allowed)) {
                    continue;
                }
                const char * colon = strchr(line, ':');
                const char * feat_str = colon ? (colon + 1) : line;
                ++inspected_cores;

                all_dotprod = all_dotprod && ggml_feats_token_present(feat_str, "asimddp");
                all_fp16    = all_fp16    && ggml_feats_token_present(feat_str, "fphp") && ggml_feats_token_present(feat_str, "asimdhp");
                all_i8mm    = all_i8mm    && ggml_feats_token_present(feat_str, "i8mm");
                all_sve     = all_sve     && ggml_feats_token_present(feat_str, "sve");
                all_sve2    = all_sve2    && ggml_feats_token_present(feat_str, "sve2");
                all_svei8mm = all_svei8mm && ggml_feats_token_present(feat_str, "svei8mm");
                all_sme     = all_sme     && ggml_feats_token_present(feat_str, "sme");
                all_sme2    = all_sme2    && ggml_feats_token_present(feat_str, "sme2");
            }
        }
        fclose(f);

        if (inspected_cores > 0) {
            runtime_feat.has_dotprod = runtime_feat.has_dotprod && all_dotprod;
            runtime_feat.has_fp16    = runtime_feat.has_fp16    && all_fp16;
            runtime_feat.has_i8mm    = runtime_feat.has_i8mm    && all_i8mm;
            runtime_feat.has_sve     = runtime_feat.has_sve     && all_sve;
            runtime_feat.has_sve2    = runtime_feat.has_sve2    && all_sve2;
            runtime_feat.has_svei8mm = runtime_feat.has_svei8mm && all_svei8mm;
            runtime_feat.has_sme     = runtime_feat.has_sme     && all_sme;
            runtime_feat.has_sme2    = runtime_feat.has_sme2    && all_sme2;
        }
    }

    if (runtime_feat.has_sve) {
        const int vl = prctl(PR_SVE_GET_VL);
        if (vl >= 0) {
            runtime_feat.sve_cnt = vl & PR_SVE_VL_LEN_MASK;
        }
    }
#elif defined(__APPLE__)
    int oldp = 0;
    size_t size = sizeof(oldp);

    if (sysctlbyname("hw.optional.arm.FEAT_DotProd", &oldp, &size, nullptr, 0) == 0) {
        runtime_feat.has_dotprod = static_cast<bool>(oldp);
    }

    if (sysctlbyname("hw.optional.arm.FEAT_FP16", &oldp, &size, nullptr, 0) == 0) {
        runtime_feat.has_fp16 = static_cast<bool>(oldp);
    }

    if (sysctlbyname("hw.optional.arm.FEAT_SVE", &oldp, &size, nullptr, 0) == 0) {
        runtime_feat.has_sve = static_cast<bool>(oldp);
    }

    if (sysctlbyname("hw.optional.arm.FEAT_SVE2", &oldp, &size, nullptr, 0) == 0) {
        runtime_feat.has_sve2 = static_cast<bool>(oldp);
    }

    if (sysctlbyname("hw.optional.arm.FEAT_I8MM", &oldp, &size, nullptr, 0) == 0) {
        runtime_feat.has_i8mm = static_cast<bool>(oldp);
    }

    if (sysctlbyname("hw.optional.arm.FEAT_SME", &oldp, &size, nullptr, 0) == 0) {
        runtime_feat.has_sme = static_cast<bool>(oldp);
    }

    if (sysctlbyname("hw.optional.arm.FEAT_SME2", &oldp, &size, nullptr, 0) == 0) {
        runtime_feat.has_sme2 = static_cast<bool>(oldp);
    }

    // Apple does not support userspace non-streaming SVE; keep SVE vector length unknown.
    runtime_feat.sve_cnt = 0;
#elif defined (_WIN32)
    runtime_feat.has_dotprod = IsProcessorFeaturePresent(PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE) != 0;
    runtime_feat.has_fp16    = IsProcessorFeaturePresent(PF_ARM_V82_FP16_INSTRUCTIONS_AVAILABLE) != 0;
    runtime_feat.has_sve     = IsProcessorFeaturePresent(PF_ARM_SVE_INSTRUCTIONS_AVAILABLE) != 0;
    runtime_feat.has_sve2    = IsProcessorFeaturePresent(PF_ARM_SVE2_INSTRUCTIONS_AVAILABLE) != 0;
    runtime_feat.has_i8mm    = IsProcessorFeaturePresent(PF_ARM_V82_I8MM_INSTRUCTIONS_AVAILABLE) != 0;
    runtime_feat.has_svei8mm = IsProcessorFeaturePresent(PF_ARM_SVE_I8MM_INSTRUCTIONS_AVAILABLE) != 0;
    runtime_feat.has_sme     = IsProcessorFeaturePresent(PF_ARM_SME_INSTRUCTIONS_AVAILABLE) != 0;
    runtime_feat.has_sme2    = IsProcessorFeaturePresent(PF_ARM_SME2_INSTRUCTIONS_AVAILABLE) != 0;

    // Windows exposes SVE feature presence, but not the runtime SVE vector length here.
    runtime_feat.sve_cnt = 0;
#endif

    return runtime_feat;
}

#endif // defined(__aarch64__) || defined(_M_ARM64)
