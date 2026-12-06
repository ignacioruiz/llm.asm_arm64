/*
 * aarch64/tests/test_phase3_stress.c — Phase 3 Thread Pool & NUMA/CPU Stress Suite.
 *
 * Covers:
 *   1. 10 consecutive tp_init(8) -> tp_matmul_q8_0(M in {0,1,7,16,17,63,64,255})
 *      -> tp_shutdown() cycles verifying:
 *        - actual returned thread count == 8
 *        - bit-exact outputs vs 1-thread reference (both exact & fast modes,
 *          and guard sentinels untouched, including M == 0)
 *        - 0 VMA / anonymous-mapping leaks in /proc/self/maps
 *        - 0 AAPCS64 callee-saved register clobbers
 *   2. Pool re-init without explicit shutdown (tp_init(4) -> tp_init(8) -> tp_shutdown)
 *      and clamping bounds (tp_init(0) -> 1, tp_init(1000) -> 64) with 0 VMA leaks.
 *   3. sys_parse_nodelist exhaustive edge-case unit tests ("0\n", "0-1\n",
 *      "0,2-3\n", "0-63\n", clamping, inverted ranges, invalid syntax, NULL,
 *      and 64-bit overflow saturation).
 *   4. sys_usable_cpus() / tp_hal_usable_cpus() consistency and sys_numa_interleave()
 *      / sys_numa_default() sanity.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "abi_trampoline.h"

extern void matmul_set_fp16(void);
extern void matmul_set_fast(void);
extern void tp_init(void);
extern void tp_shutdown(void);
extern void tp_matmul_q8_0(void);
extern void tp_hal_usable_cpus(void);
extern void sys_usable_cpus(void);
extern void sys_parse_nodelist(void);
extern void sys_numa_interleave(void);
extern void sys_numa_default(void);

static int g_pass = 0;
static int g_fail = 0;

static void report(const char *name, int ok, const char *detail) {
    if (ok) {
        printf("[PASS] %-48s %s\n", name, detail ? detail : "");
        g_pass++;
    } else {
        printf("[FAIL] %-48s %s\n", name, detail ? detail : "");
        g_fail++;
    }
    fflush(stdout);
}

static uint64_t call_abi(void *fn, uint64_t a0, uint64_t a1, uint64_t a2,
                         uint64_t a3, uint64_t a4, uint64_t *clob_out) {
    abi_call_t c;
    memset(&c, 0, sizeof(c));
    c.fn = fn;
    c.x[0] = a0;
    c.x[1] = a1;
    c.x[2] = a2;
    c.x[3] = a3;
    c.x[4] = a4;
    abi_trampoline(&c);
    if (clob_out) {
        *clob_out |= ((uint64_t)c.gpr_clob | ((uint64_t)c.fpr_clob << 32));
    }
    return c.ret_x0;
}

static uint16_t f32_to_f16(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    uint32_t rem = mant & 0x1FFFu;
    uint32_t hmant = mant >> 13;
    if (rem > 0x1000u || (rem == 0x1000u && (hmant & 1u))) {
        hmant++;
        if (hmant == 0x400u) {
            hmant = 0;
            exp++;
            if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
        }
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | hmant);
}

/* Count total VMAs and 64 KiB anonymous rw-p VMAs (worker stacks) in /proc/self/maps. */
typedef struct {
    int total_vmas;
    int anon_64k_vmas;
} vma_stats_t;

static vma_stats_t read_vma_stats(void) {
    vma_stats_t st = {0, 0};
    FILE *f = fopen("/proc/self/maps", "r");
    if (!f) return st;
    char line[512];
    while (fgets(line, sizeof(line), f)) {
        st.total_vmas++;
        unsigned long long lo = 0, hi = 0;
        char perms[8] = {0};
        unsigned long long off = 0;
        unsigned int dev_maj = 0, dev_min = 0;
        unsigned long long inode = 0;
        char path[128] = {0};
        int n = sscanf(line, "%llx-%llx %7s %llx %x:%x %llu %127s",
                       &lo, &hi, perms, &off, &dev_maj, &dev_min, &inode, path);
        if (n >= 7 && inode == 0 && path[0] == '\0' && strcmp(perms, "rw-p") == 0) {
            if ((hi - lo) == 65536ULL) {
                st.anon_64k_vmas++;
            }
        }
    }
    fclose(f);
    return st;
}

static void test_sys_parse_nodelist(void) {
    struct {
        const char *label;
        const char *input;
        uint64_t expected;
    } cases[] = {
        { "single node \"0\\n\"",            "0\n",                                0x1ULL },
        { "range \"0-1\\n\"",                "0-1\n",                              0x3ULL },
        { "mixed \"0,2-3\\n\"",              "0,2-3\n",                            0xDULL },
        { "full 64 nodes \"0-63\\n\"",       "0-63\n",                             0xFFFFFFFFFFFFFFFFULL },
        { "top bit \"63\\n\"",               "63\n",                               (1ULL << 63) },
        { "endpoints \"0,63\\n\"",           "0,63\n",                             1ULL | (1ULL << 63) },
        { "whitespace \" 0 , 2-3 \\t\\n\"",  " 0 , 2-3 \t\n",                      0xDULL },
        { "clamp hi \"62-100\\n\"",          "62-100\n",                           (1ULL << 62) | (1ULL << 63) },
        { "oob node \"64\\n\"",              "64\n",                               0ULL },
        { "oob range \"64-127\\n\"",         "64-127\n",                           0ULL },
        { "inverted range \"3-1\\n\"",       "3-1\n",                              0ULL },
        { "skip invalid \"0,3-1,5\\n\"",     "0,3-1,5\n",                          (1ULL << 0) | (1ULL << 5) },
        { "empty \"\"",                      "",                                   0ULL },
        { "newline only \"\\n\"",            "\n",                                 0ULL },
        { "NULL ptr",                        NULL,                                 0ULL },
        { "negative \"-1\\n\"",              "-1\n",                               0ULL },
        { "alpha \"abc\\n\"",                "abc\n",                              0ULL },
        { "dangling dash \"1-\\n\"",         "1-\n",                               0ULL },
        { "valid then dangling \"0,1-\\n\"", "0,1-\n",                             0x1ULL },
        { "double dash \"0-1-2\\n\"",        "0-1-2\n",                            0x3ULL },
        { "u64 max single",                  "18446744073709551615\n",             0ULL },
        { "u64 max+1 overflow single",       "18446744073709551616\n",             0ULL },
        { "huge overflow single",            "999999999999999999999999999999\n",   0ULL },
        { "0 to huge overflow range",        "0-999999999999999999999999999999\n", 0xFFFFFFFFFFFFFFFFULL },
    };

    size_t n = sizeof(cases) / sizeof(cases[0]);
    int bad = 0;
    uint64_t clob = 0;
    char first_err[256] = {0};

    for (size_t i = 0; i < n; i++) {
        uint64_t got = call_abi((void *)sys_parse_nodelist,
                                (uint64_t)(uintptr_t)cases[i].input,
                                0, 0, 0, 0, &clob);
        if (got != cases[i].expected) {
            if (!bad) {
                snprintf(first_err, sizeof(first_err),
                         "%s: got=0x%llx exp=0x%llx",
                         cases[i].label,
                         (unsigned long long)got,
                         (unsigned long long)cases[i].expected);
            }
            bad++;
        }
    }
    char detail[256];
    if (bad == 0 && clob == 0) {
        snprintf(detail, sizeof(detail), "%zu/%zu cases exact, ABI clean", n, n);
    } else {
        snprintf(detail, sizeof(detail), "bad=%d clob=0x%llx (%s)",
                 bad, (unsigned long long)clob, first_err);
    }
    report("sys_parse_nodelist edge cases", bad == 0 && clob == 0, detail);
}

static void test_usable_cpus_and_numa(void) {
    uint64_t clob = 0;
    uint64_t u_sys = call_abi((void *)sys_usable_cpus, 0, 0, 0, 0, 0, &clob);
    uint64_t u_hal = call_abi((void *)tp_hal_usable_cpus, 0, 0, 0, 0, 0, &clob);
    int64_t numa_rc = (int64_t)call_abi((void *)sys_numa_interleave, 0, 0, 0, 0, 0, &clob);
    (void)call_abi((void *)sys_numa_default, 0, 0, 0, 0, 0, &clob);

    char detail[256];
    snprintf(detail, sizeof(detail), "sys=%llu hal=%llu numa_rc=%lld clob=0x%llx",
             (unsigned long long)u_sys, (unsigned long long)u_hal,
             (long long)numa_rc, (unsigned long long)clob);
    int ok = (u_sys >= 1) && (u_hal == u_sys) && (numa_rc == 0) && (clob == 0);
    report("sys_usable_cpus / tp_hal / sys_numa_interleave", ok, detail);
}

static void test_tp_cycles_and_vma_leaks(void) {
    const uint64_t K = 96; /* odd nb=3 to stress peel + pair loop */
    const uint64_t MAX_M = 255;
    const uint64_t nb = K / 32;
    const uint64_t stride_v2 = K + nb * 2;
    const uint64_t M_list[] = { 0, 1, 7, 16, 17, 63, 64, 255 };
    const size_t n_M = sizeof(M_list) / sizeof(M_list[0]);

    uint8_t *W = calloc(MAX_M, stride_v2);
    float *x = calloc(K, sizeof(float));
    float *ref_exact = calloc(MAX_M + 8, sizeof(float));
    float *ref_fast  = calloc(MAX_M + 8, sizeof(float));
    float *out       = calloc(MAX_M + 8, sizeof(float));
    if (!W || !x || !ref_exact || !ref_fast || !out) {
        fprintf(stderr, "OOM in test_tp_cycles_and_vma_leaks\n");
        exit(2);
    }

    for (uint64_t i = 0; i < K; i++) {
        x[i] = 0.07f * (float)((int)i - 48) + 0.003f * (float)((i * 13) % 19);
    }
    for (uint64_t r = 0; r < MAX_M; r++) {
        uint8_t *row = W + r * stride_v2;
        for (uint64_t i = 0; i < K; i++) {
            int8_t v = (int8_t)(((r * 37 + i * 19 + 11) % 255) - 128);
            row[i] = (uint8_t)v;
        }
        for (uint64_t b = 0; b < nb; b++) {
            float sc = 0.005f * (float)(((r * 5 + b * 11) % 31) + 1);
            uint16_t h = f32_to_f16(sc);
            memcpy(row + K + b * 2, &h, 2);
        }
    }

    /* Compute 1-thread bit-exact baselines for exact & fast modes. */
    uint64_t clob = 0;
    call_abi((void *)matmul_set_fp16, 1, 0, 0, 0, 0, &clob);
    call_abi((void *)tp_init, 1, 0, 0, 0, 0, &clob);

    call_abi((void *)matmul_set_fast, 0, 0, 0, 0, 0, &clob);
    call_abi((void *)tp_matmul_q8_0, (uint64_t)(uintptr_t)W, (uint64_t)(uintptr_t)x,
             (uint64_t)(uintptr_t)ref_exact, MAX_M, K, &clob);

    call_abi((void *)matmul_set_fast, 1, 0, 0, 0, 0, &clob);
    call_abi((void *)tp_matmul_q8_0, (uint64_t)(uintptr_t)W, (uint64_t)(uintptr_t)x,
             (uint64_t)(uintptr_t)ref_fast, MAX_M, K, &clob);

    /* Warm up fopen("/proc/self/maps") stdio buffer once before baseline snapshot. */
    vma_stats_t base = read_vma_stats();
    (void)base;
    base = read_vma_stats();

    const uint32_t SENTINEL = 0x7FC12345u;
    int mismatch = 0;
    int guard_err = 0;
    int init_err = 0;
    int vma_leak = 0;
    char detail[256] = {0};

    for (int cyc = 0; cyc < 10; cyc++) {
        uint64_t actual = call_abi((void *)tp_init, 8, 0, 0, 0, 0, &clob);
        if (actual != 8) {
            init_err++;
        }

        /* Alternate exact (even cycles) and fast (odd cycles) */
        int fast = cyc & 1;
        call_abi((void *)matmul_set_fast, (uint64_t)fast, 0, 0, 0, 0, &clob);
        const float *ref = fast ? ref_fast : ref_exact;

        for (size_t mi = 0; mi < n_M; mi++) {
            uint64_t M = M_list[mi];
            for (uint64_t j = 0; j < MAX_M + 8; j++) {
                memcpy(&out[j], &SENTINEL, 4);
            }
            call_abi((void *)tp_matmul_q8_0,
                     (uint64_t)(uintptr_t)W,
                     (uint64_t)(uintptr_t)x,
                     (uint64_t)(uintptr_t)out,
                     M, K, &clob);
            if (M > 0 && memcmp(out, ref, M * sizeof(float)) != 0) {
                mismatch++;
            }
            /* Verify guard slots [M .. MAX_M+7] were NOT overwritten (covers M==0 too) */
            for (uint64_t j = M; j < MAX_M + 8; j++) {
                uint32_t bits = 0;
                memcpy(&bits, &out[j], 4);
                if (bits != SENTINEL) {
                    guard_err++;
                    break;
                }
            }
        }

        call_abi((void *)tp_shutdown, 0, 0, 0, 0, 0, &clob);

        vma_stats_t after = read_vma_stats();
        if (after.anon_64k_vmas != base.anon_64k_vmas || after.total_vmas > base.total_vmas) {
            vma_leak++;
        }
    }

    vma_stats_t end_st = read_vma_stats();
    snprintf(detail, sizeof(detail),
             "10 cycles x 8 M-sizes: mismatch=%d guard=%d init_err=%d vma=%d/%d->%d/%d clob=0x%llx",
             mismatch, guard_err, init_err,
             base.anon_64k_vmas, base.total_vmas,
             end_st.anon_64k_vmas, end_st.total_vmas,
             (unsigned long long)clob);
    report("10x tp_init(8)->tp_matmul_q8_0->tp_shutdown",
           mismatch == 0 && guard_err == 0 && init_err == 0 && vma_leak == 0 && clob == 0,
           detail);

    /* Test re-init without explicit shutdown + clamping bounds (0->1, 1000->64) */
    uint64_t r0 = call_abi((void *)tp_init, 0, 0, 0, 0, 0, &clob);
    uint64_t r4 = call_abi((void *)tp_init, 4, 0, 0, 0, 0, &clob);
    uint64_t r8 = call_abi((void *)tp_init, 8, 0, 0, 0, 0, &clob); /* implicit teardown of 4T */
    call_abi((void *)matmul_set_fast, 0, 0, 0, 0, 0, &clob);
    for (uint64_t j = 0; j < MAX_M + 8; j++) memcpy(&out[j], &SENTINEL, 4);
    call_abi((void *)tp_matmul_q8_0, (uint64_t)(uintptr_t)W, (uint64_t)(uintptr_t)x,
             (uint64_t)(uintptr_t)out, MAX_M, K, &clob);
    int reinit_exact = (memcmp(out, ref_exact, MAX_M * sizeof(float)) == 0);
    uint64_t r64 = call_abi((void *)tp_init, 1000, 0, 0, 0, 0, &clob); /* clamps to 64 */
    for (uint64_t j = 0; j < MAX_M + 8; j++) memcpy(&out[j], &SENTINEL, 4);
    call_abi((void *)tp_matmul_q8_0, (uint64_t)(uintptr_t)W, (uint64_t)(uintptr_t)x,
             (uint64_t)(uintptr_t)out, MAX_M, K, &clob);
    int t64_exact = (memcmp(out, ref_exact, MAX_M * sizeof(float)) == 0);
    call_abi((void *)tp_shutdown, 0, 0, 0, 0, 0, &clob);

    vma_stats_t final_st = read_vma_stats();
    int bounds_vma_ok = (final_st.anon_64k_vmas == base.anon_64k_vmas) &&
                        (final_st.total_vmas <= base.total_vmas);
    snprintf(detail, sizeof(detail),
             "r0=%llu r4=%llu r8=%llu r64=%llu exact=%d/%d vma=%d/%d->%d/%d clob=0x%llx",
             (unsigned long long)r0, (unsigned long long)r4,
             (unsigned long long)r8, (unsigned long long)r64,
             reinit_exact, t64_exact,
             base.anon_64k_vmas, base.total_vmas,
             final_st.anon_64k_vmas, final_st.total_vmas,
             (unsigned long long)clob);
    report("tp_init clamp/re-init/64T stress & 0 VMA leaks",
           r0 == 1 && r4 == 4 && r8 == 8 && r64 == 64 &&
           reinit_exact && t64_exact && bounds_vma_ok && clob == 0,
           detail);

    free(W);
    free(x);
    free(ref_exact);
    free(ref_fast);
    free(out);
}

int main(void) {
    alarm(60); /* deadlock watchdog */
    test_sys_parse_nodelist();
    test_usable_cpus_and_numa();
    test_tp_cycles_and_vma_leaks();
    printf("\n=== Phase 3 Stress Summary: %d PASS, %d FAIL ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
