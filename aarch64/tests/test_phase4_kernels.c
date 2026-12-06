/*
 * aarch64/tests/test_phase4_kernels.c — Phase 4 Kernel, Repack, i8mm 4-Way
 *                                        0-ULP Bit-Identity & Leak Suite.
 *
 * Covers:
 *   1. repack_q8_0_to_q8il PROT_NONE guard-page OOB safety + byte-exact layout
 *      + zero-padded partial-panel verification (v1 & v2, M in {1,2,3,5,7,17}).
 *   2. quantize_x_q8b exact bit-for-bit parity with quantize_x_q8_0 (including
 *      NaN, +-0, subnormals, saturation, B in {0,1,2,3,4}, unused-slot zeroing).
 *   3. 4-Way 0-ULP bit-identity sweep:
 *        C A5 ref == matmul_q8il_dotprod == matmul_q8il_i8mm
 *                 == matmul_q8b_dotprod  == matmul_q8b_i8mm
 *      across v1 (FP32) & v2 (FP16), M in {1,3,4,5,17,32}, K in {32,64,96,128},
 *      r0 in {0,1,3,4}, B in {1,2,3,4}, dense w=-128, and output guard sentinels.
 *   4. Multi-thread tp_matmul_q8il & tp_matmul_q8b (4T) 0-ULP parity vs 1T ref
 *      including B=0, M=0, M%4!=0, and M=131 (multi-chunk).
 *   5. Optional --model <path>: model_init -> model_prepare_fast (x2 idempotent)
 *      -> model_free (x2 idempotent) with 0 VMA leaks in /proc/self/maps.
 *
 * Usage: ./test_phase4_kernels [--require-i8mm] [--model <synth.asmbin>]
 */
#define _GNU_SOURCE
#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/auxv.h>
#include <sys/mman.h>
#include <unistd.h>

#include "abi_trampoline.h"

#ifndef HWCAP2_I8MM
#define HWCAP2_I8MM (1UL << 13)
#endif

extern void matmul_set_fp16(void);
extern void matmul_set_fast(void);
extern void matmul_set_i8mm(void);
extern void matmul_get_i8mm(void);
extern void quantize_x_q8_0(void);
extern void quantize_x_q8b(void);
extern void repack_q8_0_to_q8il(void);
extern void matmul_q8il_range(void);
extern void matmul_q8il_dotprod(void);
extern void matmul_q8il_i8mm(void);
extern void matmul_q8b_range(void);
extern void matmul_q8b_dotprod(void);
extern void matmul_q8b_i8mm(void);

extern void tp_init(void);
extern void tp_shutdown(void);
extern void tp_matmul_q8il(void);
extern void tp_matmul_q8b(void);

extern void model_init(void);
extern void model_prepare_fast(void);
extern void model_free(void);

extern int8_t  q8_xq[];
extern float   q8_xs[];
extern int8_t  q8b_xq[];
extern float   q8b_xs[];

static int g_pass = 0;
static int g_fail = 0;

static void report(const char *name, int ok, const char *detail) {
    if (ok) {
        printf("[PASS] %-50s %s\n", name, detail ? detail : "");
        g_pass++;
    } else {
        printf("[FAIL] %-50s %s\n", name, detail ? detail : "");
        g_fail++;
    }
    fflush(stdout);
}

static uint64_t call6(void *fn, uint64_t a0, uint64_t a1, uint64_t a2,
                      uint64_t a3, uint64_t a4, uint64_t a5, uint64_t *clob) {
    abi_call_t c;
    memset(&c, 0, sizeof(c));
    c.fn = fn;
    c.x[0] = a0; c.x[1] = a1; c.x[2] = a2;
    c.x[3] = a3; c.x[4] = a4; c.x[5] = a5;
    abi_trampoline(&c);
    if (clob) {
        *clob |= ((uint64_t)c.gpr_clob | ((uint64_t)c.fpr_clob << 32));
    }
    return c.ret_x0;
}

static uint32_t f32_bits(float f) {
    uint32_t b;
    memcpy(&b, &f, 4);
    return b;
}

static uint16_t f32_to_f16(float f) {
    uint32_t x = f32_bits(f);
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

static float f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) bits = sign;
        else {
            float v = ldexpf((float)mant, -24);
            return sign ? -v : v;
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 127u - 15u) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &bits, 4);
    return out;
}

static void fill_raw_q8_matrix(uint8_t *raw, uint64_t M, uint64_t K, int is_fp16, uint32_t seed) {
    uint64_t nb = K / 32;
    uint64_t scale_sz = is_fp16 ? 2 : 4;
    uint64_t stride = K + nb * scale_sz;
    uint32_t st = seed;
    for (uint64_t r = 0; r < M; r++) {
        uint8_t *row = raw + r * stride;
        for (uint64_t i = 0; i < K; i++) {
            st = st * 1664525u + 1013904223u;
            int8_t v;
            if (((r + i) % 11) == 0) {
                v = -128; /* dense -128 stress */
            } else {
                v = (int8_t)((st >> 24) & 0xFFu);
            }
            row[i] = (uint8_t)v;
        }
        for (uint64_t b = 0; b < nb; b++) {
            st = st * 1664525u + 1013904223u;
            float sign = ((b + r) & 1) ? -1.0f : 1.0f;
            float sc = sign * (0.004f + 0.0013f * (float)(((st >> 16) % 47) + 1));
            if (is_fp16) {
                uint16_t h = f32_to_f16(sc);
                memcpy(row + K + b * 2, &h, 2);
            } else {
                memcpy(row + K + b * 4, &sc, 4);
            }
        }
    }
}

/* Reference A5 sequential FP32 accumulation matching q8il/q8b kernels 0-ULP. */
static float ref_a5_row(const uint8_t *raw, uint64_t r, uint64_t K, int is_fp16,
                        const int8_t *xq, const float *xs) {
    uint64_t nb = K / 32;
    uint64_t scale_sz = is_fp16 ? 2 : 4;
    uint64_t stride = K + nb * scale_sz;
    const int8_t *wq = (const int8_t *)(raw + r * stride);
    const uint8_t *ws_ptr = raw + r * stride + K;
    float acc = 0.0f;
    for (uint64_t b = 0; b < nb; b++) {
        int32_t dot = 0;
        for (uint64_t i = 0; i < 32; i++) {
            dot += (int32_t)wq[b * 32 + i] * (int32_t)xq[b * 32 + i];
        }
        float ws;
        if (is_fp16) {
            uint16_t h;
            memcpy(&h, ws_ptr + b * 2, 2);
            ws = f16_to_f32(h);
        } else {
            memcpy(&ws, ws_ptr + b * 4, 4);
        }
        float s = ws * xs[b];
        acc = fmaf((float)dot, s, acc);
    }
    return acc;
}

/* --------------------------------------------------------------------------
 * Test 1: repack_q8_0_to_q8il PROT_NONE guard-page OOB + byte-exact layout
 * -------------------------------------------------------------------------- */
static void test_repack_guard_page(void) {
    long pg = sysconf(_SC_PAGESIZE);
    size_t pagesz = (pg > 0) ? (size_t)pg : 4096;
    uint8_t *region = mmap(NULL, 2 * pagesz, PROT_READ | PROT_WRITE,
                           MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (region == MAP_FAILED) {
        report("repack_q8_0_to_q8il PROT_NONE guard-page", 0, "mmap failed");
        return;
    }
    if (mprotect(region + pagesz, pagesz, PROT_NONE) != 0) {
        munmap(region, 2 * pagesz);
        report("repack_q8_0_to_q8il PROT_NONE guard-page", 0, "mprotect failed");
        return;
    }

    const uint64_t Ms[] = { 1, 2, 3, 4, 5, 7, 17 };
    const uint64_t Ks[] = { 32, 96 };
    uint64_t clob = 0;
    int bad = 0;
    int cases = 0;
    char first_err[256] = {0};

    for (int is_fp16 = 0; is_fp16 <= 1; is_fp16++) {
        uint64_t scale_sz = is_fp16 ? 2 : 4;
        uint64_t blk_bytes = is_fp16 ? 136 : 144;
        for (size_t ki = 0; ki < sizeof(Ks) / sizeof(Ks[0]); ki++) {
            uint64_t K = Ks[ki];
            uint64_t nb = K / 32;
            uint64_t stride = K + nb * scale_sz;
            for (size_t mi = 0; mi < sizeof(Ms) / sizeof(Ms[0]); mi++) {
                uint64_t M = Ms[mi];
                size_t raw_bytes = (size_t)(M * stride);
                if (raw_bytes > pagesz) continue;
                cases++;

                /* Place raw matrix flush against the PROT_NONE guard page! */
                uint8_t *src = region + pagesz - raw_bytes;
                fill_raw_q8_matrix(src, M, K, is_fp16, (uint32_t)(100 + cases));

                uint64_t panels = (M + 3) / 4;
                size_t dst_bytes = (size_t)(panels * nb * blk_bytes);
                uint8_t *dst = malloc(dst_bytes);
                memset(dst, 0xA5, dst_bytes);

                call6((void *)repack_q8_0_to_q8il,
                      (uint64_t)(uintptr_t)src, (uint64_t)(uintptr_t)dst,
                      M, K, (uint64_t)is_fp16, 0, &clob);

                /* Verify every single byte of dst_il against specification */
                for (uint64_t g = 0; g < panels; g++) {
                    for (uint64_t b = 0; b < nb; b++) {
                        const uint8_t *blk = dst + (g * nb + b) * blk_bytes;
                        for (uint64_t sub = 0; sub < 4; sub++) {
                            for (uint64_t rloc = 0; rloc < 4; rloc++) {
                                uint64_t r = g * 4 + rloc;
                                const uint8_t *got8 = blk + sub * 32 + rloc * 8;
                                uint8_t exp8[8] = {0};
                                if (r < M) {
                                    memcpy(exp8, src + r * stride + b * 32 + sub * 8, 8);
                                }
                                if (memcmp(got8, exp8, 8) != 0) {
                                    if (!bad) {
                                        snprintf(first_err, sizeof(first_err),
                                                 "w mismatch fp16=%d M=%llu K=%llu g=%llu b=%llu sub=%llu rloc=%llu",
                                                 is_fp16, (unsigned long long)M, (unsigned long long)K,
                                                 (unsigned long long)g, (unsigned long long)b,
                                                 (unsigned long long)sub, (unsigned long long)rloc);
                                    }
                                    bad++;
                                }
                            }
                        }
                        for (uint64_t rloc = 0; rloc < 4; rloc++) {
                            uint64_t r = g * 4 + rloc;
                            const uint8_t *got_s = blk + 128 + rloc * scale_sz;
                            uint8_t exp_s[4] = {0};
                            if (r < M) {
                                memcpy(exp_s, src + r * stride + K + b * scale_sz, scale_sz);
                            }
                            if (memcmp(got_s, exp_s, scale_sz) != 0) {
                                if (!bad) {
                                    snprintf(first_err, sizeof(first_err),
                                             "s mismatch fp16=%d M=%llu K=%llu g=%llu b=%llu rloc=%llu",
                                             is_fp16, (unsigned long long)M, (unsigned long long)K,
                                             (unsigned long long)g, (unsigned long long)b,
                                             (unsigned long long)rloc);
                                }
                                bad++;
                            }
                        }
                    }
                }
                free(dst);
            }
        }
    }

    /* Also verify M == 0 touches neither src nor dst */
    call6((void *)repack_q8_0_to_q8il,
          (uint64_t)(uintptr_t)(region + pagesz), /* PROT_NONE addr! */
          (uint64_t)(uintptr_t)(region + pagesz),
          0, 64, 1, 0, &clob);

    munmap(region, 2 * pagesz);

    char detail[256];
    if (bad == 0 && clob == 0) {
        snprintf(detail, sizeof(detail), "%d guard-page configs + M=0 byte-exact, 0 OOB, ABI clean", cases);
    } else {
        snprintf(detail, sizeof(detail), "bad=%d clob=0x%llx (%s)", bad, (unsigned long long)clob, first_err);
    }
    report("repack_q8_0_to_q8il PROT_NONE guard-page OOB", bad == 0 && clob == 0, detail);
}

/* --------------------------------------------------------------------------
 * Test 2: quantize_x_q8b parity with quantize_x_q8_0 (NaN, zero, B=0..4)
 * -------------------------------------------------------------------------- */
static void test_quantize_x_q8b_parity(void) {
    const uint64_t K = 96;
    const uint64_t nb = K / 32;
    float X[4 * 96];
    memset(X, 0, sizeof(X));

    /* Token 0: rich mixed values */
    for (uint64_t i = 0; i < K; i++) {
        X[0 * K + i] = ((i & 1) ? -1.0f : 1.0f) * (0.05f * (float)(i + 1));
    }
    /* Token 1: NaN in block 0, +-0 in block 1, extremes in block 2 */
    for (uint64_t i = 0; i < 32; i++) X[1 * K + i] = (i == 7) ? NAN : 1.5f;
    for (uint64_t i = 32; i < 64; i++) X[1 * K + i] = (i & 1) ? -0.0f : 0.0f;
    for (uint64_t i = 64; i < 96; i++) X[1 * K + i] = (i == 70) ? -1000.0f : 33.25f;
    /* Token 2: all-zero block 0, tiny subnormals block 1, varied block 2 */
    for (uint64_t i = 32; i < 64; i++) X[2 * K + i] = 1e-38f * (float)(i - 31);
    for (uint64_t i = 64; i < 96; i++) X[2 * K + i] = (float)((int)i - 80) * 0.37f;
    /* Token 3: half-tie values */
    for (uint64_t i = 0; i < K; i++) X[3 * K + i] = (float)((int)(i % 15) - 7) * 0.5f;

    int8_t ref_xq[4][96];
    float  ref_xs[4][3];
    uint64_t clob = 0;

    for (uint64_t t = 0; t < 4; t++) {
        call6((void *)quantize_x_q8_0, (uint64_t)(uintptr_t)(X + t * K), K, 0, 0, 0, 0, &clob);
        memcpy(ref_xq[t], q8_xq, K);
        memcpy(ref_xs[t], q8_xs, nb * sizeof(float));
    }

    int bad = 0;
    char first_err[256] = {0};

    /* B == 0 must not modify buffers */
    memset(q8b_xq, 0x5A, nb * 128);
    memset(q8b_xs, 0x5A, nb * 16);
    call6((void *)quantize_x_q8b, (uint64_t)(uintptr_t)X, 0, K, 0, 0, 0, &clob);
    for (size_t i = 0; i < nb * 128; i++) {
        if ((uint8_t)q8b_xq[i] != 0x5A) { bad++; snprintf(first_err, sizeof(first_err), "B=0 modified q8b_xq"); break; }
    }

    for (uint64_t B = 1; B <= 4; B++) {
        memset(q8b_xq, 0x5A, nb * 128);
        memset(q8b_xs, 0x5A, nb * 16);
        call6((void *)quantize_x_q8b, (uint64_t)(uintptr_t)X, B, K, 0, 0, 0, &clob);

        for (uint64_t b = 0; b < nb; b++) {
            for (uint64_t t = 0; t < 4; t++) {
                uint32_t got_sb = f32_bits(q8b_xs[b * 4 + t]);
                uint32_t exp_sb = (t < B) ? f32_bits(ref_xs[t][b]) : 0u;
                if (got_sb != exp_sb) {
                    if (!bad) {
                        snprintf(first_err, sizeof(first_err),
                                 "xs mismatch B=%llu b=%llu t=%llu got=0x%08x exp=0x%08x",
                                 (unsigned long long)B, (unsigned long long)b, (unsigned long long)t,
                                 got_sb, exp_sb);
                    }
                    bad++;
                }
                for (uint64_t sub = 0; sub < 4; sub++) {
                    const int8_t *got8 = q8b_xq + b * 128 + sub * 32 + t * 8;
                    int8_t exp8[8] = {0};
                    if (t < B) memcpy(exp8, ref_xq[t] + b * 32 + sub * 8, 8);
                    if (memcmp(got8, exp8, 8) != 0) {
                        if (!bad) {
                            snprintf(first_err, sizeof(first_err),
                                     "xq mismatch B=%llu b=%llu t=%llu sub=%llu",
                                     (unsigned long long)B, (unsigned long long)b,
                                     (unsigned long long)t, (unsigned long long)sub);
                        }
                        bad++;
                    }
                }
            }
        }
    }

    char detail[256];
    if (bad == 0 && clob == 0) {
        snprintf(detail, sizeof(detail), "B=0..4 (incl. NaN/+-0/subnorm) bit-exact vs quantize_x_q8_0");
    } else {
        snprintf(detail, sizeof(detail), "bad=%d clob=0x%llx (%s)", bad, (unsigned long long)clob, first_err);
    }
    report("quantize_x_q8b NaN/zero/layout parity", bad == 0 && clob == 0, detail);
}

/* --------------------------------------------------------------------------
 * Test 3: 4-Way 0-ULP Bit-Identity Sweep (q8il_dp, q8il_i8mm, q8b_dp, q8b_i8mm)
 * -------------------------------------------------------------------------- */
static void test_4way_0ulp_sweep(int has_i8mm) {
    const uint64_t Ms[]  = { 1, 3, 4, 5, 17, 32 };
    const uint64_t Ks[]  = { 32, 64, 96, 128 };
    const uint64_t R0s[] = { 0, 1, 3, 4 };
    const uint32_t SENT  = 0x7FC12345u;

    float X_all[4 * 128];
    for (uint64_t t = 0; t < 4; t++) {
        for (uint64_t i = 0; i < 128; i++) {
            X_all[t * 128 + i] = ((i + t) & 1 ? -1.0f : 1.0f) *
                                 (0.031f * (float)(i + 1) + 0.17f * (float)(t + 1));
        }
    }

    uint64_t clob = 0;
    int bad = 0;
    int total_checks = 0;
    char first_err[256] = {0};

    uint8_t *raw = malloc(32 * (128 + 16));
    uint8_t *il  = malloc(8 * 4 * 144);
    float out_il_dp[40], out_il_mm[40], out_il_disp[40];
    float out_b_dp[4 * 40], out_b_mm[4 * 40], out_b_disp[4 * 40];
    int8_t saved_xq[4][128];
    float  saved_xs[4][4];

    for (int is_fp16 = 0; is_fp16 <= 1; is_fp16++) {
        call6((void *)matmul_set_fp16, (uint64_t)is_fp16, 0, 0, 0, 0, 0, &clob);
        for (size_t ki = 0; ki < sizeof(Ks) / sizeof(Ks[0]); ki++) {
            uint64_t K = Ks[ki];
            uint64_t nb = K / 32;

            /* Build compact X_batch [4, K] and save single-token quantizations for C ref */
            float X_k[4 * 128];
            for (uint64_t t = 0; t < 4; t++) {
                memcpy(X_k + t * K, X_all + t * 128, K * sizeof(float));
                call6((void *)quantize_x_q8_0, (uint64_t)(uintptr_t)(X_k + t * K), K, 0, 0, 0, 0, &clob);
                memcpy(saved_xq[t], q8_xq, K);
                memcpy(saved_xs[t], q8_xs, nb * sizeof(float));
            }

            for (size_t mi = 0; mi < sizeof(Ms) / sizeof(Ms[0]); mi++) {
                uint64_t M = Ms[mi];
                fill_raw_q8_matrix(raw, M, K, is_fp16, (uint32_t)(700 + is_fp16 * 100 + ki * 10 + mi));
                call6((void *)repack_q8_0_to_q8il,
                      (uint64_t)(uintptr_t)raw, (uint64_t)(uintptr_t)il,
                      M, K, (uint64_t)is_fp16, 0, &clob);

                /* Compute C A5 reference for all 4 tokens x M rows */
                float c_ref[4][32];
                for (uint64_t t = 0; t < 4; t++) {
                    for (uint64_t r = 0; r < M; r++) {
                        c_ref[t][r] = ref_a5_row(raw, r, K, is_fp16, saved_xq[t], saved_xs[t]);
                    }
                }

                for (size_t ri = 0; ri < sizeof(R0s) / sizeof(R0s[0]); ri++) {
                    uint64_t r0 = R0s[ri];
                    if (r0 >= M) continue;
                    /* Test both r1 = M and interior r1 = min(M, r0 + 3) */
                    uint64_t r1_list[2] = { M, (r0 + 3 < M) ? (r0 + 3) : M };
                    int n_r1 = (r1_list[1] != r1_list[0]) ? 2 : 1;

                    for (int r1i = 0; r1i < n_r1; r1i++) {
                        uint64_t r1 = r1_list[r1i];

                        /* Verify q8il_dotprod (and q8il_i8mm) for each token t=0..3 */
                        for (uint64_t t = 0; t < 4; t++) {
                            memcpy(q8_xq, saved_xq[t], K);
                            memcpy(q8_xs, saved_xs[t], nb * sizeof(float));

                            for (size_t j = 0; j < 40; j++) {
                                memcpy(&out_il_dp[j], &SENT, 4);
                                memcpy(&out_il_mm[j], &SENT, 4);
                                memcpy(&out_il_disp[j], &SENT, 4);
                            }

                            call6((void *)matmul_q8il_dotprod,
                                  (uint64_t)(uintptr_t)il, 0, (uint64_t)(uintptr_t)out_il_dp,
                                  K, r0, r1, &clob);

                            if (has_i8mm) {
                                call6((void *)matmul_q8il_i8mm,
                                      (uint64_t)(uintptr_t)il, 0, (uint64_t)(uintptr_t)out_il_mm,
                                      K, r0, r1, &clob);
                                call6((void *)matmul_set_i8mm, 1, 0, 0, 0, 0, 0, &clob);
                                call6((void *)matmul_q8il_range,
                                      (uint64_t)(uintptr_t)il, 0, (uint64_t)(uintptr_t)out_il_disp,
                                      K, r0, r1, &clob);
                            }

                            total_checks++;
                            for (uint64_t j = 0; j < M + 4; j++) {
                                uint32_t exp = (j >= r0 && j < r1) ? f32_bits(c_ref[t][j]) : SENT;
                                if (f32_bits(out_il_dp[j]) != exp) {
                                    if (!bad) snprintf(first_err, sizeof(first_err),
                                        "q8il_dp fp16=%d M=%llu K=%llu [%llu,%llu) t=%llu j=%llu got=0x%08x exp=0x%08x",
                                        is_fp16, (unsigned long long)M, (unsigned long long)K,
                                        (unsigned long long)r0, (unsigned long long)r1,
                                        (unsigned long long)t, (unsigned long long)j,
                                        f32_bits(out_il_dp[j]), exp);
                                    bad++;
                                }
                                if (has_i8mm) {
                                    if (f32_bits(out_il_mm[j]) != exp || f32_bits(out_il_disp[j]) != exp) {
                                        if (!bad) snprintf(first_err, sizeof(first_err),
                                            "q8il_i8mm fp16=%d M=%llu K=%llu [%llu,%llu) t=%llu j=%llu mm=0x%08x disp=0x%08x exp=0x%08x",
                                            is_fp16, (unsigned long long)M, (unsigned long long)K,
                                            (unsigned long long)r0, (unsigned long long)r1,
                                            (unsigned long long)t, (unsigned long long)j,
                                            f32_bits(out_il_mm[j]), f32_bits(out_il_disp[j]), exp);
                                        bad++;
                                    }
                                }
                            }
                        }

                        /* Verify q8b_dotprod (and q8b_i8mm) for B = 1, 2, 3, 4 */
                        for (uint64_t B = 1; B <= 4; B++) {
                            call6((void *)quantize_x_q8b,
                                  (uint64_t)(uintptr_t)X_k, B, K, 0, 0, 0, &clob);

                            for (size_t j = 0; j < 4 * 40; j++) {
                                memcpy(&out_b_dp[j], &SENT, 4);
                                memcpy(&out_b_mm[j], &SENT, 4);
                                memcpy(&out_b_disp[j], &SENT, 4);
                            }

                            uint64_t bm = (B << 32) | M;
                            call6((void *)matmul_q8b_dotprod,
                                  (uint64_t)(uintptr_t)il, bm, (uint64_t)(uintptr_t)out_b_dp,
                                  K, r0, r1, &clob);

                            if (has_i8mm) {
                                call6((void *)matmul_q8b_i8mm,
                                      (uint64_t)(uintptr_t)il, bm, (uint64_t)(uintptr_t)out_b_mm,
                                      K, r0, r1, &clob);
                                call6((void *)matmul_set_i8mm, 1, 0, 0, 0, 0, 0, &clob);
                                call6((void *)matmul_q8b_range,
                                      (uint64_t)(uintptr_t)il, bm, (uint64_t)(uintptr_t)out_b_disp,
                                      K, r0, r1, &clob);
                            }

                            total_checks++;
                            for (uint64_t t = 0; t < 4; t++) {
                                for (uint64_t j = 0; j < M; j++) {
                                    uint32_t exp = (t < B && j >= r0 && j < r1) ? f32_bits(c_ref[t][j]) : SENT;
                                    size_t idx = (size_t)(t * M + j);
                                    if (f32_bits(out_b_dp[idx]) != exp) {
                                        if (!bad) snprintf(first_err, sizeof(first_err),
                                            "q8b_dp fp16=%d M=%llu K=%llu [%llu,%llu) B=%llu t=%llu j=%llu got=0x%08x exp=0x%08x",
                                            is_fp16, (unsigned long long)M, (unsigned long long)K,
                                            (unsigned long long)r0, (unsigned long long)r1,
                                            (unsigned long long)B, (unsigned long long)t, (unsigned long long)j,
                                            f32_bits(out_b_dp[idx]), exp);
                                        bad++;
                                    }
                                    if (has_i8mm) {
                                        if (f32_bits(out_b_mm[idx]) != exp || f32_bits(out_b_disp[idx]) != exp) {
                                            if (!bad) snprintf(first_err, sizeof(first_err),
                                                "q8b_i8mm fp16=%d M=%llu K=%llu [%llu,%llu) B=%llu t=%llu j=%llu mm=0x%08x disp=0x%08x exp=0x%08x",
                                                is_fp16, (unsigned long long)M, (unsigned long long)K,
                                                (unsigned long long)r0, (unsigned long long)r1,
                                                (unsigned long long)B, (unsigned long long)t, (unsigned long long)j,
                                                f32_bits(out_b_mm[idx]), f32_bits(out_b_disp[idx]), exp);
                                            bad++;
                                        }
                                    }
                                }
                            }
                            /* Guard past 4*M */
                            for (size_t j = (size_t)(4 * M); j < (size_t)(4 * M + 4); j++) {
                                if (f32_bits(out_b_dp[j]) != SENT || (has_i8mm && f32_bits(out_b_mm[j]) != SENT)) {
                                    if (!bad) snprintf(first_err, sizeof(first_err), "q8b guard OOB at j=%zu", j);
                                    bad++;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /* Verify B=0 and r1<=r0 early returns don't touch outputs */
    for (size_t j = 0; j < 16; j++) memcpy(&out_b_dp[j], &SENT, 4);
    call6((void *)matmul_q8b_dotprod, (uint64_t)(uintptr_t)il, (0ULL << 32) | 4,
          (uint64_t)(uintptr_t)out_b_dp, 32, 0, 4, &clob);
    call6((void *)matmul_q8il_dotprod, (uint64_t)(uintptr_t)il, 0,
          (uint64_t)(uintptr_t)out_b_dp, 32, 4, 4, &clob);
    if (has_i8mm) {
        call6((void *)matmul_q8b_i8mm, (uint64_t)(uintptr_t)il, (0ULL << 32) | 4,
              (uint64_t)(uintptr_t)out_b_dp, 32, 0, 4, &clob);
        call6((void *)matmul_q8il_i8mm, (uint64_t)(uintptr_t)il, 0,
              (uint64_t)(uintptr_t)out_b_dp, 32, 4, 4, &clob);
    }
    for (size_t j = 0; j < 16; j++) {
        if (f32_bits(out_b_dp[j]) != SENT) { bad++; snprintf(first_err, sizeof(first_err), "B=0/empty wrote out"); break; }
    }

    /* Check matmul_set_i8mm / matmul_get_i8mm round-trip */
    call6((void *)matmul_set_i8mm, 7, 0, 0, 0, 0, 0, &clob);
    uint64_t g1 = call6((void *)matmul_get_i8mm, 0, 0, 0, 0, 0, 0, &clob);
    call6((void *)matmul_set_i8mm, has_i8mm ? 1 : 0, 0, 0, 0, 0, 0, &clob);
    uint64_t g2 = call6((void *)matmul_get_i8mm, 0, 0, 0, 0, 0, 0, &clob);
    if (g1 != 1 || g2 != (uint64_t)(has_i8mm ? 1 : 0)) {
        bad++;
        snprintf(first_err, sizeof(first_err), "set/get_i8mm mismatch g1=%llu g2=%llu",
                 (unsigned long long)g1, (unsigned long long)g2);
    }

    free(raw);
    free(il);

    char detail[256];
    if (bad == 0 && clob == 0) {
        snprintf(detail, sizeof(detail),
                 "%d configs (%s), 0-ULP bit-exact, guards & ABI clean",
                 total_checks, has_i8mm ? "4-way: dp+i8mm decode+batch" : "2-way: dp decode+batch (no HW i8mm)");
    } else {
        snprintf(detail, sizeof(detail), "bad=%d clob=0x%llx (%s)", bad, (unsigned long long)clob, first_err);
    }
    report(has_i8mm ? "4-way 0-ULP q8il/q8b dotprod==i8mm==C_A5"
                    : "2-way 0-ULP q8il/q8b dotprod==C_A5 (native)",
           bad == 0 && clob == 0, detail);
}

/* --------------------------------------------------------------------------
 * Test 4: Multi-thread tp_matmul_q8il & tp_matmul_q8b (4T) 0-ULP parity
 * -------------------------------------------------------------------------- */
static void test_tp_q8il_q8b_mt(int has_i8mm) {
    const uint64_t K = 96;
    const uint64_t MAX_M = 131; /* multi-chunk, non-mult-of-4 */
    const uint64_t Ms[] = { 0, 1, 3, 4, 5, 17, 63, 64, 131 };
    const uint32_t SENT = 0x7FC54321u;

    uint8_t *raw = malloc(MAX_M * (K + 6));
    uint8_t *il  = malloc(((MAX_M + 3) / 4) * (K / 32) * 136);
    float *X     = malloc(4 * K * sizeof(float));
    float *ref_1 = malloc((MAX_M + 8) * sizeof(float));
    float *out_1 = malloc((MAX_M + 8) * sizeof(float));
    float *ref_b = malloc((4 * MAX_M + 8) * sizeof(float));
    float *out_b = malloc((4 * MAX_M + 8) * sizeof(float));

    fill_raw_q8_matrix(raw, MAX_M, K, 1, 999);
    for (uint64_t t = 0; t < 4; t++) {
        for (uint64_t i = 0; i < K; i++) {
            X[t * K + i] = 0.04f * (float)((int)i - 48) + 0.11f * (float)(t + 1);
        }
    }

    uint64_t clob = 0;
    call6((void *)matmul_set_fp16, 1, 0, 0, 0, 0, 0, &clob);
    call6((void *)matmul_set_i8mm, has_i8mm ? 1 : 0, 0, 0, 0, 0, 0, &clob);
    call6((void *)repack_q8_0_to_q8il, (uint64_t)(uintptr_t)raw, (uint64_t)(uintptr_t)il,
          MAX_M, K, 1, 0, &clob);

    /* 1-thread reference */
    call6((void *)tp_init, 1, 0, 0, 0, 0, 0, &clob);
    call6((void *)tp_matmul_q8il, (uint64_t)(uintptr_t)il, (uint64_t)(uintptr_t)X,
          (uint64_t)(uintptr_t)ref_1, MAX_M, K, 0, &clob);

    /* 4-thread pool */
    call6((void *)tp_init, 4, 0, 0, 0, 0, 0, &clob);

    int bad = 0;
    char first_err[256] = {0};

    for (size_t mi = 0; mi < sizeof(Ms) / sizeof(Ms[0]); mi++) {
        uint64_t M = Ms[mi];

        /* tp_matmul_q8il */
        for (uint64_t j = 0; j < MAX_M + 8; j++) memcpy(&out_1[j], &SENT, 4);
        call6((void *)tp_matmul_q8il, (uint64_t)(uintptr_t)il, (uint64_t)(uintptr_t)X,
              (uint64_t)(uintptr_t)out_1, M, K, 0, &clob);
        if (M > 0 && memcmp(out_1, ref_1, M * sizeof(float)) != 0) {
            if (!bad) snprintf(first_err, sizeof(first_err), "tp_matmul_q8il mismatch M=%llu", (unsigned long long)M);
            bad++;
        }
        for (uint64_t j = M; j < MAX_M + 8; j++) {
            if (f32_bits(out_1[j]) != SENT) {
                if (!bad) snprintf(first_err, sizeof(first_err), "tp_matmul_q8il guard OOB M=%llu j=%llu",
                                   (unsigned long long)M, (unsigned long long)j);
                bad++;
                break;
            }
        }

        /* tp_matmul_q8b for B = 0, 1, 3, 4 */
        uint64_t Bs[] = { 0, 1, 3, 4 };
        for (size_t bi = 0; bi < 4; bi++) {
            uint64_t B = Bs[bi];
            for (uint64_t j = 0; j < 4 * MAX_M + 8; j++) {
                memcpy(&out_b[j], &SENT, 4);
                memcpy(&ref_b[j], &SENT, 4);
            }
            if (B > 0 && M > 0) {
                call6((void *)quantize_x_q8b, (uint64_t)(uintptr_t)X, B, K, 0, 0, 0, &clob);
                call6((void *)matmul_q8b_dotprod, (uint64_t)(uintptr_t)il, (B << 32) | M,
                      (uint64_t)(uintptr_t)ref_b, K, 0, M, &clob);
            }
            call6((void *)tp_matmul_q8b, (uint64_t)(uintptr_t)il, (uint64_t)(uintptr_t)X,
                  (uint64_t)(uintptr_t)out_b, (B << 32) | M, K, 0, &clob);
            if (memcmp(out_b, ref_b, (4 * MAX_M + 8) * sizeof(float)) != 0) {
                if (!bad) snprintf(first_err, sizeof(first_err), "tp_matmul_q8b mismatch M=%llu B=%llu",
                                   (unsigned long long)M, (unsigned long long)B);
                bad++;
            }
        }
    }

    call6((void *)tp_shutdown, 0, 0, 0, 0, 0, 0, &clob);

    free(raw); free(il); free(X); free(ref_1); free(out_1); free(ref_b); free(out_b);

    char detail[256];
    if (bad == 0 && clob == 0) {
        snprintf(detail, sizeof(detail), "4T M={0..131} B={0,1,3,4} i8mm=%d 0-ULP exact, ABI clean", has_i8mm);
    } else {
        snprintf(detail, sizeof(detail), "bad=%d clob=0x%llx (%s)", bad, (unsigned long long)clob, first_err);
    }
    report("tp_matmul_q8il & tp_matmul_q8b (4T) 0-ULP parity", bad == 0 && clob == 0, detail);
}

/* --------------------------------------------------------------------------
 * Test 5: model_prepare_fast / model_free idempotence & 0 VMA leaks
 * -------------------------------------------------------------------------- */
static int count_vmas(void) {
    FILE *f = fopen("/proc/self/maps", "r");
    if (!f) return -1;
    int n = 0;
    char line[512];
    while (fgets(line, sizeof(line), f)) n++;
    fclose(f);
    return n;
}

static void test_prepare_fast_leak(const char *model_path) {
    uint64_t clob = 0;
    /* Warm up stdio */
    (void)count_vmas();
    int vma0 = count_vmas();

    int bad = 0;
    for (int cyc = 0; cyc < 3; cyc++) {
        int64_t r_init = (int64_t)call6((void *)model_init, (uint64_t)(uintptr_t)model_path, 0, 0, 0, 0, 0, &clob);
        int64_t r_p1   = (int64_t)call6((void *)model_prepare_fast, 0, 0, 0, 0, 0, 0, &clob);
        int vma_p1     = count_vmas();
        int64_t r_p2   = (int64_t)call6((void *)model_prepare_fast, 0, 0, 0, 0, 0, 0, &clob); /* idempotent */
        int vma_p2     = count_vmas();
        call6((void *)model_free, 0, 0, 0, 0, 0, 0, &clob);
        call6((void *)model_free, 0, 0, 0, 0, 0, 0, &clob); /* idempotent */
        if (r_init != 0 || r_p1 != 0 || r_p2 != 0 || vma_p2 != vma_p1) {
            bad++;
        }
    }
    int vma1 = count_vmas();
    char detail[256];
    snprintf(detail, sizeof(detail), "3 cycles init/prepare(x2)/free(x2): vma %d->%d bad=%d clob=0x%llx",
             vma0, vma1, bad, (unsigned long long)clob);
    report("model_prepare_fast/model_free idempotence & 0 leaks",
           bad == 0 && vma1 <= vma0 && clob == 0, detail);
}

int main(int argc, char **argv) {
    alarm(120);
    int require_i8mm = 0;
    const char *model_path = NULL;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--require-i8mm") == 0) {
            require_i8mm = 1;
        } else if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) {
            model_path = argv[++i];
        }
    }

    int has_i8mm = ((getauxval(AT_HWCAP2) & HWCAP2_I8MM) != 0);
    if (require_i8mm && !has_i8mm) {
        fprintf(stderr, "ERROR: --require-i8mm requested, but HWCAP2_I8MM is absent\n");
        return 2;
    }

    printf("=== Phase 4 Kernel Suite (HWCAP2_I8MM=%d) ===\n", has_i8mm);
    test_repack_guard_page();
    test_quantize_x_q8b_parity();
    test_4way_0ulp_sweep(has_i8mm);
    test_tp_q8il_q8b_mt(has_i8mm);
    if (model_path) {
        test_prepare_fast_leak(model_path);
    }

    printf("\n=== Phase 4 Kernels Summary: %d PASS, %d FAIL ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
