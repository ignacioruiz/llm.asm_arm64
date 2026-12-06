/*
 * aarch64/tests/bench_kernels_local.c — Native ARM64 Matmul Kernel Micro-Benchmark.
 *
 * Benchmarks Qwen3-0.6B layer matrix projections (v2 FP16 scales):
 *   - QKV:     M=3072, K=1024  (3.34 MB)
 *   - GATE+UP: M=6144, K=1024  (6.68 MB)
 *   - DOWN:    M=1024, K=3072  (3.34 MB)
 *
 * Across t = {1, 2, 4, 6}, compares:
 *   1. tp_matmul_q8_0  (exact bit-exact v2)
 *   2. tp_matmul_q8il  (Phase 4 A5 4-row interleaved q8il v2)
 *   3. tp_matmul_q8b   (B=4 batched prefill v2, reporting per-token latency & speedup)
 *
 * Link against:
 *   aarch64/build/{sys_linux,strutil,matmul,matmul_i8mm,threads,tp_hal_linux,
 *                  transformer,math,tokenizer,pretok}.o
 */
#define _GNU_SOURCE
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/auxv.h>
#include <time.h>

#ifndef HWCAP2_I8MM
#define HWCAP2_I8MM (1UL << 13)
#endif

extern void matmul_set_fp16(uint64_t is_fp16);
extern void matmul_set_fast(uint64_t on);
extern void matmul_set_i8mm(uint64_t on);
extern uint64_t matmul_get_i8mm(void);
extern void repack_q8_0_to_q8il(const void *src_raw, void *dst_il,
                                uint64_t M, uint64_t K, uint64_t is_fp16);

extern uint64_t tp_init(uint64_t n_threads);
extern void tp_shutdown(void);
extern void tp_matmul_q8_0(const void *W, const float *x, float *out,
                           uint64_t M, uint64_t K);
extern void tp_matmul_q8il(const void *W_il, const float *x, float *out,
                           uint64_t M, uint64_t K);
extern void tp_matmul_q8b(const void *W_il, const float *X_batch, float *out,
                          uint64_t B_M_packed, uint64_t K);

typedef struct {
    const char *name;
    uint64_t M;
    uint64_t K;
} shape_t;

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

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static double median_us(double *samples, int n) {
    qsort(samples, (size_t)n, sizeof(double), cmp_double);
    if (n & 1) return samples[n / 2];
    return 0.5 * (samples[n / 2 - 1] + samples[n / 2]);
}

static void fill_q8_0_v2(uint8_t *buf, uint64_t M, uint64_t K) {
    uint64_t nb = K / 32;
    uint64_t stride = K + nb * 2;
    uint32_t rng = 0x9E3779B9u;
    for (uint64_t r = 0; r < M; r++) {
        int8_t *q = (int8_t *)(buf + r * stride);
        uint16_t *s = (uint16_t *)(buf + r * stride + K);
        for (uint64_t i = 0; i < K; i++) {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            int val = (int)(rng % 255u) - 127;
            q[i] = (int8_t)val;
        }
        for (uint64_t b = 0; b < nb; b++) {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            float sf = 0.005f + 0.0001f * (float)(rng & 0xFFu);
            s[b] = f32_to_f16(sf);
        }
    }
}

static void fill_f32(float *x, uint64_t count) {
    uint32_t rng = 0x12345678u;
    for (uint64_t i = 0; i < count; i++) {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        x[i] = ((float)(int32_t)(rng & 0xFFFFu) / 32768.0f) - 1.0f;
    }
}

int main(void) {
    const shape_t shapes[] = {
        { "QKV",     3072, 1024 },
        { "GATE+UP", 6144, 1024 },
        { "DOWN",    1024, 3072 },
    };
    const int threads_list[] = { 1, 2, 4, 6 };
    const int n_shapes = (int)(sizeof(shapes) / sizeof(shapes[0]));
    const int n_threads = (int)(sizeof(threads_list) / sizeof(threads_list[0]));

    const uint64_t max_M = 6144;
    const uint64_t max_K = 3072;
    const uint64_t B = 4;
    const uint64_t max_w_bytes = 6144ULL * (1024ULL + 64ULL); /* 6,684,672 B */

    void *w_raw_v = NULL, *w_il_v = NULL, *x_v = NULL, *out_v = NULL;
    if (posix_memalign(&w_raw_v, 4096, max_w_bytes) != 0 ||
        posix_memalign(&w_il_v,  4096, max_w_bytes) != 0 ||
        posix_memalign(&x_v,     4096, B * max_K * sizeof(float)) != 0 ||
        posix_memalign(&out_v,   4096, B * max_M * sizeof(float)) != 0) {
        fprintf(stderr, "Allocation failed\n");
        return 1;
    }

    uint8_t *W_raw = (uint8_t *)w_raw_v;
    uint8_t *W_il  = (uint8_t *)w_il_v;
    float   *X     = (float *)x_v;
    float   *out   = (float *)out_v;
    float   *out_ref = (float *)malloc(max_M * sizeof(float));
    if (!out_ref) return 1;

    int has_i8mm = ((getauxval(AT_HWCAP2) & HWCAP2_I8MM) != 0);
    matmul_set_fp16(1);
    matmul_set_fast(0);
    matmul_set_i8mm(has_i8mm ? 1 : 0);

    printf("=== Local ARM64 Kernel Benchmark (Qwen3-0.6B Shapes, v2 FP16 scales) ===\n");
    printf("HWCAP2_I8MM=%d  active_i8mm=%llu  effective BW = weight_bytes / per_tok_time\n",
           has_i8mm, (unsigned long long)matmul_get_i8mm());
    printf("Shapes: QKV(3072x1024, 3.34 MB), GATE+UP(6144x1024, 6.68 MB), DOWN(1024x3072, 3.34 MB)\n\n");

    printf("| %-7s | %2s | %9s | %8s | %9s | %8s | %8s | %10s | %9s | %8s | %8s |\n",
           "Shape", "t",
           "q8_0(us)", "BW(GB/s)",
           "q8il(us)", "BW(GB/s)", "il/q8_0",
           "q8b_B4(us)", "1tok(us)", "BW(GB/s)", "b/il(1t)");
    printf("|%s|%s|%s|%s|%s|%s|%s|%s|%s|%s|%s|\n",
           "---------", "----",
           "-----------", "----------",
           "-----------", "----------", "----------",
           "------------", "-----------", "----------", "----------");

    enum { WARMUP = 5, SAMPLES = 15, INNER = 4 };
    double s_q8[SAMPLES], s_il[SAMPLES], s_b4[SAMPLES];

    for (int si = 0; si < n_shapes; si++) {
        uint64_t M = shapes[si].M;
        uint64_t K = shapes[si].K;
        double weight_bytes = (double)M * (double)(K / 32) * 34.0;
        uint64_t bm_packed = (B << 32) | M;

        fill_q8_0_v2(W_raw, M, K);
        repack_q8_0_to_q8il(W_raw, W_il, M, K, 1);
        fill_f32(X, B * K);

        /* Correctness check at t=1 before benchmarking */
        tp_init(1);
        tp_matmul_q8_0(W_raw, X, out_ref, M, K);
        tp_matmul_q8il(W_il, X, out, M, K);
        double max_diff = 0.0;
        for (uint64_t r = 0; r < M; r++) {
            double d = fabs((double)out[r] - (double)out_ref[r]);
            if (d > max_diff) max_diff = d;
        }
        memcpy(out_ref, out, M * sizeof(float));
        tp_matmul_q8b(W_il, X, out, bm_packed, K);
        int bit_mismatch = (memcmp(out, out_ref, M * sizeof(float)) != 0);
        tp_shutdown();
        if (max_diff > 1e-3 || bit_mismatch) {
            fprintf(stderr, "Verification failed for %s: max_diff=%.3e bit_mismatch=%d\n",
                    shapes[si].name, max_diff, bit_mismatch);
            return 2;
        }

        for (int ti = 0; ti < n_threads; ti++) {
            int t = threads_list[ti];
            uint64_t actual = tp_init((uint64_t)t);
            if ((int)actual != t) {
                fprintf(stderr, "Warning: requested %d threads, got %llu\n",
                        t, (unsigned long long)actual);
            }

            for (int w = 0; w < WARMUP; w++) tp_matmul_q8_0(W_raw, X, out, M, K);
            for (int k = 0; k < SAMPLES; k++) {
                uint64_t t0 = now_ns();
                for (int r = 0; r < INNER; r++) tp_matmul_q8_0(W_raw, X, out, M, K);
                uint64_t t1 = now_ns();
                s_q8[k] = (double)(t1 - t0) / (1000.0 * INNER);
            }

            for (int w = 0; w < WARMUP; w++) tp_matmul_q8il(W_il, X, out, M, K);
            for (int k = 0; k < SAMPLES; k++) {
                uint64_t t0 = now_ns();
                for (int r = 0; r < INNER; r++) tp_matmul_q8il(W_il, X, out, M, K);
                uint64_t t1 = now_ns();
                s_il[k] = (double)(t1 - t0) / (1000.0 * INNER);
            }

            for (int w = 0; w < WARMUP; w++) tp_matmul_q8b(W_il, X, out, bm_packed, K);
            for (int k = 0; k < SAMPLES; k++) {
                uint64_t t0 = now_ns();
                for (int r = 0; r < INNER; r++) tp_matmul_q8b(W_il, X, out, bm_packed, K);
                uint64_t t1 = now_ns();
                s_b4[k] = (double)(t1 - t0) / (1000.0 * INNER);
            }

            tp_shutdown();

            double us_q8 = median_us(s_q8, SAMPLES);
            double us_il = median_us(s_il, SAMPLES);
            double us_b4 = median_us(s_b4, SAMPLES);
            double us_b1 = us_b4 / (double)B;

            double bw_q8 = weight_bytes / (us_q8 * 1000.0);
            double bw_il = weight_bytes / (us_il * 1000.0);
            double bw_b1 = weight_bytes / (us_b1 * 1000.0);

            printf("| %-7s | %2d | %9.1f | %8.2f | %9.1f | %8.2f | %7.2fx | %10.1f | %9.1f | %8.2f | %7.2fx |\n",
                   shapes[si].name, t,
                   us_q8, bw_q8,
                   us_il, bw_il, us_q8 / us_il,
                   us_b4, us_b1, bw_b1, us_il / us_b1);
            fflush(stdout);
        }
    }

    free(out_ref);
    free(w_raw_v);
    free(w_il_v);
    free(x_v);
    free(out_v);
    return 0;
}
