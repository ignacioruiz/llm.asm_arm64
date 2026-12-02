// roofprobe.c — is the Q8 row-streaming matvec LOAD-bound or COMPUTE-bound?
// Streams M rows x K bytes of the real model weights (mmap'd, DRAM-cold) three ways:
//   mode 0: loads only                     -> memory roofline
//   mode 1: loads + SDOT (int acc)         -> + int8 dot
//   mode 2: loads + SDOT + full FP chain   -> == engine 2-block kernel (same op mix)
// Usage: roofprobe <model.asmbin> <offset_hex> <M> <K> <scale_bytes> <iters>
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <arm_neon.h>

static inline uint64_t ns(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec*1000000000ull + t.tv_nsec; }

int main(int argc, char **argv) {
    if (argc < 7) { fprintf(stderr, "usage: %s model off_hex M K scale_b iters\n", argv[0]); return 1; }
    int fd = open(argv[1], O_RDONLY);
    struct stat st; fstat(fd, &st);
    uint8_t *map = mmap(NULL, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) { perror("mmap"); return 2; }
    size_t off = strtoull(argv[2], NULL, 16);
    int M = atoi(argv[3]), K = atoi(argv[4]), sb = atoi(argv[5]), iters = atoi(argv[6]);
    int nb = K / 32, stride = K + nb * sb;
    const uint8_t *W = map + off;

    // deterministic x block (int8) and xs = 1.0f
    int8_t *xq = aligned_alloc(64, K); memset(xq, 0x7f, K);
    float *xs = aligned_alloc(64, nb * 4); for (int i = 0; i < nb; i++) xs[i] = 1.0f;
    volatile float sink = 0.f;

    for (int mode = 1; mode < 4; mode++) {
        float acc = 0.f;
        uint64_t t0 = ns();
        for (int it = 0; it < iters; it++) {
            const uint8_t *row = W;
            for (int r = 0; r < M; r++, row += stride) {
                const int8_t *w = (const int8_t *)row;
                const int8_t *xs8 = xq; const float *xsf = xs; float s24 = 0.f;
                if (mode == 0) {
                    int32x4_t dead = vdupq_n_s32(0);
                    for (int b = 0; b < nb; b++) {
                        int8x16_t w0 = vld1q_s8(w); w += 16;
                        int8x16_t w1 = vld1q_s8(w); w += 16;
                        dead = vaddq_s32(dead, vreinterpretq_s32_s8(w0));   // consume
                        dead = vaddq_s32(dead, vreinterpretq_s32_s8(w1));
                    }
                    s24 += (float)vaddvq_s32(dead);
                } else if (mode == 1) {
                    int32x4_t acc4 = vdupq_n_s32(0);
                    for (int b = 0; b < nb; b++) {
                        int8x16_t w0 = vld1q_s8(w); w += 16;
                        int8x16_t w1 = vld1q_s8(w); w += 16;
                        int8x16_t x0 = vld1q_s8(xs8); xs8 += 16;
                        int8x16_t x1 = vld1q_s8(xs8); xs8 += 16;
                        acc4 = vdotq_s32(acc4, w0, x0);
                        acc4 = vdotq_s32(acc4, w1, x1);
                    }
                    s24 += (float)vaddvq_s32(acc4);   // one convert per ROW (like llama)
                } else if (mode == 3) {
                    // llama NEON SDOT scheme: 2 blocks/iter, per-block scale via fmla into
                    // TWO independent 4-lane f32 accumulators, ONE horizontal add at row end.
                    float32x4_t a0 = vdupq_n_f32(0.f), a1 = vdupq_n_f32(0.f);
                    int b = 0;
                    for (; b + 1 < nb; b += 2) {
                        int8x16_t w0 = vld1q_s8(w); int8x16_t w1 = vld1q_s8(w+16);
                        int8x16_t w2 = vld1q_s8(w+32); int8x16_t w3 = vld1q_s8(w+48); w += 64;
                        int8x16_t x0 = vld1q_s8(xs8); int8x16_t x1 = vld1q_s8(xs8+16);
                        int8x16_t x2 = vld1q_s8(xs8+32); int8x16_t x3 = vld1q_s8(xs8+48); xs8 += 64;
                        int32x4_t d0 = vdotq_s32(vdupq_n_s32(0), w0, x0); d0 = vdotq_s32(d0, w1, x1);
                        int32x4_t d1 = vdotq_s32(vdupq_n_s32(0), w2, x2); d1 = vdotq_s32(d1, w3, x3);
                        a0 = vmlaq_n_f32(a0, vcvtq_f32_s32(d0), xsf[b]);
                        a1 = vmlaq_n_f32(a1, vcvtq_f32_s32(d1), xsf[b+1]);
                    }
                    for (; b < nb; b++) {
                        int8x16_t w0 = vld1q_s8(w); int8x16_t w1 = vld1q_s8(w+16); w += 32;
                        int8x16_t x0 = vld1q_s8(xs8); int8x16_t x1 = vld1q_s8(xs8+16); xs8 += 32;
                        int32x4_t d0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, x0), w1, x1);
                        a0 = vmlaq_n_f32(a0, vcvtq_f32_s32(d0), xsf[b]);
                    }
                    s24 = vaddvq_f32(a0) + vaddvq_f32(a1);
                } else {
                    // engine 2-block kernel: convert + scale + reduce EVERY block
                    int b = 0;
                    for (; b + 1 < nb; b += 2) {
                        int8x16_t w0 = vld1q_s8(w); w += 16; int8x16_t w1 = vld1q_s8(w); w += 16;
                        int8x16_t w2 = vld1q_s8(w); w += 16; int8x16_t w3 = vld1q_s8(w); w += 16;
                        int8x16_t x0 = vld1q_s8(xs8); int8x16_t x1 = vld1q_s8(xs8 + 16);
                        int8x16_t x2 = vld1q_s8(xs8 + 32); int8x16_t x3 = vld1q_s8(xs8 + 48);
                        int32x4_t d0 = vdotq_s32(vdupq_n_s32(0), w0, x0); d0 = vdotq_s32(d0, w1, x1);
                        int32x4_t d1 = vdotq_s32(vdupq_n_s32(0), w2, x2); d1 = vdotq_s32(d1, w3, x3);
                        float32x4_t f0 = vcvtq_f32_s32(d0), f1 = vcvtq_f32_s32(d1);
                        float32x4_t s0 = vdupq_n_f32(xsf[b]), s1 = vdupq_n_f32(xsf[b+1]);
                        f0 = vmulq_f32(f0, s0); f1 = vmulq_f32(f1, s1);
                        s24 += vaddvq_f32(f0);        // serial, order-preserving
                        s24 += vaddvq_f32(f1);
                    }
                    for (; b < nb; b++) {
                        int8x16_t w0 = vld1q_s8(w); w += 16; int8x16_t w1 = vld1q_s8(w); w += 16;
                        int8x16_t x0 = vld1q_s8(xs8 + b*32); int8x16_t x1 = vld1q_s8(xs8 + b*32 + 16);
                        int32x4_t d0 = vdotq_s32(vdupq_n_s32(0), w0, x0); d0 = vdotq_s32(d0, w1, x1);
                        float32x4_t f0 = vmulq_f32(vcvtq_f32_s32(d0), vdupq_n_f32(xsf[b]));
                        s24 += vaddvq_f32(f0);
                    }
                }
                acc += s24;
            }
        }
        uint64_t dt = ns() - t0;
        sink = acc;
        double bytes = (double)M * stride * iters;
        printf("mode%d %-26s %10.2f ms  %7.2f GB/s\n", mode,
               mode==1 ? "loads+SDOT (1 cvt/row)" : mode==2 ? "engine: FP reduce/block" : "llama: fmla, 1 reduce/row",
               dt / 1e6, bytes / dt);
    }
    (void)sink;
    return 0;
}
