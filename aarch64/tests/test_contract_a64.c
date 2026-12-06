/*
 * aarch64/tests/test_contract_a64.c — Automated AAPCS64 ABI contract suite.
 *
 * Exercises EVERY public function across strutil.s, sys_linux.s, math.s,
 * matmul.s, threads.s, tp_hal_linux.s, tokenizer.s, transformer.s, and prof.s
 * through abi_trampoline(), reporting exact clobbered callee-saved registers
 * (x19-x28, x29, x18, sp, d8-d15).
 *
 * Usage: ./test_contract_a64 <path/to/synth_model.asmbin>
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/auxv.h>
#include <unistd.h>

#ifndef HWCAP2_I8MM
#define HWCAP2_I8MM (1UL << 13)
#endif

#include "abi_trampoline.h"

/* External assembly symbols (all declared as opaque function symbols). */
extern void str_len(void);
extern void str_eq(void);
extern void parse_u64(void);
extern void parse_f32(void);
extern void write_cstr(void);
extern void write_u64(void);
extern void write_f64_2dp(void);

extern void sys_openat_ro(void);
extern void sys_openat_wr(void);
extern void sys_close(void);
extern void sys_fstat(void);
extern void sys_mmap_file(void);
extern void sys_mmap_anon(void);
extern void sys_munmap(void);
extern void sys_write_all(void);
extern void sys_clock_ns(void);
extern void sys_usable_cpus(void);
extern void sys_parse_nodelist(void);
extern void sys_numa_interleave(void);
extern void sys_numa_default(void);
extern void read_stdin_line(void);

extern void fast_expf4(void);
extern void fast_expf_scalar(void);
extern void fast_sincos_f64(void);
extern void fast_sincosf(void);
extern void log_f64(void);
extern void exp_f64(void);
extern void init_rope_freqs(void);
extern void compute_rope_cs(void);
extern void rope_apply(void);
extern void rmsnorm(void);
extern void softmax(void);
extern void silu_mul(void);
extern void vec_add(void);
extern void argmax_f32(void);
extern void sample_top_p(void);

extern void matmul_set_fp16(void);
extern void matmul_set_fast(void);
extern void matmul_set_i8mm(void);
extern void matmul_get_i8mm(void);
extern void quantize_x_q8_0(void);
extern void quantize_x_q8b(void);
extern void repack_q8_0_to_q8il(void);
extern void dequant_row_q8_0(void);
extern void matmul_q8_0_range(void);
extern void matmul_q8_0_range_fast(void);
extern void matmul_q8il_range(void);
extern void matmul_q8il_dotprod(void);
extern void matmul_q8il_i8mm(void);
extern void matmul_q8b_range(void);
extern void matmul_q8b_dotprod(void);
extern void matmul_q8b_i8mm(void);
extern void matmul_f32_range(void);
extern void dot_f32(void);
extern void saxpy_f32(void);

extern void tp_hal_wake(void);
extern void tp_hal_sleep(void);
extern void tp_hal_join(void);
extern void tp_hal_usable_cpus(void);

extern void tp_init(void);
extern void tp_shutdown(void);
extern void tp_matmul_q8_0(void);
extern void tp_matmul_q8il(void);
extern void tp_matmul_q8b(void);
extern void tp_gqa_attn(void);

extern void tok_encode_bpe(void);
extern void tok_build_chat_prompt(void);
extern void tok_write_stdout(void);
extern void pretok_next(void);

extern void model_init(void);
extern void model_prepare_fast(void);
extern void model_free(void);
extern void transformer_forward(void);
extern void transformer_prefill(void);
extern void gqa_attn_range(void);
extern uint8_t g_ctx[];

extern void prof_init(void);
extern void prof_setctx(void);
extern void prof_lap(void);
extern void prof_dump(void);

static int g_pass = 0;
static int g_fail = 0;

static void check_abi(const char *name, abi_call_t *c) {
    abi_trampoline(c);
    if (c->gpr_clob == 0 && c->fpr_clob == 0) {
        printf("[PASS] %-36s\n", name);
        g_pass++;
    } else {
        char regs[256];
        abi_format_clobbers(c->gpr_clob, c->fpr_clob, regs, sizeof(regs));
        printf("[FAIL] %-36s clobbered: %s (gpr=0x%x fpr=0x%x)\n",
               name, regs, c->gpr_clob, c->fpr_clob);
        g_fail++;
    }
}

static void drain_fd_nonblock(int fd) {
    char tmp[512];
    while (read(fd, tmp, sizeof(tmp)) > 0) {}
}

static uint16_t f32_to_f16(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <synth_model.asmbin> [--require-i8mm]\n", argv[0]);
        return 2;
    }
    const char *model_path = argv[1];
    int require_i8mm = (argc >= 3 && strcmp(argv[2], "--require-i8mm") == 0);
    int has_i8mm = ((getauxval(AT_HWCAP2) & HWCAP2_I8MM) != 0);
    if (require_i8mm && !has_i8mm) {
        fprintf(stderr, "ERROR: --require-i8mm specified, but HWCAP2_I8MM not present\n");
        return 2;
    }
    alarm(60);

    int pfd[2];
    if (pipe(pfd) != 0) { perror("pipe"); return 2; }
    fcntl(pfd[0], F_SETFL, O_NONBLOCK);

    /* ==================== 1. strutil.s ==================== */
    {
        abi_call_t c;
        memset(&c, 0, sizeof(c));
        c.fn = (void *)str_len;
        c.x[0] = (uint64_t)"hello world";
        check_abi("str_len", &c);

        memset(&c, 0, sizeof(c));
        c.fn = (void *)str_eq;
        c.x[0] = (uint64_t)"abc";
        c.x[1] = (uint64_t)"abc";
        check_abi("str_eq", &c);

        memset(&c, 0, sizeof(c));
        c.fn = (void *)parse_u64;
        c.x[0] = (uint64_t)"123456";
        check_abi("parse_u64", &c);

        memset(&c, 0, sizeof(c));
        c.fn = (void *)parse_f32;
        c.x[0] = (uint64_t)"-12.34";
        check_abi("parse_f32", &c);

        memset(&c, 0, sizeof(c));
        c.fn = (void *)write_cstr;
        c.x[0] = (uint64_t)pfd[1];
        c.x[1] = (uint64_t)"hi";
        check_abi("write_cstr", &c);
        drain_fd_nonblock(pfd[0]);

        memset(&c, 0, sizeof(c));
        c.fn = (void *)write_u64;
        c.x[0] = (uint64_t)pfd[1];
        c.x[1] = 987654321ULL;
        check_abi("write_u64", &c);
        drain_fd_nonblock(pfd[0]);

        memset(&c, 0, sizeof(c));
        c.fn = (void *)write_f64_2dp;
        c.x[0] = (uint64_t)pfd[1];
        abi_set_d(&c, 0, 123.45);
        check_abi("write_f64_2dp", &c);
        drain_fd_nonblock(pfd[0]);
    }

    /* ==================== 2. sys_linux.s ==================== */
    {
        abi_call_t c;
        const char *tmpfile = "/tmp/test_contract_a64_tmp.bin";
        uint8_t statbuf[128];

        memset(&c, 0, sizeof(c));
        c.fn = (void *)sys_openat_wr;
        c.x[0] = (uint64_t)tmpfile;
        check_abi("sys_openat_wr", &c);
        int wfd = (int)(int64_t)c.ret_x0;

        char page[64];
        memset(page, 'A', sizeof(page));
        memset(&c, 0, sizeof(c));
        c.fn = (void *)sys_write_all;
        c.x[0] = (uint64_t)wfd;
        c.x[1] = (uint64_t)page;
        c.x[2] = sizeof(page);
        check_abi("sys_write_all", &c);

        memset(&c, 0, sizeof(c));
        c.fn = (void *)sys_close;
        c.x[0] = (uint64_t)wfd;
        check_abi("sys_close", &c);

        memset(&c, 0, sizeof(c));
        c.fn = (void *)sys_openat_ro;
        c.x[0] = (uint64_t)tmpfile;
        check_abi("sys_openat_ro", &c);
        int rfd = (int)(int64_t)c.ret_x0;

        memset(&c, 0, sizeof(c));
        c.fn = (void *)sys_fstat;
        c.x[0] = (uint64_t)rfd;
        c.x[1] = (uint64_t)statbuf;
        check_abi("sys_fstat", &c);

        memset(&c, 0, sizeof(c));
        c.fn = (void *)sys_mmap_file;
        c.x[0] = 64;
        c.x[1] = (uint64_t)rfd;
        check_abi("sys_mmap_file", &c);
        void *fmap = (void *)c.ret_x0;
        close(rfd);
        unlink(tmpfile);

        memset(&c, 0, sizeof(c));
        c.fn = (void *)sys_munmap;
        c.x[0] = (uint64_t)fmap;
        c.x[1] = 64;
        check_abi("sys_munmap (file)", &c);

        memset(&c, 0, sizeof(c));
        c.fn = (void *)sys_mmap_anon;
        c.x[0] = 4096;
        check_abi("sys_mmap_anon", &c);
        void *amap = (void *)c.ret_x0;

        memset(&c, 0, sizeof(c));
        c.fn = (void *)sys_munmap;
        c.x[0] = (uint64_t)amap;
        c.x[1] = 4096;
        check_abi("sys_munmap (anon)", &c);

        memset(&c, 0, sizeof(c));
        c.fn = (void *)sys_clock_ns;
        check_abi("sys_clock_ns", &c);

        memset(&c, 0, sizeof(c));
        c.fn = (void *)sys_usable_cpus;
        check_abi("sys_usable_cpus", &c);

        memset(&c, 0, sizeof(c));
        c.fn = (void *)sys_parse_nodelist;
        c.x[0] = (uint64_t)"0,2-3\n";
        check_abi("sys_parse_nodelist", &c);

        memset(&c, 0, sizeof(c));
        c.fn = (void *)sys_numa_interleave;
        check_abi("sys_numa_interleave", &c);

        memset(&c, 0, sizeof(c));
        c.fn = (void *)sys_numa_default;
        check_abi("sys_numa_default", &c);

        /* read_stdin_line: temporarily redirect fd 0 from a pipe */
        int ipipe[2];
        if (pipe(ipipe) == 0) {
            const char *line = "hello\n";
            (void)write(ipipe[1], line, strlen(line));
            close(ipipe[1]);
            int saved_stdin = dup(0);
            dup2(ipipe[0], 0);
            close(ipipe[0]);
            char linebuf[64];
            memset(&c, 0, sizeof(c));
            c.fn = (void *)read_stdin_line;
            c.x[0] = (uint64_t)linebuf;
            c.x[1] = sizeof(linebuf);
            check_abi("read_stdin_line", &c);
            dup2(saved_stdin, 0);
            close(saved_stdin);
        }
    }

    /* ==================== 3. math.s ==================== */
    {
        abi_call_t c;
        double inv_freq[32];
        float cos_b[32], sin_b[32];
        float vec1[64], vec2[64], out1[64], w1[64];
        float logits[16], probs[16];
        uint64_t rng = 42;

        for (int i = 0; i < 64; i++) {
            vec1[i] = 0.1f * (float)(i - 32);
            vec2[i] = 0.05f * (float)(i + 1);
            w1[i] = 1.0f + 0.01f * (float)i;
        }
        for (int i = 0; i < 16; i++) logits[i] = 0.25f * (float)i;

        memset(&c, 0, sizeof(c));
        c.fn = (void *)fast_expf4;
        abi_set_f4(&c, 0, 0.0f, 1.0f, -1.0f, 2.0f);
        check_abi("fast_expf4", &c);

        memset(&c, 0, sizeof(c));
        c.fn = (void *)fast_expf_scalar;
        abi_set_s(&c, 0, 1.5f);
        check_abi("fast_expf_scalar", &c);

        memset(&c, 0, sizeof(c));
        c.fn = (void *)fast_sincos_f64;
        abi_set_d(&c, 0, 1.234567);
        check_abi("fast_sincos_f64", &c);

        memset(&c, 0, sizeof(c));
        c.fn = (void *)fast_sincosf;
        abi_set_s(&c, 0, 1.2345f);
        check_abi("fast_sincosf", &c);

        memset(&c, 0, sizeof(c));
        c.fn = (void *)log_f64;
        abi_set_d(&c, 0, 1000000.0);
        check_abi("log_f64", &c);

        memset(&c, 0, sizeof(c));
        c.fn = (void *)exp_f64;
        abi_set_d(&c, 0, -0.5);
        check_abi("exp_f64", &c);

        memset(&c, 0, sizeof(c));
        c.fn = (void *)init_rope_freqs;
        c.x[0] = (uint64_t)inv_freq;
        c.x[1] = 32;
        abi_set_s(&c, 0, 1000000.0f);
        check_abi("init_rope_freqs", &c);

        memset(&c, 0, sizeof(c));
        c.fn = (void *)compute_rope_cs;
        c.x[0] = (uint64_t)cos_b;
        c.x[1] = (uint64_t)sin_b;
        c.x[2] = (uint64_t)inv_freq;
        c.x[3] = 16;
        c.x[4] = 5;
        check_abi("compute_rope_cs", &c);

        memset(&c, 0, sizeof(c));
        c.fn = (void *)rope_apply;
        c.x[0] = (uint64_t)vec1;
        c.x[1] = (uint64_t)cos_b;
        c.x[2] = (uint64_t)sin_b;
        c.x[3] = 2;
        c.x[4] = 32;
        check_abi("rope_apply", &c);

        memset(&c, 0, sizeof(c));
        c.fn = (void *)rmsnorm;
        c.x[0] = (uint64_t)out1;
        c.x[1] = (uint64_t)vec1;
        c.x[2] = (uint64_t)w1;
        c.x[3] = 64;
        abi_set_s(&c, 0, 1e-6f);
        check_abi("rmsnorm", &c);

        memset(&c, 0, sizeof(c));
        c.fn = (void *)softmax;
        c.x[0] = (uint64_t)logits;
        c.x[1] = 15; /* vector + scalar tail */
        check_abi("softmax", &c);

        memset(&c, 0, sizeof(c));
        c.fn = (void *)silu_mul;
        c.x[0] = (uint64_t)vec1;
        c.x[1] = (uint64_t)vec2;
        c.x[2] = 64;
        check_abi("silu_mul", &c);

        memset(&c, 0, sizeof(c));
        c.fn = (void *)vec_add;
        c.x[0] = (uint64_t)vec1;
        c.x[1] = (uint64_t)vec2;
        c.x[2] = 64;
        check_abi("vec_add", &c);

        memset(&c, 0, sizeof(c));
        c.fn = (void *)argmax_f32;
        c.x[0] = (uint64_t)logits;
        c.x[1] = 3;
        check_abi("argmax_f32 (scalar n=3)", &c);

        memset(&c, 0, sizeof(c));
        c.fn = (void *)argmax_f32;
        c.x[0] = (uint64_t)vec2;
        c.x[1] = 19;
        check_abi("argmax_f32 (vec+tail n=19)", &c);

        for (int i = 0; i < 16; i++) logits[i] = 0.25f * (float)i;
        memset(&c, 0, sizeof(c));
        c.fn = (void *)sample_top_p;
        c.x[0] = (uint64_t)logits;
        c.x[1] = (uint64_t)probs;
        c.x[2] = 16;
        c.x[3] = (uint64_t)&rng;
        abi_set_s(&c, 0, 0.8f);
        abi_set_s(&c, 1, 0.95f);
        check_abi("sample_top_p (topp=0.95)", &c);

        memset(&c, 0, sizeof(c));
        c.fn = (void *)sample_top_p;
        c.x[0] = (uint64_t)logits;
        c.x[1] = (uint64_t)probs;
        c.x[2] = 16;
        c.x[3] = (uint64_t)&rng;
        abi_set_s(&c, 0, 0.8f);
        abi_set_s(&c, 1, 1.0f);
        check_abi("sample_top_p (topp=1.0)", &c);
    }

    /* ==================== 4. matmul.s ==================== */
    /* Build 4x64 Q8_0 matrices in v1 (fp32 scales) and v2 (fp16 scales). */
    const uint64_t K = 64, M = 4;
    const uint64_t nb = K / 32;
    const uint64_t stride_v1 = K + nb * 4;
    const uint64_t stride_v2 = K + nb * 2;
    uint8_t W_v1[5 * (64 + 8)];
    uint8_t W_v2[5 * (64 + 4)];
    uint8_t W_il_v1[2 * 2 * 144]; /* 2 panels (M=5) x nb=2 x 144B */
    uint8_t W_il_v2[2 * 2 * 136]; /* 2 panels (M=5) x nb=2 x 136B */
    float x_vec[64], y_out[64];
    float x_batch[4 * 64], y_batch[4 * 8];
    const uint64_t M_il = 5;

    for (uint64_t i = 0; i < K; i++) x_vec[i] = 0.1f * (float)((int)i - 32);
    for (uint64_t t = 0; t < 4; t++) {
        for (uint64_t i = 0; i < K; i++) {
            x_batch[t * K + i] = 0.1f * (float)((int)i - 32 + (int)t * 3);
        }
    }
    for (uint64_t r = 0; r < M_il; r++) {
        uint8_t *rv1 = W_v1 + r * stride_v1;
        uint8_t *rv2 = W_v2 + r * stride_v2;
        for (uint64_t i = 0; i < K; i++) {
            int8_t v = (int8_t)(((r * 17 + i * 7) % 127) - 63);
            rv1[i] = (uint8_t)v;
            rv2[i] = (uint8_t)v;
        }
        for (uint64_t b = 0; b < nb; b++) {
            float sc = 0.01f * (float)(r + b + 1);
            uint16_t sc16 = f32_to_f16(sc);
            memcpy(rv1 + K + b * 4, &sc, 4);
            memcpy(rv2 + K + b * 2, &sc16, 2);
        }
    }

    {
        abi_call_t c;

        memset(&c, 0, sizeof(c));
        c.fn = (void *)matmul_set_fp16;
        c.x[0] = 0;
        check_abi("matmul_set_fp16(0)", &c);

        memset(&c, 0, sizeof(c));
        c.fn = (void *)matmul_set_fast;
        c.x[0] = 0;
        check_abi("matmul_set_fast(0)", &c);

        memset(&c, 0, sizeof(c));
        c.fn = (void *)quantize_x_q8_0;
        c.x[0] = (uint64_t)x_vec;
        c.x[1] = K;
        check_abi("quantize_x_q8_0", &c);

        memset(&c, 0, sizeof(c));
        c.fn = (void *)dequant_row_q8_0;
        c.x[0] = (uint64_t)W_v1;
        c.x[1] = (uint64_t)y_out;
        c.x[2] = K;
        check_abi("dequant_row_q8_0 (v1)", &c);

        /* v1 exact */
        memset(&c, 0, sizeof(c));
        c.fn = (void *)matmul_q8_0_range;
        c.x[0] = (uint64_t)W_v1;
        c.x[1] = (uint64_t)x_vec;
        c.x[2] = (uint64_t)y_out;
        c.x[3] = K;
        c.x[4] = 0;
        c.x[5] = M;
        check_abi("matmul_q8_0_range (exact, v1)", &c);

        /* v1 fast via dispatch */
        memset(&c, 0, sizeof(c));
        c.fn = (void *)matmul_set_fast;
        c.x[0] = 1;
        abi_trampoline(&c);

        memset(&c, 0, sizeof(c));
        c.fn = (void *)matmul_q8_0_range;
        c.x[0] = (uint64_t)W_v1;
        c.x[1] = (uint64_t)x_vec;
        c.x[2] = (uint64_t)y_out;
        c.x[3] = K;
        c.x[4] = 0;
        c.x[5] = M;
        check_abi("matmul_q8_0_range (fast, v1)", &c);

        memset(&c, 0, sizeof(c));
        c.fn = (void *)matmul_q8_0_range_fast;
        c.x[0] = (uint64_t)W_v1;
        c.x[1] = (uint64_t)x_vec;
        c.x[2] = (uint64_t)y_out;
        c.x[3] = K;
        c.x[4] = 0;
        c.x[5] = M;
        check_abi("matmul_q8_0_range_fast (v1)", &c);

        memset(&c, 0, sizeof(c));
        c.fn = (void *)matmul_f32_range;
        c.x[0] = (uint64_t)W_v1;
        c.x[1] = (uint64_t)x_vec;
        c.x[2] = (uint64_t)y_out;
        c.x[3] = K;
        c.x[4] = 0;
        c.x[5] = M;
        check_abi("matmul_f32_range (v1)", &c);

        /* Switch to v2 (fp16 scales) */
        memset(&c, 0, sizeof(c));
        c.fn = (void *)matmul_set_fp16;
        c.x[0] = 1;
        check_abi("matmul_set_fp16(1)", &c);

        memset(&c, 0, sizeof(c));
        c.fn = (void *)dequant_row_q8_0;
        c.x[0] = (uint64_t)W_v2;
        c.x[1] = (uint64_t)y_out;
        c.x[2] = K;
        check_abi("dequant_row_q8_0 (v2)", &c);

        /* v2 fast via dispatch */
        memset(&c, 0, sizeof(c));
        c.fn = (void *)matmul_q8_0_range;
        c.x[0] = (uint64_t)W_v2;
        c.x[1] = (uint64_t)x_vec;
        c.x[2] = (uint64_t)y_out;
        c.x[3] = K;
        c.x[4] = 0;
        c.x[5] = M;
        check_abi("matmul_q8_0_range (fast, v2)", &c);

        memset(&c, 0, sizeof(c));
        c.fn = (void *)matmul_q8_0_range_fast;
        c.x[0] = (uint64_t)W_v2;
        c.x[1] = (uint64_t)x_vec;
        c.x[2] = (uint64_t)y_out;
        c.x[3] = K;
        c.x[4] = 0;
        c.x[5] = M;
        check_abi("matmul_q8_0_range_fast (v2)", &c);

        /* v2 exact */
        memset(&c, 0, sizeof(c));
        c.fn = (void *)matmul_set_fast;
        c.x[0] = 0;
        abi_trampoline(&c);

        memset(&c, 0, sizeof(c));
        c.fn = (void *)matmul_q8_0_range;
        c.x[0] = (uint64_t)W_v2;
        c.x[1] = (uint64_t)x_vec;
        c.x[2] = (uint64_t)y_out;
        c.x[3] = K;
        c.x[4] = 0;
        c.x[5] = M;
        check_abi("matmul_q8_0_range (exact, v2)", &c);

        memset(&c, 0, sizeof(c));
        c.fn = (void *)matmul_f32_range;
        c.x[0] = (uint64_t)W_v2;
        c.x[1] = (uint64_t)x_vec;
        c.x[2] = (uint64_t)y_out;
        c.x[3] = K;
        c.x[4] = 0;
        c.x[5] = M;
        check_abi("matmul_f32_range (v2)", &c);

        memset(&c, 0, sizeof(c));
        c.fn = (void *)dot_f32;
        c.x[0] = (uint64_t)x_vec;
        c.x[1] = (uint64_t)y_out;
        c.x[2] = K;
        check_abi("dot_f32", &c);

        memset(&c, 0, sizeof(c));
        c.fn = (void *)saxpy_f32;
        c.x[0] = (uint64_t)y_out;
        c.x[1] = (uint64_t)x_vec;
        c.x[2] = K;
        abi_set_s(&c, 0, 0.5f);
        check_abi("saxpy_f32", &c);

        /* Phase 4A/4B: q8il / q8b / i8mm kernels */
        memset(&c, 0, sizeof(c));
        c.fn = (void *)matmul_set_i8mm;
        c.x[0] = 0;
        check_abi("matmul_set_i8mm(0)", &c);

        memset(&c, 0, sizeof(c));
        c.fn = (void *)matmul_get_i8mm;
        check_abi("matmul_get_i8mm", &c);

        memset(&c, 0, sizeof(c));
        c.fn = (void *)repack_q8_0_to_q8il;
        c.x[0] = (uint64_t)W_v1;
        c.x[1] = (uint64_t)W_il_v1;
        c.x[2] = M_il;
        c.x[3] = K;
        c.x[4] = 0;
        check_abi("repack_q8_0_to_q8il (v1, M=5)", &c);

        memset(&c, 0, sizeof(c));
        c.fn = (void *)repack_q8_0_to_q8il;
        c.x[0] = (uint64_t)W_v2;
        c.x[1] = (uint64_t)W_il_v2;
        c.x[2] = M_il;
        c.x[3] = K;
        c.x[4] = 1;
        check_abi("repack_q8_0_to_q8il (v2, M=5)", &c);

        memset(&c, 0, sizeof(c));
        c.fn = (void *)quantize_x_q8b;
        c.x[0] = (uint64_t)x_batch;
        c.x[1] = 3;
        c.x[2] = K;
        check_abi("quantize_x_q8b (B=3)", &c);

        memset(&c, 0, sizeof(c));
        c.fn = (void *)quantize_x_q8b;
        c.x[0] = (uint64_t)x_batch;
        c.x[1] = 4;
        c.x[2] = K;
        check_abi("quantize_x_q8b (B=4)", &c);

        /* v1 q8il / q8b dotprod (and i8mm when available) */
        memset(&c, 0, sizeof(c));
        c.fn = (void *)matmul_set_fp16;
        c.x[0] = 0;
        abi_trampoline(&c);

        memset(&c, 0, sizeof(c));
        c.fn = (void *)matmul_q8il_dotprod;
        c.x[0] = (uint64_t)W_il_v1;
        c.x[1] = 0;
        c.x[2] = (uint64_t)y_out;
        c.x[3] = K;
        c.x[4] = 1;
        c.x[5] = M_il;
        check_abi("matmul_q8il_dotprod (v1, partial)", &c);

        memset(&c, 0, sizeof(c));
        c.fn = (void *)matmul_q8b_dotprod;
        c.x[0] = (uint64_t)W_il_v1;
        c.x[1] = (3ULL << 32) | M_il;
        c.x[2] = (uint64_t)y_batch;
        c.x[3] = K;
        c.x[4] = 1;
        c.x[5] = M_il;
        check_abi("matmul_q8b_dotprod (v1, B=3)", &c);

        if (has_i8mm) {
            memset(&c, 0, sizeof(c));
            c.fn = (void *)matmul_q8il_i8mm;
            c.x[0] = (uint64_t)W_il_v1;
            c.x[1] = 0;
            c.x[2] = (uint64_t)y_out;
            c.x[3] = K;
            c.x[4] = 1;
            c.x[5] = M_il;
            check_abi("matmul_q8il_i8mm (v1, partial)", &c);

            memset(&c, 0, sizeof(c));
            c.fn = (void *)matmul_q8b_i8mm;
            c.x[0] = (uint64_t)W_il_v1;
            c.x[1] = (3ULL << 32) | M_il;
            c.x[2] = (uint64_t)y_batch;
            c.x[3] = K;
            c.x[4] = 1;
            c.x[5] = M_il;
            check_abi("matmul_q8b_i8mm (v1, B=3)", &c);
        }

        /* v2 q8il / q8b dotprod & dispatch (and i8mm when available) */
        memset(&c, 0, sizeof(c));
        c.fn = (void *)matmul_set_fp16;
        c.x[0] = 1;
        abi_trampoline(&c);

        memset(&c, 0, sizeof(c));
        c.fn = (void *)matmul_q8il_dotprod;
        c.x[0] = (uint64_t)W_il_v2;
        c.x[1] = 0;
        c.x[2] = (uint64_t)y_out;
        c.x[3] = K;
        c.x[4] = 0;
        c.x[5] = M_il;
        check_abi("matmul_q8il_dotprod (v2, M=5)", &c);

        memset(&c, 0, sizeof(c));
        c.fn = (void *)matmul_q8b_dotprod;
        c.x[0] = (uint64_t)W_il_v2;
        c.x[1] = (4ULL << 32) | M_il;
        c.x[2] = (uint64_t)y_batch;
        c.x[3] = K;
        c.x[4] = 0;
        c.x[5] = M_il;
        check_abi("matmul_q8b_dotprod (v2, B=4)", &c);

        memset(&c, 0, sizeof(c));
        c.fn = (void *)matmul_q8il_range;
        c.x[0] = (uint64_t)W_il_v2;
        c.x[1] = 0;
        c.x[2] = (uint64_t)y_out;
        c.x[3] = K;
        c.x[4] = 0;
        c.x[5] = M_il;
        check_abi("matmul_q8il_range (dotprod)", &c);

        memset(&c, 0, sizeof(c));
        c.fn = (void *)matmul_q8b_range;
        c.x[0] = (uint64_t)W_il_v2;
        c.x[1] = (4ULL << 32) | M_il;
        c.x[2] = (uint64_t)y_batch;
        c.x[3] = K;
        c.x[4] = 0;
        c.x[5] = M_il;
        check_abi("matmul_q8b_range (dotprod)", &c);

        if (has_i8mm) {
            memset(&c, 0, sizeof(c));
            c.fn = (void *)matmul_set_i8mm;
            c.x[0] = 1;
            check_abi("matmul_set_i8mm(1)", &c);

            memset(&c, 0, sizeof(c));
            c.fn = (void *)matmul_q8il_i8mm;
            c.x[0] = (uint64_t)W_il_v2;
            c.x[1] = 0;
            c.x[2] = (uint64_t)y_out;
            c.x[3] = K;
            c.x[4] = 0;
            c.x[5] = M_il;
            check_abi("matmul_q8il_i8mm (v2, M=5)", &c);

            memset(&c, 0, sizeof(c));
            c.fn = (void *)matmul_q8b_i8mm;
            c.x[0] = (uint64_t)W_il_v2;
            c.x[1] = (4ULL << 32) | M_il;
            c.x[2] = (uint64_t)y_batch;
            c.x[3] = K;
            c.x[4] = 0;
            c.x[5] = M_il;
            check_abi("matmul_q8b_i8mm (v2, B=4)", &c);

            memset(&c, 0, sizeof(c));
            c.fn = (void *)matmul_q8il_range;
            c.x[0] = (uint64_t)W_il_v2;
            c.x[1] = 0;
            c.x[2] = (uint64_t)y_out;
            c.x[3] = K;
            c.x[4] = 0;
            c.x[5] = M_il;
            check_abi("matmul_q8il_range (i8mm)", &c);

            memset(&c, 0, sizeof(c));
            c.fn = (void *)matmul_q8b_range;
            c.x[0] = (uint64_t)W_il_v2;
            c.x[1] = (4ULL << 32) | M_il;
            c.x[2] = (uint64_t)y_batch;
            c.x[3] = K;
            c.x[4] = 0;
            c.x[5] = M_il;
            check_abi("matmul_q8b_range (i8mm)", &c);
        }
    }

    /* ==================== 5. tp_hal_linux.s ==================== */
    {
        abi_call_t c;
        uint32_t fut = 7;

        memset(&c, 0, sizeof(c));
        c.fn = (void *)tp_hal_wake;
        c.x[0] = (uint64_t)&fut;
        check_abi("tp_hal_wake", &c);

        memset(&c, 0, sizeof(c));
        c.fn = (void *)tp_hal_sleep;
        c.x[0] = (uint64_t)&fut;
        c.x[1] = 8; /* mismatch -> immediate EAGAIN */
        check_abi("tp_hal_sleep (EAGAIN)", &c);

        uint32_t ctid_zero = 0;
        memset(&c, 0, sizeof(c));
        c.fn = (void *)tp_hal_join;
        c.x[0] = (uint64_t)&ctid_zero;
        check_abi("tp_hal_join (ctid==0)", &c);

        memset(&c, 0, sizeof(c));
        c.fn = (void *)tp_hal_usable_cpus;
        check_abi("tp_hal_usable_cpus", &c);
    }

    /* ==================== 6. prof.s ==================== */
    {
        abi_call_t c;
        memset(&c, 0, sizeof(c));
        c.fn = (void *)prof_init;
        check_abi("prof_init", &c);

        memset(&c, 0, sizeof(c));
        c.fn = (void *)prof_setctx;
        c.x[0] = 0;
        check_abi("prof_setctx", &c);

        memset(&c, 0, sizeof(c));
        c.fn = (void *)prof_lap;
        c.x[0] = 0;
        check_abi("prof_lap", &c);

        /* Redirect stdout & stderr to /dev/null around prof_dump */
        fflush(stdout);
        fflush(stderr);
        int devnull = open("/dev/null", O_WRONLY);
        int saved_out = dup(1);
        int saved_err = dup(2);
        if (devnull >= 0) {
            dup2(devnull, 1);
            dup2(devnull, 2);
            close(devnull);
        }
        memset(&c, 0, sizeof(c));
        c.fn = (void *)prof_dump;
        abi_trampoline(&c);
        dup2(saved_out, 1);
        dup2(saved_err, 2);
        close(saved_out);
        close(saved_err);

        if (c.gpr_clob == 0 && c.fpr_clob == 0) {
            printf("[PASS] %-36s\n", "prof_dump");
            g_pass++;
        } else {
            char regs[256];
            abi_format_clobbers(c.gpr_clob, c.fpr_clob, regs, sizeof(regs));
            printf("[FAIL] %-36s clobbered: %s (gpr=0x%x fpr=0x%x)\n",
                   "prof_dump", regs, c.gpr_clob, c.fpr_clob);
            g_fail++;
        }
    }

    /* ==================== 7. transformer.s + tokenizer.s + threads.s ==================== */
    {
        abi_call_t c;

        /* Start pool with 1 thread so transformer_forward won't wait on dead workers */
        memset(&c, 0, sizeof(c));
        c.fn = (void *)tp_init;
        c.x[0] = 1;
        check_abi("tp_init(1)", &c);

        /* model_init on nonexistent path */
        memset(&c, 0, sizeof(c));
        c.fn = (void *)model_init;
        c.x[0] = (uint64_t)"/nonexistent_model_path_12345";
        c.x[1] = 0;
        check_abi("model_init (nonexistent)", &c);

        /* model_init on valid synthetic .asmbin */
        memset(&c, 0, sizeof(c));
        c.fn = (void *)model_init;
        c.x[0] = (uint64_t)model_path;
        c.x[1] = 0;
        check_abi("model_init (valid)", &c);
        if ((int64_t)c.ret_x0 != 0) {
            fprintf(stderr, "ERROR: model_init(%s) failed with %lld\n",
                    model_path, (long long)(int64_t)c.ret_x0);
            return 2;
        }

        /* pretok.s + tokenizer.s */
        {
            const char *samples[] = {
                "Hello's world 123!",
                "   \n  caf\xC3\xA9 \xE4\xBD\xA0\xE5\xA5\xBD \xFF\xE2\x82",
            };
            for (int si = 0; si < 2; si++) {
                uint64_t slen = strlen(samples[si]);
                uint64_t pos = 0;
                uint32_t gpr_or = 0, fpr_or = 0;
                while (pos < slen) {
                    memset(&c, 0, sizeof(c));
                    c.fn = (void *)pretok_next;
                    c.x[0] = (uint64_t)samples[si];
                    c.x[1] = pos;
                    c.x[2] = slen;
                    abi_trampoline(&c);
                    gpr_or |= c.gpr_clob;
                    fpr_or |= c.fpr_clob;
                    if (c.ret_x0 <= pos || c.ret_x0 > slen) break;
                    pos = c.ret_x0;
                }
                const char *lbl = (si == 0) ? "pretok_next (ASCII/contr)" : "pretok_next (UTF-8/invalid)";
                if (gpr_or == 0 && fpr_or == 0 && pos == slen) {
                    printf("[PASS] %-36s\n", lbl);
                    g_pass++;
                } else {
                    char regs[256];
                    abi_format_clobbers(gpr_or, fpr_or, regs, sizeof(regs));
                    printf("[FAIL] %-36s clobbered: %s (pos=%llu/%llu)\n",
                           lbl, regs, (unsigned long long)pos, (unsigned long long)slen);
                    g_fail++;
                }
            }
        }

        uint32_t toks[64];
        memset(&c, 0, sizeof(c));
        c.fn = (void *)tok_encode_bpe;
        c.x[0] = (uint64_t)"hi ok";
        c.x[1] = 5;
        c.x[2] = (uint64_t)toks;
        c.x[3] = 64;
        check_abi("tok_encode_bpe", &c);

        memset(&c, 0, sizeof(c));
        c.fn = (void *)tok_build_chat_prompt;
        c.x[0] = (uint64_t)"hi ok";
        c.x[1] = (uint64_t)toks;
        c.x[2] = 64;
        c.x[3] = 0; /* chat mode */
        c.x[4] = 0; /* think=0 */
        check_abi("tok_build_chat_prompt (chat)", &c);

        memset(&c, 0, sizeof(c));
        c.fn = (void *)tok_build_chat_prompt;
        c.x[0] = (uint64_t)"hi ok";
        c.x[1] = (uint64_t)toks;
        c.x[2] = 64;
        c.x[3] = 1; /* raw mode */
        c.x[4] = 0;
        check_abi("tok_build_chat_prompt (raw)", &c);

        /* tok_write_stdout with stdout redirected to /dev/null */
        fflush(stdout);
        int devnull = open("/dev/null", O_WRONLY);
        int saved_out = dup(1);
        if (devnull >= 0) { dup2(devnull, 1); close(devnull); }
        memset(&c, 0, sizeof(c));
        c.fn = (void *)tok_write_stdout;
        c.x[0] = 65;
        abi_trampoline(&c);
        dup2(saved_out, 1);
        close(saved_out);
        if (c.gpr_clob == 0 && c.fpr_clob == 0) {
            printf("[PASS] %-36s\n", "tok_write_stdout");
            g_pass++;
        } else {
            char regs[256];
            abi_format_clobbers(c.gpr_clob, c.fpr_clob, regs, sizeof(regs));
            printf("[FAIL] %-36s clobbered: %s (gpr=0x%x fpr=0x%x)\n",
                   "tok_write_stdout", regs, c.gpr_clob, c.fpr_clob);
            g_fail++;
        }

        /* transformer_forward */
        memset(&c, 0, sizeof(c));
        c.fn = (void *)transformer_forward;
        c.x[0] = 65; /* token_id */
        c.x[1] = 0;  /* pos */
        c.x[2] = 1;  /* compute_logits */
        check_abi("transformer_forward", &c);

        /* Read model dims from g_ctx for gqa_attn_range / tp_gqa_attn */
        uint64_t n_heads = 0, n_kv_heads = 0, head_dim = 0;
        memcpy(&n_heads,    g_ctx + 112, 8); /* CTX_N_HEADS */
        memcpy(&n_kv_heads, g_ctx + 120, 8); /* CTX_N_KV_HEADS */
        memcpy(&head_dim,   g_ctx + 128, 8); /* CTX_HEAD_DIM */
        uint64_t gqa_ratio = n_heads / (n_kv_heads ? n_kv_heads : 1);
        float att_scale = 1.0f / sqrtf((float)head_dim);
        uint32_t att_bits = 0;
        memcpy(&att_bits, &att_scale, 4);
        uint64_t packed = (gqa_ratio << 32) | (uint64_t)att_bits;

        memset(&c, 0, sizeof(c));
        c.fn = (void *)gqa_attn_range;
        c.x[0] = 0;
        c.x[1] = 0;
        c.x[2] = packed;
        c.x[3] = 0;
        c.x[4] = n_heads;
        check_abi("gqa_attn_range", &c);

        /* threads.s: 1-thread paths */
        memset(&c, 0, sizeof(c));
        c.fn = (void *)matmul_set_fp16;
        c.x[0] = 1;
        abi_trampoline(&c);

        memset(&c, 0, sizeof(c));
        c.fn = (void *)tp_matmul_q8_0;
        c.x[0] = (uint64_t)W_v2;
        c.x[1] = (uint64_t)x_vec;
        c.x[2] = (uint64_t)y_out;
        c.x[3] = M;
        c.x[4] = K;
        check_abi("tp_matmul_q8_0 (1T)", &c);

        memset(&c, 0, sizeof(c));
        c.fn = (void *)tp_matmul_q8il;
        c.x[0] = (uint64_t)W_il_v2;
        c.x[1] = (uint64_t)x_vec;
        c.x[2] = (uint64_t)y_out;
        c.x[3] = M_il;
        c.x[4] = K;
        check_abi("tp_matmul_q8il (1T)", &c);

        memset(&c, 0, sizeof(c));
        c.fn = (void *)tp_matmul_q8b;
        c.x[0] = (uint64_t)W_il_v2;
        c.x[1] = (uint64_t)x_batch;
        c.x[2] = (uint64_t)y_batch;
        c.x[3] = (4ULL << 32) | M_il;
        c.x[4] = K;
        check_abi("tp_matmul_q8b (1T, B=4)", &c);

        memset(&c, 0, sizeof(c));
        c.fn = (void *)tp_gqa_attn;
        c.x[0] = 0;
        c.x[1] = 0;
        c.x[2] = packed;
        c.x[3] = n_heads;
        check_abi("tp_gqa_attn (1T)", &c);

        /* transformer_prefill (exact mode) */
        uint32_t pre_toks[5] = { 65, 66, 67, 68, 69 };
        memset(&c, 0, sizeof(c));
        c.fn = (void *)transformer_prefill;
        c.x[0] = (uint64_t)pre_toks;
        c.x[1] = 0;
        c.x[2] = 5;
        c.x[3] = 1;
        check_abi("transformer_prefill (exact, 1T)", &c);

        /* Phase 4C: model_prepare_fast + idempotence + fast prefill/forward */
        memset(&c, 0, sizeof(c));
        c.fn = (void *)model_prepare_fast;
        check_abi("model_prepare_fast (init)", &c);

        memset(&c, 0, sizeof(c));
        c.fn = (void *)model_prepare_fast;
        check_abi("model_prepare_fast (idempotent)", &c);

        memset(&c, 0, sizeof(c));
        c.fn = (void *)transformer_prefill;
        c.x[0] = (uint64_t)pre_toks;
        c.x[1] = 0;
        c.x[2] = 5; /* B=4 batch + rem=1 tail */
        c.x[3] = 1;
        check_abi("transformer_prefill (fast, 1T)", &c);

        memset(&c, 0, sizeof(c));
        c.fn = (void *)transformer_forward;
        c.x[0] = 70;
        c.x[1] = 5;
        c.x[2] = 1;
        check_abi("transformer_forward (fast q8il)", &c);

        /* threads.s: multi-thread paths (2T) */
        memset(&c, 0, sizeof(c));
        c.fn = (void *)tp_init;
        c.x[0] = 2;
        check_abi("tp_init(2)", &c);

        memset(&c, 0, sizeof(c));
        c.fn = (void *)tp_matmul_q8_0;
        c.x[0] = (uint64_t)W_v2;
        c.x[1] = (uint64_t)x_vec;
        c.x[2] = (uint64_t)y_out;
        c.x[3] = M;
        c.x[4] = K;
        check_abi("tp_matmul_q8_0 (2T)", &c);

        memset(&c, 0, sizeof(c));
        c.fn = (void *)tp_matmul_q8il;
        c.x[0] = (uint64_t)W_il_v2;
        c.x[1] = (uint64_t)x_vec;
        c.x[2] = (uint64_t)y_out;
        c.x[3] = M_il;
        c.x[4] = K;
        check_abi("tp_matmul_q8il (2T)", &c);

        memset(&c, 0, sizeof(c));
        c.fn = (void *)tp_matmul_q8b;
        c.x[0] = (uint64_t)W_il_v2;
        c.x[1] = (uint64_t)x_batch;
        c.x[2] = (uint64_t)y_batch;
        c.x[3] = (3ULL << 32) | M_il;
        c.x[4] = K;
        check_abi("tp_matmul_q8b (2T, B=3)", &c);

        memset(&c, 0, sizeof(c));
        c.fn = (void *)tp_gqa_attn;
        c.x[0] = 0;
        c.x[1] = 0;
        c.x[2] = packed;
        c.x[3] = n_heads;
        check_abi("tp_gqa_attn (2T)", &c);

        memset(&c, 0, sizeof(c));
        c.fn = (void *)transformer_prefill;
        c.x[0] = (uint64_t)pre_toks;
        c.x[1] = 0;
        c.x[2] = 5;
        c.x[3] = 1;
        check_abi("transformer_prefill (fast, 2T)", &c);

        memset(&c, 0, sizeof(c));
        c.fn = (void *)tp_shutdown;
        check_abi("tp_shutdown", &c);

        memset(&c, 0, sizeof(c));
        c.fn = (void *)model_free;
        check_abi("model_free", &c);
    }

    close(pfd[0]);
    close(pfd[1]);

    printf("\n=== ABI Contract Summary: %d PASS, %d FAIL ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
