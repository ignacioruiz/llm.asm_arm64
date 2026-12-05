/*
 * aarch64/tests/test_kernels_p1.c — Phase 1 kernel & unit regression suite.
 *
 * Covers:
 *   (a) BUG-05 & BUG-06: matmul_q8_0_range (exact) & matmul_q8_0_range_fast (fast)
 *       for K in {32, 64, 96, 128}, M=4, in v1 (FP32) and v2 (FP16) with fork/alarm
 *   (b) BUG-07: write_f64_2dp exact formatting & overflow clamping
 *   (c) BUG-09: NaN semantics in argmax_f32, quantize_x_q8_0, sample_top_p
 *   (d) BUG-10: model_init error path must NOT close caller's x19 fd
 *   (e) BUG-14: tp_init return value, clamping to 64, 5 init/matmul/shutdown cycles
 *       with zero /proc/self/maps anonymous region leaks
 *   (f) BUG-15: prof_init/prof_lap/prof_dump CSV commas (no ':') & >20s tick overflow
 *   (g) BUG-16: read_stdin_line(buf, 0) & tok_build_chat_prompt("hi", out, 8, 0, 0)
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include "abi_trampoline.h"

extern void matmul_set_fp16(void);
extern void matmul_set_fast(void);
extern void quantize_x_q8_0(void);
extern void dequant_row_q8_0(void);
extern void matmul_q8_0_range(void);
extern void matmul_q8_0_range_fast(void);
extern int8_t q8_xq[];
extern float  q8_xs[];

extern void write_f64_2dp(void);
extern void argmax_f32(void);
extern void sample_top_p(void);
extern void model_init(void);
extern void tp_init(void);
extern void tp_matmul_q8_0(void);
extern void tp_shutdown(void);
extern void prof_init(void);
extern void prof_setctx(void);
extern void prof_lap(void);
extern void prof_dump(void);
extern void read_stdin_line(void);
extern void tok_build_chat_prompt(void);
extern uint8_t g_ctx[];

static int g_pass = 0;
static int g_fail = 0;

static void report(const char *name, int ok, const char *detail) {
    if (ok) {
        printf("[PASS] %-44s %s\n", name, detail ? detail : "");
        g_pass++;
    } else {
        printf("[FAIL] %-44s %s\n", name, detail ? detail : "");
        g_fail++;
    }
    fflush(stdout);
}

/* Safe wrapper calling asm via abi_trampoline so baseline ABI clobbers
 * cannot corrupt C caller variables. */
static uint64_t call6(void *fn, uint64_t a0, uint64_t a1, uint64_t a2,
                      uint64_t a3, uint64_t a4, uint64_t a5) {
    abi_call_t c;
    memset(&c, 0, sizeof(c));
    c.fn = fn;
    c.x[0] = a0; c.x[1] = a1; c.x[2] = a2;
    c.x[3] = a3; c.x[4] = a4; c.x[5] = a5;
    abi_trampoline(&c);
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
    /* round-to-nearest-even */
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
        if (mant == 0) {
            bits = sign;
        } else {
            /* subnormal */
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

/* ==================== (a) BUG-05 & BUG-06: matmul ==================== */
static void run_matmul_case(int is_fast, int is_fp16, uint64_t K) {
    const uint64_t M = 4;
    const uint64_t nb = K / 32;
    char label[64];
    snprintf(label, sizeof(label), "BUG-05/06 matmul %s v%d K=%llu",
             is_fast ? "fast " : "exact", is_fp16 ? 2 : 1, (unsigned long long)K);

    fflush(stdout);
    pid_t pid = fork();
    if (pid == 0) {
        alarm(3);
        const uint64_t sbytes = is_fp16 ? 2 : 4;
        const uint64_t stride = K + nb * sbytes;
        uint8_t *W = calloc(M, stride);
        float *x = calloc(K, sizeof(float));
        float *out = calloc(M, sizeof(float));
        float *ref = calloc(M, sizeof(float));
        float *ws_eff = calloc(M * nb, sizeof(float));

        for (uint64_t i = 0; i < K; i++) {
            x[i] = 0.25f * sinf((float)(i + 1) * 0.37f) + 0.1f * (float)((int)(i % 7) - 3);
        }
        for (uint64_t r = 0; r < M; r++) {
            uint8_t *row = W + r * stride;
            for (uint64_t i = 0; i < K; i++) {
                int8_t w = (int8_t)((((r + 1) * 37 + (i + 1) * 19 + (i / 32) * 11) % 251) - 125);
                if (w == 0) w = 13;
                row[i] = (uint8_t)w;
            }
            for (uint64_t b = 0; b < nb; b++) {
                float s = ((b & 1) ? -1.0f : 1.0f) * (0.015f * (float)(r + 1) + 0.009f * (float)(b + 1));
                if (is_fp16) {
                    uint16_t h = f32_to_f16(s);
                    memcpy(row + K + b * 2, &h, 2);
                    ws_eff[r * nb + b] = f16_to_f32(h);
                } else {
                    memcpy(row + K + b * 4, &s, 4);
                    ws_eff[r * nb + b] = s;
                }
            }
            out[r] = -99999.0f;
        }

        call6((void *)matmul_set_fp16, (uint64_t)is_fp16, 0, 0, 0, 0, 0);
        call6((void *)matmul_set_fast, (uint64_t)is_fast, 0, 0, 0, 0, 0);
        call6((void *)quantize_x_q8_0, (uint64_t)x, K, 0, 0, 0, 0);

        for (uint64_t r = 0; r < M; r++) {
            const int8_t *wq = (const int8_t *)(W + r * stride);
            float acc = 0.0f;
            for (uint64_t b = 0; b < nb; b++) {
                int32_t dot = 0;
                for (uint64_t i = 0; i < 32; i++) {
                    dot += (int32_t)wq[b * 32 + i] * (int32_t)q8_xq[b * 32 + i];
                }
                acc += (float)dot * (ws_eff[r * nb + b] * q8_xs[b]);
            }
            ref[r] = acc;
        }

        void *fn = is_fast ? (void *)matmul_q8_0_range_fast : (void *)matmul_q8_0_range;
        call6(fn, (uint64_t)W, (uint64_t)x, (uint64_t)out, K, 0, M);

        float max_diff = 0.0f;
        int bad = 0;
        for (uint64_t r = 0; r < M; r++) {
            float d = fabsf(out[r] - ref[r]);
            if (d > max_diff) max_diff = d;
            float tol = 1e-4f * (1.0f + fabsf(ref[r]));
            if (!(d <= tol)) {
                fprintf(stderr, "  [%s] row %llu: got=%.6f ref=%.6f diff=%.6f\n",
                        label, (unsigned long long)r, out[r], ref[r], d);
                bad = 1;
            }
        }
        _exit(bad ? 1 : 0);
    }

    int status = 0;
    waitpid(pid, &status, 0);
    if (WIFEXITED(status) && WEXITSTATUS(status) == 0) {
        report(label, 1, "matches C ref");
    } else if (WIFSIGNALED(status)) {
        char msg[64];
        snprintf(msg, sizeof(msg), "killed by signal %d (%s)",
                 WTERMSIG(status), strsignal(WTERMSIG(status)));
        report(label, 0, msg);
    } else {
        report(label, 0, "numeric mismatch vs C ref (see stderr)");
    }
}

static void test_matmul_bug05_06(void) {
    const uint64_t ks[4] = {32, 64, 96, 128};
    for (int is_fast = 0; is_fast <= 1; is_fast++) {
        for (int is_fp16 = 0; is_fp16 <= 1; is_fp16++) {
            for (int ki = 0; ki < 4; ki++) {
                run_matmul_case(is_fast, is_fp16, ks[ki]);
            }
        }
    }
}

/* ==================== (b) BUG-07: write_f64_2dp ==================== */
static void test_write_f64_2dp_bug07(void) {
    struct {
        const char *tag;
        double val;
        const char *expect;
    } cases[] = {
        {"0.0",       0.0,       "0.00"},
        {"0.05",      0.05,      "0.05"},
        {"1.23",      1.23,      "1.23"},
        {"123.45",    123.45,    "123.45"},
        {"-5.0",      -5.0,      "0.00"},
        {"NAN",       NAN,       "0.00"},
        {"+INF",      INFINITY,  "0.00"},
        {"-INF",      -INFINITY, "0.00"},
        {"1e30",      1e30,      "0.00"},
    };
    size_t n = sizeof(cases) / sizeof(cases[0]);
    for (size_t i = 0; i < n; i++) {
        int pfd[2];
        if (pipe(pfd) != 0) { perror("pipe"); exit(2); }
        abi_call_t c;
        memset(&c, 0, sizeof(c));
        c.fn = (void *)write_f64_2dp;
        c.x[0] = (uint64_t)pfd[1];
        abi_set_d(&c, 0, cases[i].val);
        abi_trampoline(&c);
        close(pfd[1]);

        char got[128];
        ssize_t r = read(pfd[0], got, sizeof(got) - 1);
        close(pfd[0]);
        if (r < 0) r = 0;
        got[r] = '\0';

        char name[64], detail[256];
        snprintf(name, sizeof(name), "BUG-07 write_f64_2dp(%s)", cases[i].tag);
        int ok = (strcmp(got, cases[i].expect) == 0);
        snprintf(detail, sizeof(detail), "got=\"%s\" expect=\"%s\"", got, cases[i].expect);
        report(name, ok, detail);
    }
}

/* ==================== (c) BUG-09: NaN fcmp branches ==================== */
static int scan_unsigned_fcmp_branches(const void *fn_start, size_t max_insns,
                                       char *out_msg, size_t cap) {
    const uint32_t *insns = (const uint32_t *)fn_start;
    int bad = 0;
    size_t pos = 0;
    out_msg[0] = '\0';
    for (size_t i = 0; i + 1 < max_insns; i++) {
        uint32_t cur = insns[i];
        uint32_t nxt = insns[i + 1];
        /* Scalar FCMP / FCMPE (f16/f32/f64, reg or #0.0) */
        if ((cur & 0xFF20FC07u) == 0x1E202000u) {
            /* B.cond */
            if ((nxt & 0xFF000010u) == 0x54000000u) {
                uint32_t cond = nxt & 0xFu;
                const char *cname = NULL;
                switch (cond) {
                    case 0x2: cname = "b.hs"; break;
                    case 0x3: cname = "b.lo"; break;
                    case 0x4: cname = "b.mi"; break;
                    case 0x8: cname = "b.hi"; break;
                    case 0x9: cname = "b.ls"; break;
                    default: break;
                }
                if (cname) {
                    bad++;
                    int w = snprintf(out_msg + pos, cap - pos,
                                     "%s+0x%zx:%s", pos ? ", " : "", (i + 1) * 4, cname);
                    if (w > 0 && (size_t)w < cap - pos) pos += (size_t)w;
                }
            }
        }
        if (cur == 0xD65F03C0u) break; /* RET */
    }
    return bad;
}

static void test_nan_bug09(void) {
    /* 1. argmax_f32 scalar tail NaN */
    {
        float a[3] = {1.0f, 5.0f, NAN};
        uint64_t idx = call6((void *)argmax_f32, (uint64_t)a, 3, 0, 0, 0, 0);
        char msg[64];
        snprintf(msg, sizeof(msg), "got=%llu expect=1", (unsigned long long)idx);
        report("BUG-09 argmax_f32 scalar tail NaN (n=3)", idx == 1, msg);
    }
    /* 2. argmax_f32 vector + tail NaN */
    {
        float a[6] = {1.0f, 5.0f, 2.0f, 3.0f, 4.0f, NAN};
        uint64_t idx = call6((void *)argmax_f32, (uint64_t)a, 6, 0, 0, 0, 0);
        char msg[64];
        snprintf(msg, sizeof(msg), "got=%llu expect=1", (unsigned long long)idx);
        report("BUG-09 argmax_f32 vec+tail NaN (n=6)", idx == 1, msg);
    }
    /* 3. argmax_f32 vector NaN */
    {
        float a[8] = {1.0f, 5.0f, 2.0f, 3.0f, NAN, NAN, NAN, NAN};
        uint64_t idx = call6((void *)argmax_f32, (uint64_t)a, 8, 0, 0, 0, 0);
        char msg[64];
        snprintf(msg, sizeof(msg), "got=%llu expect=1", (unsigned long long)idx);
        report("BUG-09 argmax_f32 vector NaN (n=8)", idx == 1, msg);
    }
    /* 4. quantize_x_q8_0 with NaN block + ordered branch check */
    {
        float x[32];
        x[0] = NAN;
        for (int i = 1; i < 32; i++) x[i] = 1.0f;
        memset(q8_xq, 0x77, 32);
        call6((void *)quantize_x_q8_0, (uint64_t)x, 32, 0, 0, 0, 0);
        int all_zero = 1;
        for (int i = 0; i < 32; i++) {
            if (q8_xq[i] != 0) all_zero = 0;
        }
        char bad_br[128];
        int n_bad = scan_unsigned_fcmp_branches((const void *)quantize_x_q8_0, 256,
                                                bad_br, sizeof(bad_br));
        char msg[192];
        snprintf(msg, sizeof(msg), "q8_xq_zero=%d unsigned_fcmp_branches=%d (%s)",
                 all_zero, n_bad, n_bad ? bad_br : "none");
        report("BUG-09 quantize_x_q8_0 NaN block", all_zero && n_bad == 0, msg);
    }
    /* 5. sample_top_p normal + NaN inputs + ordered branch check */
    {
        float logits_ok[4] = {0.0f, 0.0f, 20.0f, 0.0f};
        float probs[4];
        uint64_t rng = 42;
        abi_call_t c;
        memset(&c, 0, sizeof(c));
        c.fn = (void *)sample_top_p;
        c.x[0] = (uint64_t)logits_ok;
        c.x[1] = (uint64_t)probs;
        c.x[2] = 4;
        c.x[3] = (uint64_t)&rng;
        abi_set_s(&c, 0, 1.0f);
        abi_set_s(&c, 1, 0.95f);
        abi_trampoline(&c);
        char msg[64];
        snprintf(msg, sizeof(msg), "got=%llu expect=2", (unsigned long long)c.ret_x0);
        report("BUG-09 sample_top_p normal (topp=0.95)", c.ret_x0 == 2, msg);
    }
    {
        /* NaN logits with topp=1.0: ordered b.ge must NOT match NaN >= u on idx 0 */
        float logits_nan[4] = {NAN, 1.0f, 2.0f, 3.0f};
        float probs[4];
        uint64_t rng = 42;
        abi_call_t c;
        memset(&c, 0, sizeof(c));
        c.fn = (void *)sample_top_p;
        c.x[0] = (uint64_t)logits_nan;
        c.x[1] = (uint64_t)probs;
        c.x[2] = 4;
        c.x[3] = (uint64_t)&rng;
        abi_set_s(&c, 0, 1.0f);
        abi_set_s(&c, 1, 1.0f);
        abi_trampoline(&c);

        char bad_br[128];
        int n_bad = scan_unsigned_fcmp_branches((const void *)sample_top_p, 256,
                                                bad_br, sizeof(bad_br));
        char msg[192];
        snprintf(msg, sizeof(msg), "nan_full_cdf_idx=%llu (expect=3) bad_br=%d (%s)",
                 (unsigned long long)c.ret_x0, n_bad, n_bad ? bad_br : "none");
        report("BUG-09 sample_top_p NaN + ordered branches",
               c.ret_x0 == 3 && n_bad == 0, msg);
    }
}

/* ==================== (d) BUG-10: model_init x19 fd close ==================== */
static void test_model_init_bug10(void) {
    int pfd[2];
    if (pipe(pfd) != 0) { perror("pipe"); exit(2); }
    int pre_ok = (fcntl(pfd[0], F_GETFD) >= 0);

    abi_call_t c;
    memset(&c, 0, sizeof(c));
    c.fn = (void *)model_init;
    c.x[0] = (uint64_t)"/nonexistent_model_path_12345";
    c.x[1] = 0;
    c.x19_init = (uint64_t)pfd[0];
    abi_trampoline(&c);

    int64_t ret = (int64_t)c.ret_x0;
    struct stat st;
    int fcntl_rc = fcntl(pfd[0], F_GETFD);
    int fstat_rc = fstat(pfd[0], &st);
    int saved_errno = errno;

    char msg[128];
    snprintf(msg, sizeof(msg), "fd=%d ret=%lld fcntl=%d fstat=%d errno=%d",
             pfd[0], (long long)ret, fcntl_rc, fstat_rc,
             (fcntl_rc < 0 || fstat_rc < 0) ? saved_errno : 0);
    int ok = pre_ok && (ret < 0) && (fcntl_rc >= 0) && (fstat_rc == 0);
    report("BUG-10 model_init preserves caller x19 fd", ok, msg);

    if (fcntl_rc >= 0) close(pfd[0]);
    close(pfd[1]);
}

/* ==================== (e) BUG-14: tp_init / tp_shutdown ==================== */
static uint64_t get_anon_rw_bytes(void) {
    FILE *f = fopen("/proc/self/maps", "r");
    if (!f) return 0;
    char line[512];
    uint64_t total = 0;
    while (fgets(line, sizeof(line), f)) {
        unsigned long long start = 0, end = 0;
        char perms[8] = {0};
        unsigned long long off = 0;
        unsigned int dev_hi = 0, dev_lo = 0;
        unsigned long long inode = 0;
        char path[256] = {0};
        int n = sscanf(line, "%llx-%llx %7s %llx %x:%x %llu %255[^\n]",
                       &start, &end, perms, &off, &dev_hi, &dev_lo, &inode, path);
        if (n == 7 && strcmp(perms, "rw-p") == 0 && inode == 0) {
            total += (uint64_t)(end - start);
        }
    }
    fclose(f);
    return total;
}

static void test_threadpool_bug14(void) {
    /* e1: tp_init(4) returns 4 */
    {
        fflush(stdout);
        pid_t pid = fork();
        if (pid == 0) {
            alarm(5);
            uint64_t n = call6((void *)tp_init, 4, 0, 0, 0, 0, 0);
            call6((void *)tp_shutdown, 0, 0, 0, 0, 0, 0);
            fprintf(stderr, "  [tp_init(4)] returned %llu\n", (unsigned long long)n);
            _exit(n == 4 ? 0 : 1);
        }
        int st = 0;
        waitpid(pid, &st, 0);
        int ok = WIFEXITED(st) && WEXITSTATUS(st) == 0;
        report("BUG-14 tp_init(4) returns 4", ok,
               ok ? "ret==4" : (WIFSIGNALED(st) ? "signaled" : "wrong return (see stderr)"));
    }

    /* e2: tp_init(1000) returns 64 (MAX_THREADS) */
    {
        fflush(stdout);
        pid_t pid = fork();
        if (pid == 0) {
            alarm(5);
            uint64_t n = call6((void *)tp_init, 1000, 0, 0, 0, 0, 0);
            call6((void *)tp_shutdown, 0, 0, 0, 0, 0, 0);
            fprintf(stderr, "  [tp_init(1000)] returned %llu\n", (unsigned long long)n);
            _exit(n == 64 ? 0 : 1);
        }
        int st = 0;
        waitpid(pid, &st, 0);
        int ok = WIFEXITED(st) && WEXITSTATUS(st) == 0;
        report("BUG-14 tp_init(1000) clamps & returns 64", ok,
               ok ? "ret==64" : (WIFSIGNALED(st) ? "signaled" : "wrong return (see stderr)"));
    }

    /* e3: 5 consecutive tp_init(4)->tp_matmul_q8_0->tp_shutdown cycles without leak */
    {
        int rpipe[2];
        if (pipe(rpipe) != 0) { perror("pipe"); exit(2); }
        fflush(stdout);
        pid_t pid = fork();
        if (pid == 0) {
            close(rpipe[0]);
            alarm(10);

            const uint64_t M = 4, K = 64, nb = 2, stride = K + nb * 2;
            uint8_t W[4 * 68];
            float x[64], out[4], ref[4];
            for (uint64_t i = 0; i < K; i++) x[i] = 0.1f * (float)((int)i - 32);
            for (uint64_t r = 0; r < M; r++) {
                uint8_t *row = W + r * stride;
                for (uint64_t i = 0; i < K; i++) row[i] = (uint8_t)(int8_t)((r * 13 + i * 5) % 100 - 50);
                for (uint64_t b = 0; b < nb; b++) {
                    uint16_t h = f32_to_f16(0.02f * (float)(r + b + 1));
                    memcpy(row + K + b * 2, &h, 2);
                }
            }
            call6((void *)matmul_set_fp16, 1, 0, 0, 0, 0, 0);
            call6((void *)matmul_set_fast, 0, 0, 0, 0, 0, 0);
            call6((void *)quantize_x_q8_0, (uint64_t)x, K, 0, 0, 0, 0);
            for (uint64_t r = 0; r < M; r++) {
                const int8_t *wq = (const int8_t *)(W + r * stride);
                float acc = 0.0f;
                for (uint64_t b = 0; b < nb; b++) {
                    uint16_t h;
                    memcpy(&h, W + r * stride + K + b * 2, 2);
                    int32_t dot = 0;
                    for (uint64_t i = 0; i < 32; i++) dot += (int32_t)wq[b * 32 + i] * (int32_t)q8_xq[b * 32 + i];
                    acc += (float)dot * (f16_to_f32(h) * q8_xs[b]);
                }
                ref[r] = acc;
            }

            /* Warm up /proc/self/maps reader before measuring */
            (void)get_anon_rw_bytes();
            uint64_t anon_c1 = 0, anon_c5 = 0;
            int math_bad = 0;
            for (int cyc = 0; cyc < 5; cyc++) {
                call6((void *)tp_init, 4, 0, 0, 0, 0, 0);
                memset(out, 0, sizeof(out));
                call6((void *)tp_matmul_q8_0, (uint64_t)W, (uint64_t)x, (uint64_t)out, M, K, 0);
                call6((void *)tp_shutdown, 0, 0, 0, 0, 0, 0);
                for (uint64_t r = 0; r < M; r++) {
                    if (!(fabsf(out[r] - ref[r]) <= 1e-4f * (1.0f + fabsf(ref[r])))) {
                        math_bad = 1;
                    }
                }
                if (cyc == 0) anon_c1 = get_anon_rw_bytes();
            }
            anon_c5 = get_anon_rw_bytes();

            struct { uint64_t c1, c5; int math_bad; } res = { anon_c1, anon_c5, math_bad };
            (void)write(rpipe[1], &res, sizeof(res));
            close(rpipe[1]);
            _exit((!math_bad && anon_c5 <= anon_c1) ? 0 : 1);
        }
        close(rpipe[1]);
        struct { uint64_t c1, c5; int math_bad; } res = {0, 0, 0};
        ssize_t nrd = read(rpipe[0], &res, sizeof(res));
        close(rpipe[0]);
        int st = 0;
        waitpid(pid, &st, 0);
        char msg[160];
        if (WIFSIGNALED(st)) {
            snprintf(msg, sizeof(msg), "killed by signal %d (%s)",
                     WTERMSIG(st), strsignal(WTERMSIG(st)));
            report("BUG-14 5x tp_init/matmul/shutdown no leak", 0, msg);
        } else if (nrd == (ssize_t)sizeof(res)) {
            int64_t delta = (int64_t)res.c5 - (int64_t)res.c1;
            snprintf(msg, sizeof(msg), "anon_c1=%llu anon_c5=%llu delta=%+lld B math_bad=%d",
                     (unsigned long long)res.c1, (unsigned long long)res.c5,
                     (long long)delta, res.math_bad);
            report("BUG-14 5x tp_init/matmul/shutdown no leak",
                   WIFEXITED(st) && WEXITSTATUS(st) == 0, msg);
        } else {
            report("BUG-14 5x tp_init/matmul/shutdown no leak", 0, "child failed unexpectedly");
        }
    }
}

/* ==================== (f) BUG-15: prof.s CSV & overflow ==================== */
static uint64_t *locate_prof_ticks_via_adrp(void) {
    const uint32_t *p = (const uint32_t *)(const void *)prof_init;
    uint32_t i0 = p[0], i1 = p[1];
    if ((i0 & 0x9F000000u) != 0x90000000u) return NULL; /* adrp */
    if ((i1 & 0xFFC00000u) != 0x91000000u) return NULL; /* add imm12 */
    int64_t immhi = (int64_t)((i0 >> 5) & 0x7FFFFu);
    int64_t immlo = (int64_t)((i0 >> 29) & 0x3u);
    int64_t imm21 = (immhi << 2) | immlo;
    if (imm21 & (1LL << 20)) imm21 |= ~((1LL << 21) - 1LL);
    uint64_t page = ((uintptr_t)p & ~0xFFFULL) + (uint64_t)(imm21 << 12);
    uint64_t off  = (i1 >> 10) & 0xFFFu;
    return (uint64_t *)(uintptr_t)(page + off);
}

static void capture_prof_dump(char *out_buf, size_t out_cap,
                              char *err_buf, size_t err_cap) {
    int op[2], ep[2];
    if (pipe(op) != 0 || pipe(ep) != 0) { perror("pipe"); exit(2); }
    fflush(stdout);
    fflush(stderr);
    int so = dup(1), se = dup(2);
    dup2(op[1], 1);
    dup2(ep[1], 2);
    close(op[1]);
    close(ep[1]);

    call6((void *)prof_dump, 0, 0, 0, 0, 0, 0);

    dup2(so, 1);
    dup2(se, 2);
    close(so);
    close(se);

    ssize_t no = read(op[0], out_buf, out_cap - 1);
    ssize_t ne = read(ep[0], err_buf, err_cap - 1);
    close(op[0]);
    close(ep[0]);
    out_buf[no > 0 ? no : 0] = '\0';
    err_buf[ne > 0 ? ne : 0] = '\0';
}

static void test_prof_bug15(void) {
    /* f1: CSV uses commas (5 columns, no ':') */
    call6((void *)prof_init, 0, 0, 0, 0, 0, 0);
    for (volatile int i = 0; i < 50000; i++) {}
    call6((void *)prof_lap, 0, 0, 0, 0, 0, 0);

    char obuf[4096], ebuf[4096];
    capture_prof_dump(obuf, sizeof(obuf), ebuf, sizeof(ebuf));

    char *nl = strchr(ebuf, '\n');
    const char *row = nl ? nl + 1 : "";
    char row_copy[256];
    strncpy(row_copy, row, sizeof(row_copy) - 1);
    row_copy[sizeof(row_copy) - 1] = '\0';
    char *rnl = strchr(row_copy, '\n');
    if (rnl) *rnl = '\0';

    int has_colon = (strchr(row_copy, ':') != NULL);
    int commas = 0;
    for (const char *s = row_copy; *s; s++) if (*s == ',') commas++;
    int csv_ok = (!has_colon && commas == 4 && strncmp(row_copy, "prefill,embed,", 14) == 0);
    char msg[320];
    snprintf(msg, sizeof(msg), "row=\"%s\" commas=%d has_colon=%d",
             row_copy, commas, has_colon);
    report("BUG-15 prof_dump CSV 5-col commas (no ':')", csv_ok, msg);

    /* f2: >20s (actually > UINT64_MAX/1e9 ticks) overflow test */
    uint64_t *ticks_arr = locate_prof_ticks_via_adrp();
    if (!ticks_arr || ticks_arr[0] == 0) {
        report("BUG-15 prof_dump >20s tick overflow", 0, "could not locate g_prof_ticks");
        return;
    }
    uint64_t freq = 0;
    __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(freq));
    if (freq == 0) {
        report("BUG-15 prof_dump >20s tick overflow", 0, "cntfrq_el0 == 0");
        return;
    }
    /* Choose big_sec so big_ticks * 1e9 overflows uint64_t at ANY CNTFRQ_EL0 */
    uint64_t big_sec = (20000000000ULL / freq) + 5ULL;
    uint64_t big_ticks = big_sec * freq;
    uint64_t expect_ns = big_sec * 1000000000ULL;
    ticks_arr[0] = big_ticks;

    capture_prof_dump(obuf, sizeof(obuf), ebuf, sizeof(ebuf));
    /* Parse stdout folded line: "prefill;transformer_forward;embed <ns>" */
    uint64_t got_ns = 0;
    char *sp = strchr(obuf, ' ');
    if (sp) got_ns = strtoull(sp + 1, NULL, 10);

    snprintf(msg, sizeof(msg), "freq=%llu ticks=%llu got_ns=%llu expect_ns=%llu",
             (unsigned long long)freq, (unsigned long long)big_ticks,
             (unsigned long long)got_ns, (unsigned long long)expect_ns);
    report("BUG-15 prof_dump 64-bit tick*1e9 overflow", got_ns == expect_ns, msg);
}

/* ==================== (g) BUG-16: edge cases ==================== */
static void test_edge_bug16(void) {
    /* g1: read_stdin_line(buf, 0) must not underflow or write to buf */
    {
        fflush(stdout);
        pid_t pid = fork();
        if (pid == 0) {
            alarm(2);
            int ip[2];
            if (pipe(ip) != 0) _exit(2);
            (void)write(ip[1], "ABCDEFGH\n", 9);
            close(ip[1]);
            dup2(ip[0], 0);
            close(ip[0]);

            void *guard = mmap(NULL, 4096, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (guard == MAP_FAILED) _exit(2);
            int64_t r1 = (int64_t)call6((void *)read_stdin_line, (uint64_t)guard, 0, 0, 0, 0, 0);
            munmap(guard, 4096);

            uint8_t buf[16];
            memset(buf, 0xAA, sizeof(buf));
            int64_t r2 = (int64_t)call6((void *)read_stdin_line, (uint64_t)buf, 0, 0, 0, 0, 0);
            int untouched = (buf[0] == 0xAA);
            _exit((untouched && r1 <= 0 && r2 <= 0) ? 0 : 1);
        }
        int st = 0;
        waitpid(pid, &st, 0);
        char msg[80];
        if (WIFSIGNALED(st)) {
            snprintf(msg, sizeof(msg), "crashed: signal %d (%s)",
                     WTERMSIG(st), strsignal(WTERMSIG(st)));
            report("BUG-16 read_stdin_line(buf, 0)", 0, msg);
        } else {
            int ok = WIFEXITED(st) && WEXITSTATUS(st) == 0;
            report("BUG-16 read_stdin_line(buf, 0)", ok, ok ? "safe return, 0 bytes written" : "underflowed / wrote buf");
        }
    }

    /* g2: tok_build_chat_prompt("hi", out, 8, 0, 0) must not underflow/overflow */
    {
        fflush(stdout);
        pid_t pid = fork();
        if (pid == 0) {
            alarm(2);
            /* Initialize minimal valid tokenizer pointers inside g_ctx.
             * Note: tok_encode_bpe indexes ht[0..524287] using (key*FIB)>>45
             * before masking collisions, so allocate full 524288-slot empty HT. */
            static uint32_t dummy_b2t[256];
            for (uint32_t i = 0; i < 256; i++) dummy_b2t[i] = i;
            void *dummy_ht = mmap(NULL, 524288ULL * 16ULL, PROT_READ | PROT_WRITE,
                                  MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (dummy_ht == MAP_FAILED) _exit(2);
            memset(dummy_ht, 0xFF, 524288ULL * 16ULL); /* all rank = 0xFFFFFFFF */

            uint64_t p_b2t = (uint64_t)dummy_b2t;
            uint64_t p_ht  = (uint64_t)dummy_ht;
            uint64_t mask  = 524287ULL;
            memcpy(g_ctx + 32,  &p_b2t, 8); /* CTX_B2T_PTR */
            memcpy(g_ctx + 56,  &p_ht,  8); /* CTX_HT_PTR */
            memcpy(g_ctx + 176, &mask,  8); /* CTX_HT_MASK */

            uint32_t out[32];
            for (int i = 0; i < 32; i++) out[i] = 0xDEADBEEFu;

            uint64_t n = call6((void *)tok_build_chat_prompt,
                               (uint64_t)"hi", (uint64_t)out, 8, 0, 0, 0);
            int smashed = 0;
            for (int i = 8; i < 32; i++) {
                if (out[i] != 0xDEADBEEFu) smashed++;
            }
            munmap(dummy_ht, 524288ULL * 16ULL);
            fprintf(stderr, "  [tok_build_chat_prompt(max=8)] ret=%lld canaries_smashed=%d\n",
                    (long long)(int64_t)n, smashed);
            /* Phase 1 returned 0; Phase 2 returns TOK_TOO_LONG (-1). Both safe with 0 overflow. */
            int ok = ((n == 0 || n == (uint64_t)-1) && smashed == 0);
            _exit(ok ? 0 : 1);
        }
        int st = 0;
        waitpid(pid, &st, 0);
        char msg[80];
        if (WIFSIGNALED(st)) {
            snprintf(msg, sizeof(msg), "crashed: signal %d (%s)",
                     WTERMSIG(st), strsignal(WTERMSIG(st)));
            report("BUG-16 tok_build_chat_prompt(max_toks=8)", 0, msg);
        } else {
            int ok = WIFEXITED(st) && WEXITSTATUS(st) == 0;
            report("BUG-16 tok_build_chat_prompt(max_toks=8)", ok,
                   ok ? "safe return, no buffer overflow" : "underflow/overflow (see stderr)");
        }
    }
}

int main(void) {
    printf("=== Phase 1 Kernel & Edge-Case Regression Suite ===\n");
    test_matmul_bug05_06();
    test_write_f64_2dp_bug07();
    test_nan_bug09();
    test_model_init_bug10();
    test_threadpool_bug14();
    test_prof_bug15();
    test_edge_bug16();
    printf("\n=== Kernel P1 Summary: %d PASS, %d FAIL ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
